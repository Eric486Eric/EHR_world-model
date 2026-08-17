"""Rollout-endpoint diagnosis readouts shared by training and evaluation.

The endpoint representation is deliberately defined over a fixed number of
contiguous token bins.  Each bin stores the mean hidden state and its token
count.  This gives us two useful properties:

* ``query == 0`` reconstructs the old token-wise mean pooling exactly (up to
  the cache dtype), because ``log(count)`` is included in the softmax score;
* the cache is small enough to fit train/val/test endpoint trajectories while
  still allowing a trainable, time-sensitive pooling rule.

The optional adapter is a zero-initialised residual bottleneck applied to the
final-layer bin states.  It is an endpoint-only adapter: it cannot change the
generator.  Unfreezing actual Transformer blocks is handled by
``finetune_rollout_endpoint.py`` and is a separate causal comparison.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def bin_hidden_states(hidden: torch.Tensor, lengths: torch.Tensor, n_bins: int):
    """Return contiguous equal-token-bin means and counts.

    Parameters
    ----------
    hidden:
        ``(B,T,H)`` final hidden states. Padding may contain arbitrary values.
    lengths:
        Number of real tokens in each row, ``(B,)``.
    n_bins:
        Fixed number of endpoint bins.

    A token at zero-based position ``p`` in a length-``L`` sequence is assigned
    to ``floor(p * n_bins / L)``. Empty bins have count zero and mean zero.
    """
    if hidden.ndim != 3:
        raise ValueError("hidden must be (B,T,H), got %s" % (tuple(hidden.shape),))
    B, T, H = hidden.shape
    lengths = lengths.to(device=hidden.device, dtype=torch.long)
    if lengths.shape != (B,):
        raise ValueError("lengths must be (%d,), got %s" % (B, tuple(lengths.shape)))
    if int(n_bins) <= 0:
        raise ValueError("n_bins must be positive")
    if bool(((lengths < 1) | (lengths > T)).any()):
        raise ValueError("all lengths must be in [1,T]")

    pos = torch.arange(T, device=hidden.device).view(1, T)
    valid = pos < lengths.view(B, 1)
    # floor(pos*K/L), with the last valid token always landing in K-1.
    idx = torch.div(pos * int(n_bins), lengths.view(B, 1), rounding_mode="floor")
    idx = idx.clamp(max=int(n_bins) - 1)

    # scatter_add is evaluated in the hidden dtype. That matches the deployed
    # bf16 endpoint path; callers may cast the compact result to fp32 for the
    # small pooling/readout calculation.
    out = hidden.new_zeros((B, int(n_bins), H))
    out.scatter_add_(1, idx.unsqueeze(-1).expand(B, T, H),
                     hidden * valid.unsqueeze(-1).to(hidden.dtype))
    counts = torch.zeros(B, int(n_bins), device=hidden.device, dtype=torch.long)
    counts.scatter_add_(1, idx, valid.long())
    means = out / counts.clamp(min=1).unsqueeze(-1).to(out.dtype)
    means = means.masked_fill(counts.unsqueeze(-1) == 0, 0)
    return means, counts


class EndpointReadout(nn.Module):
    """Diagnosis readout over final-layer temporal-bin states.

    Modes
    -----
    ``linear``
        Fixed count-weighted mean pooling plus a trainable linear classifier.
    ``pool``
        Learn one query vector over bins plus the classifier.
    ``adapter``
        Zero-initialised residual bottleneck on every bin, then trainable
        pooling and classifier.
    """

    def __init__(self, hidden_size: int, n_classes: int, *, mode: str = "pool",
                 n_bins: int = 16, adapter_dim: int = 256):
        super().__init__()
        if mode not in {"linear", "pool", "adapter"}:
            raise ValueError("mode must be linear/pool/adapter, got %r" % mode)
        self.hidden_size = int(hidden_size)
        self.n_classes = int(n_classes)
        self.mode = str(mode)
        self.n_bins = int(n_bins)
        self.adapter_dim = int(adapter_dim)

        self.pool_query = (nn.Parameter(torch.zeros(self.hidden_size))
                           if mode in {"pool", "adapter"} else None)
        self.adapter_norm = None
        self.adapter_down = None
        self.adapter_up = None
        if mode == "adapter":
            self.adapter_norm = nn.LayerNorm(self.hidden_size)
            self.adapter_down = nn.Linear(self.hidden_size, self.adapter_dim, bias=False)
            self.adapter_up = nn.Linear(self.adapter_dim, self.hidden_size, bias=False)
            # Identity at step zero. The first gradient updates adapter_up;
            # adapter_down begins receiving gradients once that path opens.
            nn.init.zeros_(self.adapter_up.weight)
        self.classifier = nn.Linear(self.hidden_size, self.n_classes, bias=False)

    def initialise_classifier(self, weight: torch.Tensor):
        if tuple(weight.shape) != tuple(self.classifier.weight.shape):
            raise ValueError("classifier init %s != %s" %
                             (tuple(weight.shape), tuple(self.classifier.weight.shape)))
        with torch.no_grad():
            self.classifier.weight.copy_(weight.to(self.classifier.weight.dtype))

    def pool_bins(self, bins: torch.Tensor, counts: torch.Tensor,
                  base_mean: torch.Tensor | None = None):
        if bins.ndim != 3 or counts.shape != bins.shape[:2]:
            raise ValueError("bins/counts shape mismatch: %s / %s" %
                             (tuple(bins.shape), tuple(counts.shape)))
        original = bins
        residual = None
        x = bins
        if self.mode == "adapter":
            residual = self.adapter_up(F.gelu(self.adapter_down(self.adapter_norm(x))))
            x = x + residual

        valid = counts > 0
        # log(count) makes q=0 exactly count-weighted mean across bins, i.e.
        # the same statistic as token-wise mean pooling.
        base_scores = counts.clamp(min=1).float().log().masked_fill(~valid, float("-inf"))
        scores = base_scores
        if self.pool_query is not None:
            scores = scores + torch.einsum(
                "bkh,h->bk", x.to(self.pool_query.dtype), self.pool_query
            ).float() / math.sqrt(self.hidden_size)
        scores = scores.masked_fill(~valid, float("-inf"))
        if bool((~valid.any(dim=1)).any()):
            raise ValueError("endpoint sequence with zero valid bins")
        weights = torch.softmax(scores, dim=-1).to(x.dtype)
        if base_mean is not None:
            # Cache binning and the deployed native mean use slightly
            # different bf16 reduction trees. Anchor the learned path as a
            # residual around the *exact* native mean so q=0/adapter=0 is
            # bit-identical to the champion, not merely algebraically equal.
            # Express the learned pooling as a *delta* from the q=0 reference.
            # At initialisation ``weights - base_weights`` and the adapter
            # residual are exactly zero, hence the returned tensor is the
            # supplied native mean bit-for-bit (not only algebraically equal).
            base_weights = torch.softmax(base_scores, dim=-1).to(original.dtype)
            delta = torch.einsum("bk,bkh->bh", weights - base_weights, original)
            if residual is not None:
                delta = delta + torch.einsum("bk,bkh->bh", weights, residual)
            pooled = base_mean.to(delta.dtype) + delta
        else:
            pooled = torch.einsum("bk,bkh->bh", weights, x)
        return pooled, weights

    def forward_bins(self, bins: torch.Tensor, counts: torch.Tensor,
                     base_mean: torch.Tensor | None = None):
        pooled, weights = self.pool_bins(bins, counts, base_mean=base_mean)
        logits = self.classifier(pooled.to(self.classifier.weight.dtype))
        return logits, pooled, weights

    def forward_hidden(self, hidden: torch.Tensor, lengths: torch.Tensor):
        bins, counts = bin_hidden_states(hidden, lengths, self.n_bins)
        B, T, _ = hidden.shape
        pos = torch.arange(T, device=hidden.device).view(1, T)
        keep = pos < lengths.view(B, 1)
        score = torch.zeros(B, T, device=hidden.device, dtype=torch.float32)
        score = score.masked_fill(~keep, float("-inf"))
        weight = torch.softmax(score, dim=-1).to(hidden.dtype)
        base_mean = torch.einsum("bt,bth->bh", weight, hidden)
        return self.forward_bins(bins, counts, base_mean=base_mean)

    def export(self, dx_ids):
        return {
            "format": "endpoint_readout_v1",
            "config": {
                "hidden_size": self.hidden_size,
                "n_classes": self.n_classes,
                "mode": self.mode,
                "n_bins": self.n_bins,
                "adapter_dim": self.adapter_dim,
            },
            "state_dict": {k: v.detach().cpu() for k, v in self.state_dict().items()},
            "dx_ids": [int(x) for x in dx_ids],
        }

    @classmethod
    def from_export(cls, payload, device="cpu", dtype=None):
        if payload.get("format") != "endpoint_readout_v1":
            raise ValueError("unsupported endpoint readout format %r" % payload.get("format"))
        obj = cls(**payload["config"])
        obj.load_state_dict(payload["state_dict"], strict=True)
        if dtype is not None:
            obj = obj.to(dtype=dtype)
        return obj.to(device)
