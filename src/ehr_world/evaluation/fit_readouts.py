#!/usr/bin/env python3
"""Fit Gold/Generated/Mixed diagnosis readouts on a frozen EHR backbone.

All heads start from the checkpoint's tied diagnosis rows.  Only a standalone
linear matrix is optimized; no parameter is ever written back to the generator
or backbone.  Model selection uses the matching validation distribution:
Gold->gold, Generated->generated, Mixed->50/50 mixed.  The final comparison is
made on the *same generated test vectors* for every head.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def candidate_tokens(vocab_path):
    rows = list(csv.DictReader(open(vocab_path)))
    return [int(r["token_id"]) for r in rows
            if (r["event_name"].startswith("PHECODE:") and
                not r["event_name"].endswith("H"))
            or r["event_name"].startswith("EXT:")]


def load_cache(path):
    with np.load(path, allow_pickle=False) as z:
        out = {k: np.asarray(z[k]) for k in
               ("generated", "gold", "primary_token", "subject_id", "row_start")}
        out["split"] = str(z["split"].item())
        out["ckpt"] = str(z["ckpt"].item())
        out["read_frac"] = float(z["read_frac"].item())
        out["sampling_seed"] = int(z["sampling_seed"].item()) if "sampling_seed" in z else 0
        out["time_seed"] = int(z["time_seed"].item()) if "time_seed" in z else 0
        out["seed_scheme"] = (str(z["seed_scheme"].item()) if "seed_scheme" in z
                              else "legacy_shard_local_v0")
    n = len(out["primary_token"])
    assert out["generated"].shape == out["gold"].shape
    assert out["generated"].shape[0] == n
    assert np.isfinite(out["generated"]).all(), "%s has non-finite generated features" % path
    assert np.isfinite(out["gold"]).all(), "%s has non-finite gold features" % path
    return out


def checkpoint_diagnosis_weight(path, dx_ids):
    ck = torch.load(path, map_location="cpu", mmap=True)
    sd = {k.replace("_fsdp_wrapped_module.", "")
            .replace("_checkpoint_wrapped_module.", "")
            .replace("module.", ""): v for k, v in ck["model"].items()}
    assert "lm_head.weight" in sd, "checkpoint has no lm_head.weight"
    # Single-GPU evaluation materialises the model in bf16 before loading the
    # fp32 checkpoint.  Reproduce that deployed tied-head baseline exactly;
    # otherwise "Original" would silently get a higher-precision classifier
    # than the one that produced the published free-generation table.
    return sd["lm_head.weight"][torch.tensor(dx_ids)].to(torch.bfloat16).float().clone()


def common_endpoint_weight(path, dx_ids):
    """Load a frozen linear endpoint readout for common-head comparisons.

    This path never updates the common head.  Requiring an exact candidate-id
    match prevents an apparently valid matrix multiply from silently comparing
    different diagnosis rows.
    """
    doc = torch.load(path, map_location="cpu", weights_only=False)
    payload = doc.get("endpoint_readout", doc)
    if payload.get("format") != "endpoint_readout_v1":
        raise ValueError("common readout is not endpoint_readout_v1")
    cfg = payload.get("config", {})
    if cfg.get("mode") != "linear":
        raise ValueError("common readout must be the validated linear mode")
    if list(map(int, payload.get("dx_ids", []))) != list(map(int, dx_ids)):
        raise ValueError("common readout diagnosis candidates do not match")
    state = payload.get("state_dict", {})
    if "classifier.weight" not in state:
        raise ValueError("common readout has no classifier.weight")
    return state["classifier.weight"].to(torch.bfloat16).float().clone()


def labels_for(cache, dx_ids):
    pos = {t: i for i, t in enumerate(dx_ids)}
    missing = sorted(set(int(x) for x in cache["primary_token"]) - set(pos))
    assert not missing, "primary labels outside candidate set: %s" % missing[:8]
    return np.asarray([pos[int(x)] for x in cache["primary_token"]], dtype=np.int64)


def domain_arrays(cache, labels, domain):
    if domain == "gold":
        return cache["gold"], labels
    if domain == "generated":
        return cache["generated"], labels
    if domain == "mixed":
        return (np.concatenate((cache["gold"], cache["generated"]), axis=0),
                np.concatenate((labels, labels), axis=0))
    raise ValueError(domain)


@torch.no_grad()
def mean_nll(weight, x, y, device, batch_size=1024):
    total = 0.0
    for lo in range(0, len(y), batch_size):
        xb = torch.from_numpy(np.asarray(x[lo:lo + batch_size])).to(device=device,
                                                                       dtype=torch.float32)
        yb = torch.from_numpy(y[lo:lo + batch_size]).to(device)
        total += float(F.cross_entropy(F.linear(xb, weight), yb, reduction="sum"))
    return total / max(len(y), 1)


def fit_one(name, init_weight, train, val, device, epochs, batch_size, lr,
            weight_decay, patience, seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    layer = nn.Linear(init_weight.shape[1], init_weight.shape[0], bias=False,
                      device=device, dtype=torch.float32)
    with torch.no_grad():
        layer.weight.copy_(init_weight.to(device))
    opt = torch.optim.AdamW(layer.parameters(), lr=lr, weight_decay=weight_decay)
    xtr, ytr = train
    xv, yv = val
    rng = np.random.default_rng(seed)
    best, best_epoch, best_w, stale = float("inf"), -1, None, 0
    for epoch in range(epochs):
        order = rng.permutation(len(ytr))
        layer.train()
        for lo in range(0, len(order), batch_size):
            ix = order[lo:lo + batch_size]
            xb = torch.from_numpy(np.asarray(xtr[ix])).to(device=device, dtype=torch.float32)
            yb = torch.from_numpy(ytr[ix]).to(device)
            loss = F.cross_entropy(layer(xb), yb)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        val_nll = mean_nll(layer.weight, xv, yv, device, batch_size)
        print("%-10s epoch %02d val_nll %.6f" % (name, epoch + 1, val_nll), flush=True)
        if val_nll < best - 1e-5:
            best, best_epoch = val_nll, epoch + 1
            best_w = layer.weight.detach().cpu().clone()
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break
    assert best_w is not None
    return best_w, {"best_val_nll": best, "best_epoch": best_epoch}


@torch.no_grad()
def ranks_for(weight, x, y, device, batch_size=1024,
              eval_dtype=torch.bfloat16):
    """Ranks under the dtype used by the deployed EHR checkpoint.

    The linear probes are optimized in fp32, but the actual model consumes a
    bf16 pooled state with bf16 classifier rows.  Evaluating probes in fp32
    would silently grant every adapted head extra numerical precision and
    would make ``Original`` differ from the head4 ranks stored by free-gen.
    Float16 feature caches are lossless for ordinary bf16 hidden values (they
    have a wider mantissa); casting them back here restores the deployed
    arithmetic before ranking.
    """
    ranks = []
    weight = weight.to(device=device, dtype=eval_dtype)
    for lo in range(0, len(y), batch_size):
        xb = torch.from_numpy(np.asarray(x[lo:lo + batch_size])).to(
            device=device, dtype=eval_dtype)
        yb = torch.from_numpy(y[lo:lo + batch_size]).to(device)
        logits = F.linear(xb, weight)
        true = logits.gather(1, yb[:, None])
        ranks.append((logits > true).sum(1).cpu().numpy())
    return np.concatenate(ranks)


@torch.no_grad()
def probability_metrics(weight, x, y, device, batch_size=1024, ece_bins=15,
                        eval_dtype=torch.bfloat16):
    """Multiclass probability quality under deployed readout arithmetic.

    ECE is the standard top-label ECE: confidence is the largest softmax
    probability and correctness means that the corresponding class is the
    true diagnosis.  Brier is the full multiclass score, averaged per stay.
    Logits are first produced in the same bf16 arithmetic used by deployment,
    then converted to fp32 for softmax/scoring.
    """
    assert ece_bins > 0
    weight = weight.to(device=device, dtype=eval_dtype)
    total_nll = 0.0
    total_brier = 0.0
    confidences, correct = [], []
    for lo in range(0, len(y), batch_size):
        xb = torch.from_numpy(np.asarray(x[lo:lo + batch_size])).to(
            device=device, dtype=eval_dtype)
        yb = torch.from_numpy(y[lo:lo + batch_size]).to(device)
        logits = F.linear(xb, weight).float()
        prob = logits.softmax(dim=1)
        true_prob = prob.gather(1, yb[:, None]).squeeze(1)
        total_nll += float(F.cross_entropy(logits, yb, reduction="sum"))
        # sum_j (p_j - 1[j=y])^2 = sum_j p_j^2 - 2 p_y + 1
        total_brier += float((prob.square().sum(1) - 2 * true_prob + 1).sum())
        conf, pred = prob.max(1)
        confidences.append(conf.cpu().numpy())
        correct.append(pred.eq(yb).float().cpu().numpy())
    conf = np.concatenate(confidences) if confidences else np.empty(0)
    hit = np.concatenate(correct) if correct else np.empty(0)
    ece = 0.0
    # Include confidence==1 in the final bin and confidence==0 in the first.
    edges = np.linspace(0.0, 1.0, ece_bins + 1)
    for j in range(ece_bins):
        mask = ((conf >= edges[j]) &
                ((conf < edges[j + 1]) if j + 1 < ece_bins else
                 (conf <= edges[j + 1])))
        if np.any(mask):
            ece += float(np.mean(mask) * abs(np.mean(hit[mask]) - np.mean(conf[mask])))
    n = max(len(y), 1)
    return {"nll": total_nll / n, "brier": total_brier / n,
            "ece_toplabel": ece, "mean_confidence": float(np.mean(conf))}


def cluster_bootstrap_diff(a, b, subject_id, n_boot=2000, seed=0):
    """CI for mean(a-b), resampling patients and retaining all their stays."""
    a, b, subject_id = map(np.asarray, (a, b, subject_id))
    people, inv = np.unique(subject_id, return_inverse=True)
    groups = [np.flatnonzero(inv == j) for j in range(len(people))]
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot, dtype=np.float64)
    for q in range(n_boot):
        chosen = rng.integers(0, len(groups), len(groups))
        ix = np.concatenate([groups[j] for j in chosen])
        vals[q] = np.mean(a[ix] - b[ix])
    return float(np.quantile(vals, .025)), float(np.quantile(vals, .975))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True); ap.add_argument("--val", required=True)
    ap.add_argument("--test", required=True); ap.add_argument("--ckpt", required=True)
    ap.add_argument("--vocab", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--common_readout", default="",
                    help="optional frozen linear Head-Rollout used unchanged on every generator")
    ap.add_argument("--epochs", type=int, default=40); ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--batch_size", type=int, default=512); ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-3); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ece_bins", type=int, default=15)
    args = ap.parse_args()
    caches = {k: load_cache(getattr(args, k)) for k in ("train", "val", "test")}
    assert [caches[k]["split"] for k in ("train", "val", "test")] == ["train", "val", "test"]
    assert all(os.path.realpath(caches[k]["ckpt"]) == os.path.realpath(args.ckpt) for k in caches)
    assert len({caches[k]["read_frac"] for k in caches}) == 1
    assert len({(caches[k]["sampling_seed"], caches[k]["time_seed"],
                 caches[k]["seed_scheme"]) for k in caches}) == 1, \
        "train/val/test feature RNG provenance differs"
    # The unit of diagnosis generalisation is the patient, not the stay.  A
    # stay-level split could otherwise put an earlier admission in train and a
    # later admission of the same person in test, making readout adaptation
    # look better without learning a genuinely transferable decision rule.
    people = {k: set(map(int, caches[k]["subject_id"])) for k in caches}
    assert people["train"].isdisjoint(people["val"]), "train/val patient leakage"
    assert people["train"].isdisjoint(people["test"]), "train/test patient leakage"
    assert people["val"].isdisjoint(people["test"]), "val/test patient leakage"
    dx_ids = candidate_tokens(args.vocab)
    labels = {k: labels_for(v, dx_ids) for k, v in caches.items()}
    init = checkpoint_diagnosis_weight(args.ckpt, dx_ids)
    assert init.shape[1] == caches["train"]["gold"].shape[1]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    heads = {"Original": init}
    if args.common_readout:
        common = common_endpoint_weight(args.common_readout, dx_ids)
        if common.shape != init.shape:
            raise ValueError("common readout shape %s != checkpoint rows %s" %
                             (tuple(common.shape), tuple(init.shape)))
        heads["Common-Rollout"] = common
    fit_meta = {}
    for display, domain in (("Head-Gold", "gold"), ("Head-Generated", "generated"),
                            ("Head-Mixed", "mixed")):
        w, meta = fit_one(display, init,
                          domain_arrays(caches["train"], labels["train"], domain),
                          domain_arrays(caches["val"], labels["val"], domain),
                          device, args.epochs, args.batch_size, args.lr,
                          args.weight_decay, args.patience, args.seed)
        heads[display], fit_meta[display] = w, meta

    test = caches["test"]
    result = {"config": vars(args),
              "feature_provenance": {k: caches["test"][k]
                                     for k in ("read_frac", "sampling_seed", "time_seed",
                                               "seed_scheme")},
              "n": {k: len(labels[k]) for k in labels},
              "rank_eval_dtype": "bfloat16",
              "fit": fit_meta, "metrics": {"generated": {}, "gold": {}},
              "paired": {"generated": {}, "gold": {}}}
    ranks = {"generated": {}, "gold": {}}
    for test_domain in ("generated", "gold"):
        print("\n同一批 %s test trajectories" % test_domain, flush=True)
        for name, weight in heads.items():
            rr = ranks_for(weight, test[test_domain], labels["test"], device, args.batch_size)
            ranks[test_domain][name] = rr
            met = {"top1": float(np.mean(rr < 1)), "top5": float(np.mean(rr < 5)),
                   "top10": float(np.mean(rr < 10)), "mean_rank": float(np.mean(rr)),
                   "median_rank": float(np.median(rr))}
            met.update(probability_metrics(weight, test[test_domain], labels["test"],
                                           device, args.batch_size, args.ece_bins))
            result["metrics"][test_domain][name] = met
            print("%-15s Top1 %6.2f%% | Top10 %6.2f%% | mean rank %.1f | "
                  "NLL %.4f Brier %.4f ECE %.4f" % (
                name, 100 * met["top1"], 100 * met["top10"], met["mean_rank"],
                met["nll"], met["brier"], met["ece_toplabel"]))
    # Two baselines answer different questions:
    #   adapted - Original  : does frozen readout adaptation improve the
    #                         actually deployed checkpoint head?
    #   Generated - Gold    : holding the fitting procedure fixed, is the gain
    #                         specifically generated-domain adaptation rather
    #                         than merely refitting a linear classifier?
    comparisons = [
        ("Head-Gold", "Original"),
        ("Head-Generated", "Original"),
        ("Head-Mixed", "Original"),
        ("Head-Generated", "Head-Gold"),
        ("Head-Mixed", "Head-Gold"),
    ]
    if "Common-Rollout" in heads:
        comparisons.extend([
            ("Head-Generated", "Common-Rollout"),
            ("Head-Mixed", "Common-Rollout"),
            ("Common-Rollout", "Original"),
        ])
    for test_domain in ("generated", "gold"):
        print("\n%s-domain paired differences" % test_domain, flush=True)
        for name, baseline in comparisons:
            key = name + "-" + baseline
            base = ranks[test_domain][baseline]
            result["paired"][test_domain][key] = {}
            for k in (1, 5, 10):
                a = (ranks[test_domain][name] < k).astype(float)
                b = (base < k).astype(float)
                lo, hi = cluster_bootstrap_diff(a, b, test["subject_id"], seed=args.seed)
                d = float(np.mean(a - b))
                result["paired"][test_domain][key]["top%d" % k] = {
                    "delta": d, "ci95": [lo, hi],
                    "both_correct": int(np.sum((a == 1) & (b == 1))),
                    "adapted_only": int(np.sum((a == 1) & (b == 0))),
                    "baseline_only": int(np.sum((a == 0) & (b == 1))),
                    "both_wrong": int(np.sum((a == 0) & (b == 0)))}
                print("%-27s Top%-2d %+.2fpp [%+.2f,%+.2f]" % (
                    name + " - " + baseline, k, 100 * d, 100 * lo, 100 * hi))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save({"heads": heads, "dx_ids": dx_ids, "fit": fit_meta}, args.out + ".pt")
    # Preserve paired per-stay ranks so later stopped/runaway, diagnosis-family
    # and evidence-availability audits do not need to refit the heads.  The
    # stable UID fields make the join to the free-generation JSON explicit.
    rank_dump = {
        "subject_id": np.asarray(test["subject_id"], dtype=np.int64),
        "row_start": np.asarray(test["row_start"], dtype=np.int64),
        "primary_token": np.asarray(test["primary_token"], dtype=np.int64),
    }
    for test_domain, by_head in ranks.items():
        for name, rr in by_head.items():
            key = "%s__%s" % (test_domain, name.lower().replace("-", "_"))
            rank_dump[key] = np.asarray(rr, dtype=np.int32)
    np.savez(args.out + ".ranks.npz", **rank_dump)
    with open(args.out + ".json", "w") as fh:
        json.dump(result, fh, indent=2)
    print("saved %s.{pt,json,ranks.npz}" % args.out)


if __name__ == "__main__":
    main()
