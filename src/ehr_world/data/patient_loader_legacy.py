#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""dataloader_v9.py -- feed the v9 master frame to the Qwen3.5+GDN three-head model.

Reads frame_v9/frame_stage1.npy (later frame_full.npy), columns:
    [subject_id, t_minute, token_id, dt_bucket, cens, cluster_first]

Per batch it produces everything the lm/dt heads (+ optional dx head) + Δt injection need:

  input_ids   (B,T)  the event tokens                         -> Qwen lm_head (CE)
  dt_inject   (B,T)  REAL minutes since previous event        -> injected into GDN decay g (D5)
  tgt_token   (B,T)  next-token target (teacher forcing)      -> lm_head CE target
  tgt_dtbkt   (B,T)  which of 64 buckets the gap-to-next is   -> 64-bucket head target
  cens        (B,T)  0 exact | 1 interval | 2 right           -> selects survival likelihood
  dt_loss_m   (B,T)  1 where dt loss is computed              -> ONLY cluster-first (D2: 85% Δt=0 masked)
  pad_mask    (B,T)  1 real / 0 pad

Two different Δt (this is the subtlety, do NOT conflate):
  - dt_inject[i] = t[i] - t[i-1]   gap BEFORE token i -> how much the state decays entering i
  - tgt_dtbkt[i] = bucket of the gap AFTER token i    -> what the time head must predict at i
Both come from the frame: t_minute (col 1) gives dt_inject; dt_bucket (col 3) is the head target.

Cluster shuffling (D8): within one timestamp the token order is an arbitrary hash. Each epoch we
re-shuffle the order of tokens sharing a timestamp -> order-agnostic autoregressive = the correct
factorisation of the concurrent-set distribution. eval must shuffle too.
"""
import numpy as np
import csv as _csv
from ehr_world.config import LABELS as _LABELS, N_DX, FRAME_META as _FRAME_META


# SHARED, reproducible patient split -- a pure function of subject_id (canonical across every experiment,
# needs no file). FULL-COHORT phase: 90% train / 5% val / 5% test = 95% PRETRAINING (train + early-stop val)
# and a 5% held-out DOWNSTREAM TEST set that is NEVER seen in pretraining -> downstream evals are leakage-free.
# (measured on the 364,627 population: 89.97 / 4.97 / 5.06%.) The pilot used an 8/1/1 split.
def split_of(sid):
    h = (int(sid) * 2654435761) % 100
    if h < 5:                                   # 5% downstream held-out TEST (not in pretraining)
        return "test"
    if h < 10:                                  # 5% pretraining early-stop / best-val
        return "val"
    return "train"                              # 90% pretraining


# P1 dx_head: at each hosp_discharge anchor predict the multi-hot SET of same-cluster PHECODE diagnoses.
# EDDX (ED working dx) are all background -- context the model sees, never a dx target -- and ed_depart is
# NOT a prediction anchor. The token layout is DERIVED from the shipped vocab (config.LABELS) so it can never
# drift from the frame's ids (the OLD hardcoded 21..1220 / 1221..1668 / 1979..1985 were the 2065-pilot layout
# and now point at the WRONG tokens: 1979 is an EDDX code, PHECODE really runs 31..1765). PHECODE is
# contiguous -> dx_index = tid - _PHE_LO. The anchor is kept FIRST in its (shuffled) cluster so the diagnoses
# fall strictly AFTER the prediction point (no within-cluster leak into the dx target).
_lbl_rows = list(_csv.DictReader(open(_LABELS)))
_tid = {r["event_name"]: int(r["token_id"]) for r in _lbl_rows}
_phe = sorted(int(r["token_id"]) for r in _lbl_rows if r["event_name"].startswith("PHECODE:"))
_PHE_LO, _PHE_HI = _phe[0], _phe[-1]                      # contiguous PHECODE range (e.g. 31..1765)
DX_ANCHORS = np.array(sorted(_tid[n] for n in _tid if n.startswith("STAY:hosp_discharge")), np.int64)
assert N_DX == len(_phe), "config.N_DX=%d != #PHECODE=%d in %s -- update config.N_DX" % (N_DX, len(_phe), _LABELS)

# P5 anti-leakage: end-of-life filter. 57% of deaths have vasopressors in the last 7 days -- scoring a
# model on that terminal cascade measures nothing. `_eol_trim` drops rows within `buf` minutes before
# death (INCLUDING the DEATH token) so an EOL-sensitive eval must predict from >=7d out. NO-OP without a
# DEATH row. MUST stay OFF for training (would delete the pre-death dynamics the model should learn).
EOL_BUFFER_MIN = 10080                           # 7 days
DEATH_TOK = _tid["DEATH"]                         # 12 (derived from vocab)

def _eol_trim(seg, buf=EOL_BUFFER_MIN):
    d = np.flatnonzero(seg[:, 2] == DEATH_TOK)
    if len(d) == 0:
        return seg                               # survivor / censored -- nothing to trim
    t_death = seg[d[0], 1]
    return seg[seg[:, 1] <= t_death - buf]        # may be empty for a death within `buf` of the first event


class FrameLoader:
    def __init__(self, npy_path, block_size=8192, seed=0, device="cpu", pad_id=0,
                 shuffle_clusters=True, split=None, eol_trim=False, dt_loss_all=False, icd_only=False,
                 delphi_time=False, phecode_input=False):
        # mmap, NOT a resident load. The full-pop frame is 8.4 GB and train.py builds a train AND a val loader on
        # EVERY one of the 8 FSDP ranks -> a plain np.load costs 16 x 8.4 = 135 GB of host RAM and blew past
        # --mem=200G (this is what OOM-killed run4B_phe/run9B_phe). Memory-mapped, all 16 loaders share ONE
        # page-cached copy. Safe because self.data is only ever READ: every writer copies first (seg[keep],
        # seg[order], .copy()), and a read-only mmap turns any missed in-place write into a loud error.
        self.data = np.load(npy_path, mmap_mode="r")      # (N, 6) int64
        self.block = block_size
        self.device = device
        self.pad_id = pad_id
        self.shuffle_clusters = shuffle_clusters
        self.rng = np.random.default_rng(seed)
        # per-patient contiguous spans (frame is written patient-contiguous)
        sid = self.data[:, 0]
        cut = np.flatnonzero(np.diff(sid)) + 1
        starts = np.concatenate([[0], cut])
        ends = np.concatenate([cut, [len(sid)]])
        spans = list(zip(starts.tolist(), ends.tolist()))
        if split is not None:                             # keep only patients in this split (train/val/test)
            spans = [(s, e) for (s, e) in spans if split_of(self.data[s, 0]) == split]
        self.spans = spans                                # [(s,e), ...] one per patient in split
        self.split = split
        self.eol_trim = eol_trim                          # P5: EOL 7-day filter (eval only; NEVER for train)
        self.dt_loss_all = dt_loss_all                    # B3: dt loss on ALL tokens (off) vs cluster-first (on)
        self.icd_only = icd_only                          # FOREGROUND=PHECODE discharge dx only: CE scores ONLY a
        #   PHECODE next-token; every other token (measurements, EDDX, ...) stays in input_ids as BACKGROUND
        #   context but its CE target is -100 (ignored). Clean confirmed-disease-trajectory objective.
        self.delphi_time = delphi_time                    # Delphi time construction: emit age (DAYS) + targets_age
        #   (next token's age) so the model can add an age-embedding and use the continuous exponential time loss.
        self.n_dt_buckets = int(self.data[:, 3].max()) + 1
        self.phecode_input = phecode_input                # ABLATION: input = ONLY {sex, DEATH, PHECODE} (drop
        #   measurements + EDDX). Tests whether the measurement BACKGROUND helps predict diagnoses. Δt/dt_bucket
        #   are recomputed as gap-to-next-DIAGNOSIS (not next-event) so the diagnosis-interval time is what's modeled.
        if phecode_input:
            import json
            self.dt_edges = np.asarray(json.load(open(_FRAME_META))["dt_edges_min"], dtype=np.float64)

    def _phecode_filter(self, seg):
        """Keep only {MALE,FEMALE,DEATH,PHECODE} rows and RECOMPUTE dt_bucket/cens/cluster_first on the filtered
        stream: dt_bucket = bisect_right(dt_edges, gap-to-next-distinct-timestamp) (== the frame builder), cens 0
        interior / 0 if last is DEATH else 2 right-censored, cluster_first = first token at each timestamp."""
        tok = seg[:, 2]
        keep = (tok == 2) | (tok == 3) | (tok == DEATH_TOK) | ((tok >= _PHE_LO) & (tok <= _PHE_HI))
        seg = seg[keep]
        if len(seg) < 2:                                  # 0/1 surviving rows: must NOT keep the full-stream
            if len(seg):                                  # dt_bucket/cens, which describe a gap to an event we
                seg = seg.copy()                          # just filtered out. Right-censor -> loss exactly 0.
                seg[:, 3] = 0; seg[:, 4] = 2; seg[:, 5] = 1
            return seg
        seg = seg.copy()
        tmn = seg[:, 1]
        ut, inv = np.unique(tmn, return_inverse=True)     # ut = sorted distinct timestamps (clusters)
        cg = np.empty(len(ut), dtype=np.int64)
        cg[:-1] = ut[1:] - ut[:-1]; cg[-1] = -1            # gap to next cluster; last cluster censored
        g = cg[inv]                                       # per-token gap to next distinct timestamp
        bkt = np.searchsorted(self.dt_edges, np.maximum(g, 0), side="right")   # == bisect_right(dt_edges, gap)
        seg[:, 3] = np.clip(bkt, 0, self.n_dt_buckets - 1).astype(seg.dtype)
        # cens on the RECOMPUTED stream. An interior gap runs between two OBSERVED diagnosis timestamps, so it is
        # exactly observed (0); the frame's own cens codes describe a gap to a different next-event and do not
        # transfer (verified against frame_stage1: all 11,800 DEATH rows carry cens=0, and cens=1 is unrelated to
        # death). The LAST cluster has no observed next event -> right-censored (2), whose survival term is exactly
        # 0. The old code emitted 0/"exact" whenever the stream ended in DEATH, putting a hard point mass on bucket
        # 0 -- i.e. training the dt head that something follows the death token immediately.
        seg[:, 4] = np.where(g >= 0, 0, 2).astype(seg.dtype)
        first = np.zeros(len(seg), dtype=seg.dtype); first[0] = 1
        first[1:] = (tmn[1:] != tmn[:-1]).astype(seg.dtype)
        seg[:, 5] = first
        return seg

    def __len__(self):
        return len(self.spans)

    def _one_patient(self, s, e):
        """Slice one patient, shuffle within clusters, crop/pad to block_size, build all tensors."""
        seg = self.data[s:e]                              # (L, 6)
        if self.eol_trim:                                 # P5: drop last-7d-before-death (EOL eval only; OFF for train)
            trimmed = _eol_trim(seg)
            seg = trimmed if len(trimmed) else seg[:1]     # degenerate: death within 7d of first event -> keep 1 row
        if self.phecode_input:                            # ABLATION: keep only sex/DEATH/PHECODE, recompute dt on it
            seg = self._phecode_filter(seg)
        # ---- D8: shuffle order WITHIN each timestamp (cluster) ------------------------------------
        if self.shuffle_clusters and len(seg) > 1:
            t = seg[:, 1]
            tk = seg[:, 2]                                     # tokens -- to keep dx anchors cluster-first
            order = np.arange(len(seg))
            # group by identical t, permute each group
            gcut = np.flatnonzero(np.diff(t)) + 1
            for gs, ge in zip(np.concatenate([[0], gcut]), np.concatenate([gcut, [len(t)]])):
                if ge - gs > 1:
                    rows = np.arange(gs, ge)
                    anc = np.isin(tk[rows], DX_ANCHORS)        # P1: anchor first, diagnoses shuffled AFTER it
                    order[gs:ge] = np.concatenate([rows[anc], self.rng.permutation(rows[~anc])])
            seg = seg[order]
            # cluster_first must be recomputed after shuffle: first row of each timestamp group
            first = np.zeros(len(seg), dtype=np.int64)
            tt = seg[:, 1]
            first[0] = 1
            first[1:] = (tt[1:] != tt[:-1]).astype(np.int64)
            seg = seg.copy()
            seg[:, 5] = first
        # ---- crop to block (keep the TAIL so death/censoring survives) ----------------------------
        if len(seg) > self.block:
            seg = seg[-self.block:]
        L = len(seg)
        tok = seg[:, 2]
        tmin = seg[:, 1]
        dtbkt = seg[:, 3]
        cens = seg[:, 4]
        cfirst = seg[:, 5]
        # dt_inject = gap before each token (0 for first)
        dt_inject = np.zeros(L, dtype=np.float32)
        dt_inject[1:] = np.maximum(0, tmin[1:] - tmin[:-1]).astype(np.float32)
        # P1: dx anchors + the same-cluster diagnosis dx_indices (anchor is cluster-first -> leak-free)
        at_dx = np.isin(tok, DX_ANCHORS)
        isdiag = (tok >= _PHE_LO) & (tok <= _PHE_HI)                    # PHECODE only (EDDX are context, not targets)
        dx_index = tok - _PHE_LO                                         # single contiguous range; valid where isdiag
        dx_rows = [(int(p), dx_index[(tmin == tmin[p]) & isdiag].astype(np.int64))
                   for p in np.flatnonzero(at_dx)]
        return tok, dt_inject, dtbkt, cens, cfirst, at_dx.astype(np.int64), dx_rows, tmin

    def get_batch(self, batch_size):
        idx = self.rng.integers(0, len(self.spans), size=batch_size)
        B, T = batch_size, self.block
        input_ids = np.full((B, T), self.pad_id, dtype=np.int64)
        dt_inject = np.zeros((B, T), dtype=np.float32)
        tgt_token = np.full((B, T), -100, dtype=np.int64)     # -100 = ignore in CE
        tgt_dtbkt = np.full((B, T), -100, dtype=np.int64)
        cens = np.zeros((B, T), dtype=np.int64)
        dt_loss_m = np.zeros((B, T), dtype=np.int64)
        pad_mask = np.zeros((B, T), dtype=np.int64)
        at_dx = np.zeros((B, T), dtype=np.int64)              # P1: 1 at discharge/depart anchors
        dx_target = np.zeros((B, T, N_DX), dtype=np.float32)  # P1: multi-hot diagnosis set at anchors
        age = np.zeros((B, T), dtype=np.int64)                # Delphi-time: age in DAYS (0 unless delphi_time)
        tgt_age = np.zeros((B, T), dtype=np.int64)            # Delphi-time: age of the NEXT token (gap-to-next)
        for b, pi in enumerate(idx):
            s, e = self.spans[pi]
            tok, dti, dtb, cn, cf, adx, dxr, tmin = self._one_patient(s, e)
            L = len(tok)
            input_ids[b, :L] = tok
            dt_inject[b, :L] = dti
            pad_mask[b, :L] = 1
            if self.delphi_time:
                a = (tmin // 1440).astype(np.int64)           # age in DAYS
                age[b, :L] = a
                if L > 1: tgt_age[b, :L - 1] = a[1:]           # age of the NEXT token = gap-to-next target
                if L: tgt_age[b, L - 1] = a[-1]               # last token: no next -> gap 0
            # teacher forcing: predict token[i+1] from position i
            if L > 1:
                nxt = tok[1:]
                if self.icd_only:                          # FOREGROUND: keep only PHECODE (discharge dx) targets;
                    nxt = np.where((nxt >= _PHE_LO) & (nxt <= _PHE_HI), nxt, -100)  # all else -> ignored background
                tgt_token[b, :L - 1] = nxt
            # time head target at position i = gap AFTER token i = dt_bucket[i]; loss only on cluster_first
            tgt_dtbkt[b, :L] = dtb
            cens[b, :L] = cn
            dt_loss_m[b, :L] = 1 if self.dt_loss_all else cf   # D2/B3: cluster-first (on) vs all tokens (off)
            at_dx[b, :L] = adx
            for p, idxs in dxr:                               # scatter multi-hot into the anchor row
                if len(idxs):
                    dx_target[b, p, idxs] = 1.0
        return self._to_torch(dict(
            input_ids=input_ids, dt_inject=dt_inject, tgt_token=tgt_token,
            tgt_dtbkt=tgt_dtbkt, cens=cens, dt_loss_m=dt_loss_m, pad_mask=pad_mask,
            at_dx=at_dx, dx_target=dx_target, age=age, targets_age=tgt_age))

    def _to_torch(self, d):
        import torch
        out = {}
        for k, v in d.items():
            t = torch.from_numpy(v)
            out[k] = t.to(self.device, non_blocking=True) if self.device != "cpu" else t
        return out


if __name__ == "__main__":
    import sys
    from ehr_world.config import FRAME
    p = sys.argv[1] if len(sys.argv) > 1 else FRAME
    dl = FrameLoader(p, block_size=2048, seed=1)
    print("patients:", len(dl), "| dt buckets:", dl.n_dt_buckets)
    b = dl.get_batch(4)
    for k, v in b.items():
        print("  %-11s %s %s" % (k, tuple(v.shape), v.dtype))
    # sanity: dt_loss_m fraction should be ~14.8% of real tokens
    import numpy as _np
    m = b["dt_loss_m"].numpy(); pad = b["pad_mask"].numpy()
    print("  dt_loss fraction of real tokens: %.1f%% (expect ~15%%)" % (100 * m.sum() / max(pad.sum(), 1)))
    print("  cens mix in batch:", dict(zip(*[x.tolist() for x in _np.unique(b["cens"].numpy()[pad == 1], return_counts=True)])))
