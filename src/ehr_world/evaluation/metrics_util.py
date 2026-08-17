# -*- coding: utf-8 -*-
"""Pure-python downstream-eval metrics (NO torch) so they are unit-testable and shared across evals.
  bleu1        -- BLEU-1 = raw unigram clipped precision (length-independent, no BP; used by fulltraj)
  bleu         -- cumulative BLEU-1..N (BP * geomean of clipped n-gram precisions) -> {1:..,2:..,3:..,4:..}
  ngram_precision / brevity_penalty -- BLEU building blocks
  rouge_n      -- ROUGE-N F_beta on clipped n-gram overlap
  rougeL       -- ROUGE-L = LCS-based F (beta 1.2)
  setf1_at     -- bounded token-SET F1 at time horizons (concurrency-order invariant)
"""
import math
from collections import Counter


def bleu1(h, r):
    hn = Counter(h); rn = Counter(r)
    return sum(min(c, rn[g]) for g, c in hn.items()) / max(sum(hn.values()), 1)


def _ngram_counts(seq, n):
    return Counter(tuple(seq[i:i + n]) for i in range(len(seq) - n + 1)) if len(seq) >= n else Counter()


def ngram_precision(hyp, ref, n):
    """Clipped modified n-gram precision p_n = Σ min(hyp_count, ref_count) / #hyp n-grams (0 if hyp has < n)."""
    hn = _ngram_counts(hyp, n); rn = _ngram_counts(ref, n)
    denom = sum(hn.values())
    return sum(min(c, rn[g]) for g, c in hn.items()) / denom if denom else 0.0


def brevity_penalty(hyp, ref):
    lh, lr = len(hyp), len(ref)
    if lh == 0:
        return 0.0
    return 1.0 if lh > lr else math.exp(1.0 - lr / lh)


def bleu(hyp, ref, max_n=4):
    """Cumulative BLEU-1..max_n on ONE pair: BLEU-k = BP * (p_1 ... p_k)^(1/k). Any zero precision zeroes
    that order and all higher ones (geometric mean). Returns {1:.., 2:.., ...}. bleu[1] == BP * bleu1."""
    bp = brevity_penalty(hyp, ref)
    out = {}; prod = 1.0; alive = True
    for k in range(1, max_n + 1):
        p = ngram_precision(hyp, ref, k)
        if p <= 0.0:
            alive = False
        if alive:
            prod *= p
            out[k] = bp * (prod ** (1.0 / k))
        else:
            out[k] = 0.0
    return out


def rouge_n(hyp, ref, n, beta=1.2):
    """ROUGE-N F_beta on clipped n-gram overlap (beta=1.2 favours recall, ROUGE-1.5.5 default)."""
    hn = _ngram_counts(hyp, n); rn = _ngram_counts(ref, n)
    overlap = sum(min(rn[g], hn[g]) for g in rn)
    hc = sum(hn.values()); rc = sum(rn.values())
    if not hc or not rc:
        return 0.0
    P = overlap / hc; R = overlap / rc
    return (1 + beta ** 2) * R * P / (R + beta ** 2 * P) if (R + beta ** 2 * P) else 0.0


def lcs(a, b):
    m, n = len(a), len(b)
    if not m or not n:
        return 0
    dp = [0] * (n + 1)
    for i in range(1, m + 1):
        p = 0; ai = a[i - 1]
        for j in range(1, n + 1):
            t = dp[j]; dp[j] = p + 1 if ai == b[j - 1] else max(dp[j], dp[j - 1]); p = t
    return dp[n]


def rougeL(h, r, beta=1.2):
    if not h or not r:
        return 0.0
    l = lcs(h, r); R = l / len(r); P = l / len(h)
    return (1 + beta ** 2) * R * P / (R + beta ** 2 * P) if (R + beta ** 2 * P) else 0.0


def setf1_at(R, G, t0, horizons):
    """BOUNDED set-F1 at horizons. For each horizon h take the SET of tokens whose absolute time falls in
    (t0, t0+h] and compare true-vs-generated as sets, so within-timestamp concurrency order is irrelevant.
    R,G = [(tok, abs_time)]; t0 = seed-end time. Returns {h: f1}."""
    out = {}
    for h in horizons:
        rs = set(tk for tk, tt in R if tt <= t0 + h)
        gs = set(tk for tk, tt in G if tt <= t0 + h)
        tp = len(rs & gs); prec = tp / len(gs) if gs else 0.0; rec = tp / len(rs) if rs else 0.0
        out[h] = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return out
