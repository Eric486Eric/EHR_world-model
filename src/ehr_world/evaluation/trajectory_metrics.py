#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""stay_freegen_metrics.py -- 住院自由生成的度量(纯函数,可单测,不碰 GPU)。

单独拆一个文件是为了能在没有 checkpoint 的时候就把逻辑验完 —— 这些函数拿手编的
token 序列就能测,期望值手算。

为什么这几个量
--------------
这次数据重做的起因是 [project-bundle-structure-breaks-freegen]:旧的病人级模型
**不知道该停**。实测它在"诊断坨已经结束"的位置仍然给"下一个还是诊断" 99.21%,
和"坨还在继续"时的 99.37% 只差 0.0016;对"一簇有几个"也是 0.994 的平线。
住院原生帧(一条 = 一次住院,以 EOS_STAY 收尾)就是为了修这个。

所以自由生成不是锦上添花,**它是这次重做的验收**。第一问不是"猜得准不准",是
"它现在会不会停"。度量按这个排:

    ① 会不会停      走到 EOS_STAY 的比例;生成长度 vs 真实长度
    ② 出院去向      恰好一个吗?是哪一个?
    ③ 诊断坨大小    生成几个 vs 真实几个(中位 8)
    ④ 住院多久      生成的总时长 vs 真实 LOS(中位 2.9 天)
    ⑤ 主诊断        EOS 前最后一个诊断 == 真主诊断?
    ⑥ 集合          生成的诊断集合 vs 真实集合

规矩(都是已定的,不重新发明)
------------------------------
  · Δt 用【中位数桶】解码,不采样不取期望 —— 见 architecture.decode_dt 的注释
  · 内容(token)照常采样
  · **不跟 copy 基线比**,只报模型自己的数
"""
from __future__ import print_function

import numpy as np

from ehr_world.evaluation.metrics_util import (bleu, brevity_penalty,
                                               ngram_precision, rouge_n, rougeL)


def ref_cut(ts, te, hours):
    """BLEU/ROUGE 的参考段从哪儿切:返回前缀的最后时刻 lim,参考 = 时刻 > lim 的真实 token。

    和 eval_stay_primary.build_prefix 用【同一条】截断规则,否则前缀里已经给过的
    token 会被又当成"该生成的",BLEU 白涨。

        hours=None -> lim = te-1,参考只剩出院簇(t == te)
        否则       -> lim = min(ts + hours*60, te-1),te-1 这个 clamp 是防泄漏:
                      任何读点都不许把出院簇本身喂进前缀

    ⚠️ 住院短于 hours 时两者会重合(如住 2 天时 +48h 读点 == 出院前读点),
       这不是 bug,但报表里两列会一模一样,要知道原因。
    """
    return (te - 1) if hours is None else min(ts + hours * 60, te - 1)


def frac_cut_row(t_col, cur_start, frac):
    """按【本次住院段的比例】切:给前 frac,生成剩下。返回行号边界 p(前缀 = seg[:p])。

    t_col 是整条序列的 t_minute 列,cur_start 是本次住院段的起始行号(索引里有)。

    ⚠️ 切点必须落在【时间戳边界】上,不能把同一时刻的一簇劈开 —— 同刻事件在我们
       帧里顺序是随机的(ord_key 可打乱档),劈开就等于泄漏"这一簇里还有什么"。
       所以往回退到那一簇的开头。

    ⚠️ 至少给 1 行、至少留 1 行:比例再极端也不能出现空前缀或空参考。
    """
    n = len(t_col) - cur_start
    p = cur_start + int(round(frac * n))
    lo, hi = cur_start + 1, len(t_col) - 1        # 前缀≥1行,参考≥1行
    p = min(max(p, lo), hi)
    # 就近对齐到簇边界。一律往回退的话,碰上大簇会退太多 —— 实测"给前 30%"会退成
    # 中位 25%、p10 只有 4.3%,那就不是这个读点说的意思了。
    back = p
    while back > cur_start and t_col[back] == t_col[back - 1]:
        back -= 1
    fwd = p
    while fwd < len(t_col) and t_col[fwd] == t_col[fwd - 1]:
        fwd += 1
    cand = [q for q in (back, fwd) if lo <= q <= hi]
    if not cand:
        return int(p)                             # 整段就一簇,躲不开,只能劈
    return int(min(cand, key=lambda q: (abs(q - p), q > p)))   # 距离相同时取靠前的


def copy_floor(given_tok, n_ref):
    """把前段循环重放到目标长度 —— 这个设定的【零预测能力地板】。

    为什么必须报:一次住院里同一批化验反复抽、同一套监护项反复记。给了前 30%,
    "把见过的接着重放"实测就有 BLEU-1 0.359 / BLEU-2 0.295(600 条内科 test)。
    不带这条线,BLEU 0.45 会被读成"模型很强",其实真本事只有 0.09。
    """
    g = list(given_tok)
    if not g or n_ref <= 0:
        return []
    return (g * (n_ref // len(g) + 1))[:n_ref]


def text_metrics(gen_tok, ref_tok):
    """⑦ BLEU-1..4 / ROUGE-1,2,L,外加 BP / p_n / 长度比。gen 和 ref 都是 token id 的
    【序列】(有序,含重复)。

    ⚠️ 口径必须写在报告里:参考段 88.4% 是 CHART/LAB/VITAL 的测量流,诊断类只占
       3.3%(1500 条 test 实测)。所以这组数主要在量"监护化验这条流对不对",
       不是"猜没猜中病"。要看病,看 ⑤ 主诊断 和 ⑥ 集合。

    ⚠️ 报告里 BLEU 不许单独出现,必须带 bp 和 len_ratio —— 理由见下面 bp 那行的注释。
    """
    g, r = list(gen_tok), list(ref_tok)
    b = bleu(g, r, max_n=4)          # 返回 dict {1:..,2:..,3:..,4:..},不是 list
    return {"bleu": [float(b[k]) for k in (1, 2, 3, 4)],
            # ⚠️ BLEU 必须拆开报,只报合成值会把"生成塌掉"读成"变好了"。
            # 实测(x8 加权 vs 无权重,内科 3000 条):生成长度均值 102.7 -> 69.2、
            # 生成/真实比值中位 0.97 -> 0.74,而 BLEU 反而 0.1732 -> 0.1853 且显著。
            # 原因是 BLEU = BP × geomean(p_n),p_n 的分母是生成长度 —— 写得少 p_n 就上去,
            # 涨幅盖过 BP 的惩罚。所以 BP(罚少写)和 p_n(奖写准)必须并排看:
            # 任何"BLEU 涨了"的结论,先确认 BP 没掉。
            "bp": float(brevity_penalty(g, r)),
            "p": [float(ngram_precision(g, r, k)) for k in (1, 2, 3, 4)],
            # 给人看的那个数:BP 是 len_ratio 的单调函数,但 BP 读不出"短了几成"。
            "len_ratio": float(len(g)) / len(r) if r else 0.0,
            # ⚠️ 叫 n_hyp 不叫 n_gen:summarize_rollout 已经有一个 n_gen,那个是
            # 【EOS 感知】的 rollout 长度(停了就只数到 EOS),merge_freegen 打印的是它。
            # 调用方是 r.update(text_metrics(...)),同名就会把那个字段静默覆盖掉。
            "n_hyp": len(g),
            "rouge1": float(rouge_n(g, r, 1)), "rouge2": float(rouge_n(g, r, 2)),
            "rougeL": float(rougeL(g, r)), "n_ref": len(r)}


def bleu_breakdown_lines(rows):
    """BLEU 拆开那两行的【唯一出处】。返回要打印的字符串列表(调用方自己 print)。

    抽出来是因为 eval_stay_freegen 和 merge_freegen 都要打,两份一漂就会出现
    "同一批分片在两个地方读出不同的 BP"。上面 ref_cut 是同样的理由。

    rows 里没有 bp 字段(旧版分片跑的)时返回一行提示,而不是静默不打 —— 静默
    等于让读报告的人以为"这次 BLEU 是干净的"。
    """
    if not rows:
        return []
    if "bp" not in rows[0]:
        return ["[拆开] BP/p_n:分片是旧版跑的,没有这两个字段 —— BLEU 单看不作数"]
    pn = np.array([r["p"] for r in rows], dtype=float)
    lr = np.array([r["len_ratio"] for r in rows], dtype=float)
    return [
        "[拆开] BP %.4f | p1 %.4f | p2 %.4f | p3 %.4f | p4 %.4f"
        % ((float(np.mean([r["bp"] for r in rows])),) + tuple(pn[:, k].mean() for k in range(4))),
        "[拆开] 生成/参考长度比 中位 %.3f | 均值 %.3f | 不到一半的 %.1f%%"
        % (np.median(lr), lr.mean(), 100.0 * (lr < 0.5).mean()),
    ]


def modality_mix(toks, vocab_ns):
    """一条序列里各事件类型(CHART/LAB/PROC/...)占的比例。返回 dict。

    ⚠️ 这是【世界模型】口径下最该报的东西,BLEU/ROUGE 都替代不了:
       BLEU 量的是和某一条参考的 n-gram 重合,而世界模型的主张是"生成的分布 ≈ 真实分布"。
       一个模型可以 BLEU 很低(具体抽到哪几个化验和参考不同)但分布完全正确 —— 那才是
       忠实的模拟器;反过来 BLEU 不错但把 40% 的 LAB 生成成 CHART,主张就不成立。
    """
    from collections import Counter as _C
    c = _C(vocab_ns.get(int(t), "?") for t in toks)
    n = max(sum(c.values()), 1)
    return {k: v / n for k, v in c.items()}


def mix_distance(a, b):
    """两个类型分布的总变差距离(0=完全一致,1=完全不重叠)。

    用 TVD 而不是 KL:某个类型在一边为 0 时 KL 会发散,而"模型一次都没生成 PROC"
    恰恰是最该被量化而不是被判成无穷大的情况。TVD 有界、可读作"错配的质量比例"。
    """
    return 0.5 * sum(abs(a.get(k, 0.0) - b.get(k, 0.0)) for k in set(a) | set(b))


def summarize_rollout(gen_tok, gen_t, t0, vocab_ns, eos_tok, disp_toks, cand_set):
    """把一条 rollout 归纳成一组数。

    gen_tok  : 生成出来的 token 序列(不含种子前缀)
    gen_t    : 每个生成 token 的累计时刻(分钟,绝对值)
    t0       : 种子结束时的时刻,用来算"生成了多长的住院"
    vocab_ns : token_id -> 命名空间(PHECODE / LAB / STAY / ...)
    eos_tok  : EOS_STAY 的 token id
    disp_toks: 出院去向 token 的集合
    cand_set : 能当主诊断的 token 集合(诊断候选集)

    返回一个 dict。**停不下来的情况必须能和"停下来了"区分开** —— 所以 stopped
    是显式字段,而不是靠 len(gen_tok) < max_new 去猜。
    """
    gen_tok = list(gen_tok)
    gen_t = list(gen_t)
    eos_at = next((i for i, k in enumerate(gen_tok) if k == eos_tok), -1)
    stopped = eos_at >= 0
    # 停下来了就只看 EOS 之前的部分;没停就整条都算(它确实生成了这么多)
    body = gen_tok[:eos_at] if stopped else gen_tok
    body_t = gen_t[:eos_at] if stopped else gen_t

    disp = [k for k in body if k in disp_toks]
    dx = [k for k in body if k in cand_set]
    return {
        "stopped": bool(stopped),
        # 含 EOS,但【不含 EOS 之后的】。generate(stop_tok=EOS) 本来就会停在那儿,
        # 但这个函数不该依赖调用方的好意 —— 换个 rollout 路径喂进来就会把尾巴也数进去。
        "n_gen": (eos_at + 1) if stopped else len(gen_tok),
        "n_body": len(body),
        "n_disp": len(disp),
        "disp_tok": disp[0] if disp else -1,
        "n_dx": len(dx),
        "dx_set": sorted(set(dx)),
        # 最后一个诊断 = 模型给的主诊断(帧里主诊断就排在 EOS 前面)
        "last_dx": dx[-1] if dx else -1,
        # 生成的住院时长(分钟):从种子结束到最后一个生成事件
        "gen_span": (body_t[-1] - t0) if body_t else 0.0,
    }


def stop_stats(rows):
    """① 会不会停。rows = summarize_rollout 的结果列表。"""
    n = len(rows)
    if not n:
        return {}
    st = np.array([r["stopped"] for r in rows])
    return {"n": n, "stop_rate": float(st.mean()),
            "n_gen_median": float(np.median([r["n_gen"] for r in rows])),
            "n_gen_p90": float(np.percentile([r["n_gen"] for r in rows], 90))}


def disp_stats(rows):
    """② 出院去向:恰好一个吗。多于一个说明模型没学会"一次住院只出院一次"。"""
    c = np.array([r["n_disp"] for r in rows])
    return {"exactly_one": float((c == 1).mean()), "zero": float((c == 0).mean()),
            "more_than_one": float((c > 1).mean()), "mean": float(c.mean())}


def count_stats(gen, true, name):
    """③/④ 生成的个数(或时长)对不对。报中位数、以及带符号的相对偏差。

    ⚠️ 用【中位数】不用均值:生成长度是重尾的(停不下来的那些会拖飞均值),
       均值会让一小撮失控样本主导整张表。
    """
    g = np.asarray(gen, dtype=np.float64)
    t = np.asarray(true, dtype=np.float64)
    ok = np.isfinite(g) & np.isfinite(t)
    g, t = g[ok], t[ok]
    if not len(g):
        return {}
    return {"name": name, "n": int(len(g)),
            "gen_median": float(np.median(g)), "true_median": float(np.median(t)),
            "ratio_median": float(np.median(g / np.maximum(t, 1e-9))),
            "abs_err_median": float(np.median(np.abs(g - t)))}


def set_prf(pred_set, true_set):
    """⑥ 集合的 召回/精确率/F1。两边都是 token id 的集合。

    ⚠️ 这里的精确率是【有定义】的:预测集合是模型自己吐出来的,不是取 top-K,
       所以分母就是它自己的大小。这和 eval_stay_primary 里 top-K 的情况不同,
       那边给子集报精确率是没定义的(见那个文件的注释)。
    """
    p, t = set(pred_set), set(true_set)
    if not t:
        return None
    hit = len(p & t)
    rec = hit / len(t)
    pre = hit / len(p) if p else 0.0
    f1 = 2 * hit / (len(p) + len(t)) if (p or t) else 0.0
    return {"recall": rec, "precision": pre, "f1": f1,
            "n_pred": len(p), "n_true": len(t)}
