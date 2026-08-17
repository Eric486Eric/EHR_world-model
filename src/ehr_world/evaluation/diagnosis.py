#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""eval_stay_primary.py -- 住院原生帧的【主诊断 top-k】评测(读法 A)。

问题设定和病人级那套完全不同,所以是重写不是打补丁:
    病人级:给一生的前 1/3,自由生成余生
    住院级:给【表头 + 前史 + 本次住院到第 h 小时为止】,问这次住院的主诊断是什么

读法 A(本脚本)
----------------
把前缀喂进去做一次前向,取【最后一个位置】的 logits,限制在"可能当主诊断"的 token
集合里排序,看真实主诊断排第几。这是不额外训练任何东西就能问语言模型的标准问法,
和 eval_tf.py 对病人级模型做的是同一件事。

⚠️ 它测的是"在所有诊断里,模型认为哪个最可能出现",不是一个训练过的分类器。
   报告时要说清楚,别和词袋基线(top-1 12.70% / top-10 38.07%)混着讲 —— 那个是
   直接拟合的分类器,口径不同。

读点(相对 t_start 的小时数)
---------------------------
    0 = 入院时刻 / 6h / 24h / 48h / 出院前(全给)

⚠️ **一律截在 t_end 之前,出院簇一行都不给。** 实测 7.5% 的 stay 在 t_end 上除了诊断
   还挂着 EDDX(656)、生命体征(48)、护理记录(35),这些也一并切掉 —— 宁可少给,
   不能漏答案。前缀长度:入院时刻中位 20 / 全给中位 110 / p90 712。

分层
----
    读点 × {急诊来 / 非急诊} × {首次住院 / 复诊} × {全部 / 排掉化疗放疗 + 既往史码}

最后那一档是硬要求,不是可选项:test 里主诊断是化疗/放疗的占 1.36%,其中 67.7% 前史里
已经出现过化疗 —— "照抄前史再猜一次化疗"必中,白送 0.92 个百分点的 top-1,对着 12.70%
的基线是相对虚高 7.2%。两个数都报才诚实。

置信区间
--------
**按【病人】聚类的 bootstrap。** 同一个病人的多次住院高度相关,按 stay 重采样会把有效
样本量高估 —— test 里 27,185 条住院只来自 ~11,000 个病人。

用法:
    python3 eval_stay_primary.py --ckpt <run>.pt                    # 全量 test
    python3 eval_stay_primary.py --ckpt <run>.pt --limit 2000       # 快速看
"""
import os
import csv
import json
import argparse
from collections import Counter, defaultdict

import numpy as np

_TRAIN_FREQ, _LAB_T = {}, np.array([], dtype=np.int64)

from ehr_world import config                                      # noqa: E402
from ehr_world.evaluation.trajectory_metrics import ref_cut, frac_cut_row  # noqa: E402
from ehr_world.data.stay_loader import (truncate_head_tail,       # noqa: E402
                               C_SID, C_T, C_TOK, C_DT, C_CENS, C_FIRST, C_FG, C_ORD)

READ_POINTS = [(0, "入院时刻"), (6, "+6h"), (24, "+24h"), (48, "+48h"), (None, "出院前(全给)")]


# ====================================================================== 纯逻辑(可单测)
def candidate_tokens(vocab_rows):
    """能当主诊断的 token 集合。规则逐字对应 build_stay_index_v9.pick_primary:

      - 命名空间是 PHECODE 或 EXT
      - 不是 STATUS:*        (DNR / 姑息治疗 / 吸烟史,当主诊断临床上错)
      - 不是 PHECODE:*H      (既往史变体)

    返回升序的 token id 数组。这就是 top-k 的分母 —— 报告里必须写出它多大,
    不然 recall@10 没法和随机基线比。
    """
    out = []
    for r in vocab_rows:
        n = r["event_name"]
        ns = n.split(":")[0]
        if ns not in ("PHECODE", "EXT"):
            continue
        if ns == "PHECODE" and n.endswith("H"):
            continue
        out.append(int(r["token_id"]))
    return np.array(sorted(out), dtype=np.int64)


def build_prefix(seg, t_start, t_end, hours, n_header, max_ctx, frac=None, cur_start=0):
    """切出读点 h 的前缀。返回 (token 数组, t_minute 数组)。

    两条硬规则:
      ① 一律 `t < t_end` —— 出院簇一行都不给,哪怕它是个化验(实测 7.5% 的 stay
         在 t_end 上挂着 EDDX/体征)。这是防泄漏的底线。
      ② 超长就【保头 n_header 行 + 保尾】,和 StayLoader 训练时的截断规则一模一样。
         纯保尾会把表头切掉,那模型在评测时看到的输入结构和训练时不一致。
    """
    # ⚠️ 切点【调 ref_cut / frac_cut_row 那两个函数】,不在这里写第二份公式 ——
    #    下面对截断规则立的规矩,对切点同样适用。BLEU 的参考段用的也是它们,两边
    #    一漂,前缀里已经给过的 token 就会被当成"该生成的"再算一次,分数白涨。
    if frac is not None:
        # 按【本次住院段的比例】切(给前 frac,生成剩下)
        sub = seg[:frac_cut_row(seg[:, C_T], cur_start, frac)]
    else:
        sub = seg[seg[:, C_T] <= ref_cut(t_start, t_end, hours)]
    # ⚠️ 截断规则【调 stay_loader 里那一个函数】,不在这里抄一份。
    #    训练时怎么裁的,评测就得怎么裁 —— 抄两份迟早漂,这个项目已经吃过亏。
    sub, _ = truncate_head_tail(sub, max_ctx, n_header)
    return sub[:, C_TOK].astype(np.int64), sub[:, C_T].astype(np.int64)


def filter_services(sel, services, index_path):
    """把索引数组 sel 限制到指定的【入院科室】。services 为空则原样返回。

    services 例:"MED,CMED,OMED,NMED" = 内科(项目筛选口径:"跟测量有关的
    疾病,内科病")。

    ⚠️ 换人群会连带换掉【频率先验的地板】。实测 top-10 先验:全 test 14.77%,
       内科 20.16%。内科的数必须和内科自己的地板比,拿全 test 的旧地板比是送分。

    科室取 transfertime 最早的那条(入院科室)。用转科后的科室是拿未来当输入。
    """
    if not services:
        return sel
    sp = os.path.join(os.path.dirname(index_path), "stay_service.npz")
    assert os.path.exists(sp), \
        "要按科室筛就得先有 %s —— 跑 need/scripts/build_stay_service.py" % sp
    z = np.load(sp)
    names = [str(x) for x in z["names"]]
    code = {s: i for i, s in enumerate(names)}
    want = []
    for s in services.split(","):
        s = s.strip()
        if not s:
            continue
        assert s in code, "科室代码 %r 不在 services 表里。可选:%s" % (s, ",".join(names))
        want.append(code[s])
    assert want, "--services 给了但一个有效代码都没有"
    before = len(sel)
    out = sel[np.isin(z["service"][sel], want)]
    assert len(out), "按 %s 筛完一条都不剩" % services
    print("  人群:%s -> %d / %d 条 (%.2f%%)" % (services, len(out), before,
                                                100.0 * len(out) / before))
    # ⚠️ 断言【请求的每一个科室都真的生效了】。传参链上任何一环把逗号吃掉(SLURM 的
    #    --export 就会),这里只会安静地少筛几个科室 —— 评测照跑照出数,只是人群变了,
    #    然后被拿去和另一个人群的表并排比。实测已经发生过一次。
    _got = set(np.unique(z["service"][out]).tolist())
    _want = set(want)
    assert _got <= _want and len(_got) > 0, "筛出来的科室 %s 不在请求的 %s 里" % (_got, _want)
    assert len(services.split(",")) == len([x for x in services.split(",") if x.strip()]), \
        "services 里有空项,多半是逗号被传参链吃掉了:%r" % services
    return out


def select_stays(S, n, seed=0, services="", index_path="", split=2):
    """选评测人群:split + 有主诊断,可再按入院科室筛,然后随机抽 n 条。升序返回。

    ⚠️ 筛在抽样【之前】。反过来("抽 3000 再筛内科")只剩 2000 出头,而且各分片
       长度会随机变,合并端的分片断言会红。

    ⚠️ 这是【教师强制评测和自由生成评测共用的唯一出处】。两边必须用同一个函数、
       同一个 seed,否则选出来的是两批不同的病人 —— 那样 "TF 天花板 − 自由生成"
       的差里就混着人群差异,而这个差正是我们要拿来判断 exposure bias 有多大的。
       (2026-08-06 修:eval_stay_primary 原来是 sel[:limit] 取索引顺序的前 N 条,
        eval_stay_freegen 是这里的随机抽样,两边根本不是同一批。)

    split 是编码后的值(train 0 / val 1 / test 2),默认 test。加这个参数是因为
    eval_stay_primary 支持 --split,而这里原来把 2 写死了。
    """
    sel = np.flatnonzero((S["split"] == split) & (S["has_primary"] == 1))
    sel = filter_services(sel, services, index_path)
    rng = np.random.default_rng(seed)
    sel = rng.choice(sel, min(n, len(sel)), replace=False)
    sel.sort()
    return sel


def cluster_bootstrap(values, patient_ids, n_boot=2000, seed=0):
    """按【病人】聚类的 bootstrap 95% CI。

    重采样的单位是【病人】不是【住院】:同一病人的多次住院高度相关,按住院重采样
    会假装样本相互独立,把置信区间算窄。
    """
    values = np.asarray(values, dtype=np.float64)
    if len(values) == 0:
        return float("nan"), float("nan")
    pid = np.asarray(patient_ids)
    order = np.argsort(pid, kind="stable")
    v, p = values[order], pid[order]
    bounds = np.flatnonzero(np.concatenate([[True], p[1:] != p[:-1]]))
    starts = bounds
    ends = np.concatenate([bounds[1:], [len(v)]])
    csum = np.concatenate([[0.0], np.cumsum(v)])
    per_sum = csum[ends] - csum[starts]                       # 每个病人的值之和
    per_cnt = (ends - starts).astype(np.float64)
    npat = len(starts)
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    for b in range(n_boot):
        j = rng.integers(0, npat, npat)
        out[b] = per_sum[j].sum() / max(per_cnt[j].sum(), 1.0)
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


# ====================================================================== 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--frame", default=os.path.join(os.path.dirname(config.FRAME), "frame_stay.npy"))
    ap.add_argument("--index", default=os.path.join(os.path.dirname(config.FRAME), "stay_index.npz"))
    ap.add_argument("--vocab", default=os.path.join(os.path.dirname(config.LABELS), "labels_v9_stay.csv"))
    ap.add_argument("--force_agg", default="", choices=["", "attn", "mean"],
                    help="评测时【强制】覆盖模型的池化方式。--force_agg mean 把训好的注意力"
                         "换成均匀平均:准确率掉多少 = 注意力的【选择性】值多少。"
                         "⚠️ 这是 off-distribution 干预(训练时是 attn),掉了只能说明"
                         "'选择性被用上了',不能说明'均匀池化训出来会更差' —— 后者要靠"
                         "从头用 mean 训的对照臂(05_pooling_aggregation/mean_pure)")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--max_ctx", type=int, default=4096)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0,
                    help="只评【索引顺序】的前 N 条(快速看)。⚠️ 不能和 eval_stay_freegen 并排比")
    ap.add_argument("--n", type=int, default=0,
                    help="随机抽 N 条(seed=0),和 eval_stay_freegen --n 选出【同一批】。"
                         "要做 TF-vs-自由生成的对比就用这个,不要用 --limit")
    # ⚠️ 和 eval_stay_freegen 的同名参数【逐字对称】(默认值、断言、替换语义都一样)。
    #    存在的理由:TF 的天花板必须和自由生成在【同一个读点】上量。用按小时的读点
    #    去比按比例的自由生成,差的不只是 TF-vs-自由生成,还差了"完整上下文 vs 三成
    #    上下文" —— 实测 TF 分读点是 入院6.66% / +6h 13.59% / +24h 20.04% /
    #    +48h 23.17% / 出院前 26.22%,拿 26.22% 去减自由生成的 6.73% 会把头顶空间
    #    夸大成 19.5pp。
    ap.add_argument("--read_frac", type=float, default=0.0,
                    help="按【本次住院段的比例】切:给前 f。设了就【替换】上面那五个"
                         "按时间的读点。要和 eval_stay_freegen --read_frac 用同一个值。例:0.3")
    ap.add_argument("--services", default="",
                    help='只评这些入院科室,逗号分隔。内科用 "MED,CMED,OMED,NMED"。空 = 全部')
    ap.add_argument("--baseline_only", action="store_true",
                    help="只算训练集频率先验这个下界,不加载模型 —— 不需要 GPU / checkpoint")
    ap.add_argument("--out_json", default="")
    args = ap.parse_args()
    assert args.ckpt or args.baseline_only, "要么给 --ckpt,要么用 --baseline_only"

    if not args.baseline_only:
        import torch
        from ehr_world.model import architecture as EM             # noqa: E402

    with open(args.vocab) as f:
        vrows = list(csv.DictReader(f))
    NAME = {int(r["token_id"]): r["event_name"] for r in vrows}
    DISP = {int(r["token_id"]): r["display_name"] for r in vrows}
    N_VOCAB = max(NAME) + 1
    CAND = candidate_tokens(vrows)
    CAND_POS = {int(t): i for i, t in enumerate(CAND)}

    z = np.load(args.index, allow_pickle=False)
    S = {c: z[c] for c in z["cols"]}
    n_header = int(S["n_header"][0]) if "n_header" in S else 0
    d = np.load(args.frame, mmap_mode="r")

    # A-FRAME-1 【帧必须和 checkpoint 训练时用的是同一个】。2026-08-06 踩过:
    #   --frame 的默认值指向 data/frame_v9_fullpop/frame_stay.npy(带次诊断,每条 9 个),
    #   而 stay4Bv2/v3 是在 scratch 的 frame_v9_stay2 上训的(单主诊断,每条 1 个)。
    #   两个帧 stay 数一样(545,797)、test 数一样(27,185),【所有断言都过】,评测正常跑完
    #   出数 —— 只有"真实诊断个数 1 vs 9"这一行泄露了不对。默认值害的,不是漏传参数,
    #   所以守卫要在这里,不能靠"记得传"。
    # ⚠️ 这里【单独】轻量读一次 ckpt 的 args:真正的 torch.load 在 300 多行之后,
    #    等到那时才校验就得先把 5.6GB 帧读完、模型建完,失败要等好几分钟。
    #    帧不对是致命的,越早响越好。
    _ck_frame = ""
    if args.ckpt and os.path.exists(args.ckpt):
        import torch as _t
        _ck_frame = _t.load(args.ckpt, map_location="cpu",
                            weights_only=False).get("args", {}).get("stay_frame", "")
    if _ck_frame:
        _a, _b = os.path.realpath(_ck_frame), os.path.realpath(args.frame)
        assert _a == _b, (
            "帧不匹配:checkpoint 是在\n    %s\n上训的,现在却在\n    %s\n上评。"
            "两个帧的 stay 数/test 数可能完全一样,断言全过、数照出,但参考序列不是一回事。\n"
            "加 --frame %s --index %s" % (_a, _b, _ck_frame,
                                          os.path.join(os.path.dirname(_ck_frame), "stay_index.npz")))
    sel = np.flatnonzero((S["split"] == {"train": 0, "val": 1, "test": 2}[args.split]) &
                         (S["has_primary"] == 1))
    sel = filter_services(sel, args.services, args.index)
    # A-EVAL-1:每一个真实主诊断都必须在候选集合里,否则 top-k 的分母就是错的
    bad = [int(t) for t in np.unique(S["primary_token"][sel]) if int(t) not in CAND_POS]
    assert not bad, "有 %d 个主诊断不在候选集合里:%s" % (len(bad), [NAME[t] for t in bad[:5]])
    if args.n:
        # ⚠️ 要和 eval_stay_freegen 并排比,就必须走【同一个 select_stays + 同一个
        #    seed】。--limit 是"取索引顺序的前 N 条",和自由生成的随机抽样【不是
        #    同一批病人】,拿两边的数相减等于把人群差异算进 exposure bias 里。
        assert not args.limit, "--n 和 --limit 只能给一个:前者随机抽(可比),后者取前 N 条(只够快速看)"
        sel = select_stays(S, args.n, seed=0, services=args.services, index_path=args.index,
                           split={"train": 0, "val": 1, "test": 2}[args.split])
    elif args.limit:
        print("  ⚠️ --limit 取的是索引顺序的前 %d 条,【不能】和 eval_stay_freegen --n 的"
              "随机抽样并排比。要比就用 --n。" % args.limit)
        sel = sel[:args.limit]

    print("=" * 78)
    print("住院级 主诊断 top-k(读法 A:最后位置 logits 限制在诊断集合内排序)")
    print("=" * 78)
    print("split=%s | 评测 %d 条住院 / %d 个病人 | 候选集合 %d 个 token"
          % (args.split, len(sel), len(np.unique(S["subject_id"][sel])), len(CAND)))
    print("随机基线 recall@10 = %.4f" % (10.0 / len(CAND)))

    CHEMO = {t for t, n in NAME.items() if n in ("PHECODE:197", "PHECODE:196")}
    HIST = {t for t, n in NAME.items() if n in ("PHECODE:433.31", "PHECODE:459.9")}
    DIRTY = CHEMO | HIST

    # ---------------------------------------------------------------- 下界:训练集频率先验
    # 所有住院用【同一个】排序,完全不看输入 —— 这是"零信息"的地板。
    # 模型的数字必须显著高过它,不然就是只学了个先验。
    tr = np.flatnonzero((S["split"] == 0) & (S["has_primary"] == 1))
    cnt = np.zeros(len(CAND), dtype=np.int64)
    for t in S["primary_token"][tr]:
        cnt[CAND_POS[int(t)]] += 1
    prior_rank = np.empty(len(CAND), dtype=np.int64)
    prior_rank[np.argsort(-cnt, kind="stable")] = np.arange(len(CAND))
    print("训练集里最常见的 5 个主诊断: %s"
          % [NAME[int(CAND[j])] for j in np.argsort(-cnt, kind="stable")[:5]])
    pr = np.array([prior_rank[CAND_POS[int(t)]] for t in S["primary_token"][sel]])
    _report("频率先验(零信息下界)", pr, sel, S, DIRTY, NAME)

    # ---------------------------------------------------------------- 出院诊断【集合】的靶子
    # 一次住院中位有 8 个出院诊断,只报"猜中第一个"太窄。集合指标和主诊断共用同一次前向,
    # 基本不要钱。
    #
    # ⚠️ 集合指标必须拆开报,理由和化疗那件事一模一样:实测出院诊断里【前史已经出现过】的
    #    占 31.8%(中位 21.4%),"照抄前史"这个零信息基线白拿三成召回。所以三个数一起给:
    #      全集合 / 只算前史里没有的新诊断 / 照抄前史基线
    print("\n预取出院诊断集合…", flush=True)
    TGT, HIST_SET = [], []
    for i in sel:
        i = int(i)
        seg = np.asarray(d[int(S["row_start"][i]):int(S["row_end"][i])])
        te = int(S["t_end"][i])
        cur = seg[seg[:, C_FG] == 1]
        tg = [CAND_POS[int(k)] for k in cur[cur[:, C_T] == te][:, C_TOK] if int(k) in CAND_POS]
        hs = [CAND_POS[int(k)] for k in seg[(seg[:, C_FG] == 0) &
                                            (seg[:, C_ORD] >= 8) & (seg[:, C_ORD] <= 10)][:, C_TOK]
              if int(k) in CAND_POS]
        TGT.append(np.array(sorted(set(tg)), dtype=np.int64))
        HIST_SET.append(np.array(sorted(set(hs)), dtype=np.int64))
    sz = np.array([len(x) for x in TGT])
    print("  集合大小 中位 %d | p75 %d | max %d" % (np.median(sz), np.percentile(sz, 75), sz.max()))
    # ⚠️ 基线的"预测"就是【整个前史集合】。
    #    第一版我写成了 intersect(前史, 答案) —— 那是开天眼:预测 ⊆ 答案,于是每个预测都命中,
    #    precision 恒等于 1(只有交集为空时算 0),报出来的 54.97% 其实是"前史里至少有一个
    #    答案的 stay 占比",根本不是精确率;F1 也跟着虚高。召回那一列碰巧是对的
    #    (hit/len(答案) 两种写法一样),所以 32.08% 不用改。
    _set_report("照抄前史(零信息基线)", HIST_SET, TGT, HIST_SET, sel, S, copy_baseline=True)

    if args.baseline_only:
        return

    # ---------------------------------------------------------------- 模型
    ck = torch.load(args.ckpt, map_location="cpu")
    a = ck["args"]
    assert a.get("stay"), "这个 checkpoint 不是 --stay 训出来的:%s" % args.ckpt
    dev = "cuda"
    # dt 桶数从 frame_meta.json 读,不写死 —— train.py 的 args 里没有这一项,
    # 写 44 在换 64 桶的帧时会静默错位(dt 头的类别数对不上)。
    n_dt = int(json.load(open(os.path.join(os.path.dirname(args.frame), "frame_meta.json")))
               ["n_dt_buckets"])
    # ---- head 4 的接线。⚠️ 不传这几个参数的话是【静默失效】:m.dx_pool 恒为 "off",
    #      诊断头那一列永远不出现,而 ckpt 里的 dx_query/dx_alpha/dx_proj 会变成
    #      unexpected_keys 被 strict=False 悄悄丢掉 —— 下面把 unexpected 也断言掉。
    _dx_ids = None
    # ⚠️ 用 `or "off"` 而不是 .get 的默认值:老 ckpt 里【没有】这个键(早于这个 flag),
    #    .get 走默认值没问题;但只要哪个 ckpt 存了显式的 None,`None != "off"` 就为真,
    #    评测会去建一个 ckpt 里根本没有的头,然后死在 missing_keys 断言上。
    _dxp_mode = a.get("dx_pool") or "off"
    if _dxp_mode != "off":
        # 词表必须取【帧同目录】那一份 = 训练时 StayLoader 用的那一份。
        # 走 config.LABELS 的默认路径是另一个跨目录漂移源(帧已经栽过三次了)。
        _vp = os.path.join(os.path.dirname(os.path.abspath(args.frame)), "labels_v9_stay.csv")
        if not os.path.exists(_vp):
            _vp = args.vocab
        with open(_vp) as _f:
            _vr = list(csv.DictReader(_f))
        # 规则逐字对应 train.py 里建 dx_ids 那几行,不许各写一份
        _dx_ids = [int(r["token_id"]) for r in _vr
                   if (r["event_name"].startswith("PHECODE:") and not r["event_name"].endswith("H"))
                   or r["event_name"].startswith("EXT:")]
        assert _dx_ids, "候选诊断集是空的,词表路径对吗:%s" % _vp
        # 训练日志里那行 "候选诊断 N 个" 必须和这里一致,不一致就是词表漂了
        print("  head 4:%s | 候选诊断 %d 个 | 词表 %s"
              % (_dxp_mode, len(_dx_ids), os.path.basename(_vp)))
    m = EM.build_ehr_qwen(dev, N_VOCAB, n_dt,
                          dx_pool=_dxp_mode, dx_ids=_dx_ids,
                          dx_residual=a.get("dx_residual", False),
                          dx_mask_hist=a.get("dx_mask_hist", False),
                          dx_pproj=a.get("dx_pproj", False),
                          dx_agg=a.get("dx_agg", "attn"),
                          dx_cand_query=a.get("dx_cand_query", "tied"),
                          dx_alpha_fix=a.get("dx_alpha_fix", -1.0),
                          dt_form=a.get("dt_form", "native"), alog_init=a.get("alog_init", "none"),
                          random_init=a.get("random_init", False),
                          # The checkpoint contains the complete learned input
                          # embedding and LM head; do not require the separate
                          # initialization artifact merely to reconstruct it.
                          semantic_emb=False,
                          rope_on_t=a.get("rope_on_t", True), rope_theta_t=a.get("rope_theta_t", 1e8),
                          dt_unit=a.get("dt_unit", 1.0), model_size=a.get("model_size", "4B"),
                          model_name_or_path=(a.get("model_name_or_path") or None),
                          semantic_embedding_path=(a.get("semantic_embedding_path") or None),
                          emb_tag="_stay")
    sd = {k.replace("_fsdp_wrapped_module.", "").replace("_checkpoint_wrapped_module.", "").replace("module.", ""): v for k, v in ck["model"].items()}
    miss = m.load_state_dict(sd, strict=False)
    # ⚠️ 步数必须打出来。best-val 是按 ce+dt 选的,【对诊断头是盲的】,而且各臂一旦先后
    #    进入平台期,_best.pt 就会冻在【不同的步】上 —— 那时横比各臂就混进了训练量差异。
    #    并排比之前先看这一行:步数不齐的对比不算数。
    print("载入 %s | 缺失参数 %d 个 | 多余 %d 个 | ckpt 存于 step %s (val %.4f)"
          % (os.path.basename(args.ckpt), len(miss.missing_keys), len(miss.unexpected_keys),
             ck.get("step", "?"), ck.get("val", float("nan"))))
    assert len(miss.missing_keys) == 0, "有参数没载进去:%s" % miss.missing_keys[:5]
    # ⚠️ unexpected 也必须为空。只断言 missing 的话,ckpt 里多出来的头(dx_query/dx_alpha/
    #    dx_proj)会被 strict=False 悄悄丢掉,评测照样跑完、照样出数,只是那个头根本没载 ——
    #    这正是 head 4 接线时踩到的失效模式:结果看起来完全正常,但测的是另一个模型。
    assert len(miss.unexpected_keys) == 0, \
        "ckpt 里有参数没被模型接住(说明建模型时漏传了对应开关):%s" % miss.unexpected_keys[:8]
    if args.force_agg:
        assert getattr(m, "dx_pool", "off") != "off", "--force_agg 只对有 head 4 的 ckpt 有意义"
        print("  ⚠️ 强制把池化方式从 %s 覆盖成 %s(评测时干预,不改权重)"
              % (getattr(m, "dx_agg", "attn"), args.force_agg))
        m.dx_agg = args.force_agg
    m.eval()
    CAND_T = torch.tensor(CAND, device=dev)
    # 分层用的两张小表。⚠️ 频率必须从【train split】统计 —— 拿 test 自己的频率分层
    # 等于用答案的分布给答案分组,那个"罕见病更难"的结论会是循环论证。
    global _TRAIN_FREQ, _LAB_T
    _tr = S["primary_token"][(S["split"] == 0) & (S["has_primary"] == 1)]
    _u, _c = np.unique(_tr, return_counts=True)
    _TRAIN_FREQ = dict(zip(_u.tolist(), _c.tolist()))
    _LAB_T = np.array(sorted(int(r["token_id"]) for r in vrows
                             if (r.get("event_type") or "").upper().startswith("LAB")
                             or r["event_name"].startswith("LAB:")), dtype=np.int64)

    # ---------------------------------------------------------------- 逐读点
    # "FRAC" 这个哨兵和 eval_stay_freegen 用同一个,两边的读点名也一样 —— 报表要
    # 并排放,名字一漂就对不上行。
    RP = READ_POINTS
    if args.read_frac > 0:
        assert 0 < args.read_frac < 1, "--read_frac 要在 (0,1) 之间"
        RP = [("FRAC", "前%d%%" % round(100 * args.read_frac))]
    res = {}
    for hours, hname in RP:
        seen_arr = np.zeros(len(sel), dtype=bool)      # 真主诊断已在前缀里出现过
        prefix_len = np.zeros(len(sel), dtype=np.int64)    # 分层协变量:前缀多长
        n_lab_prefix = np.zeros(len(sel), dtype=np.int64)  # 分层协变量:前缀里有多少化验
        # rank 之外还要 margin 和 p_true:光看 top-1 分不清"排名真的前移了"和"只是把
        # 概率质量往 top-1 堆"。margin>0 等价于 top-1 命中,但它的【大小】说明离翻盘
        # 还有多远;p_true 是校准量 —— 世界模型口径下比 accuracy 更该看的那个。
        marg = np.full(len(sel), np.nan)               # z_true − max_{j≠true} z_j
        ptrue = np.full(len(sel), np.nan)              # softmax 后真值拿到的概率
        marg_dx = np.full(len(sel), np.nan)
        ptrue_dx = np.full(len(sel), np.nan)
        ranks = np.full(len(sel), -1, dtype=np.int64)
        ranks_dx = np.full(len(sel), -1, dtype=np.int64)   # head 4 的读出(残差臂靠它才测得出)
        topk = [None] * len(sel)                       # 每条 stay 的 top-K 候选下标
        # 按前缀长度排序再分批 —— pad 少,而且因果注意力下右 pad 不影响真 token
        pre = []
        for j, i in enumerate(sel):
            i = int(i)
            seg = np.asarray(d[int(S["row_start"][i]):int(S["row_end"][i])])
            if hours == "FRAC":
                tok, tmin = build_prefix(seg, int(S["t_start"][i]), int(S["t_end"][i]),
                                         None, n_header, args.max_ctx,
                                         frac=args.read_frac, cur_start=int(S["cur_start"][i]))
            else:
                tok, tmin = build_prefix(seg, int(S["t_start"][i]), int(S["t_end"][i]),
                                         hours, n_header, args.max_ctx)
            pre.append((len(tok), j, tok, tmin))
        pre.sort(key=lambda x: x[0])

        with torch.no_grad():
            for b0 in range(0, len(pre), args.bs):
                chunk = pre[b0:b0 + args.bs]
                T = max(c[0] for c in chunk)
                B = len(chunk)
                ids = np.zeros((B, T), dtype=np.int64)
                dti = np.zeros((B, T), dtype=np.float32)
                last = np.zeros(B, dtype=np.int64)
                for bi, (L, j, tok, tmin) in enumerate(chunk):
                    ids[bi, :L] = tok
                    dti[bi, 1:L] = np.maximum(0, tmin[1:] - tmin[:-1])
                    last[bi] = L - 1
                tok_t = torch.tensor(ids, device=dev)
                dt_t = torch.tensor(dti, device=dev)
                # 和 train.py 一致用 fp32:bf16 的 8 位尾数会把 1 年的间隔量化到最近的
                # ~2.8 天,dt_form=log1p/clamped_linear 的门会吃到和训练时不同的时钟。
                # 现在 dt_form=native(门不看 Δt)所以无害,但口径先对齐,别留隐患。
                EM.set_dt(m, dt_t)
                pos = None
                if getattr(m, "rope_on_t", False):
                    tm = torch.cumsum(dt_t.float(), dim=1)
                    ar = torch.arange(T, device=dev).float().unsqueeze(0).expand(B, T)
                    pos = torch.stack([ar, tm, tm, tm], dim=0)
                h = m.backbone(input_ids=tok_t, position_ids=pos).last_hidden_state
                hl = h[torch.arange(B, device=dev), torch.tensor(last, device=dev)]     # (B,H) 最后位置
                lg = m.lm_head(hl).float()[:, CAND_T]                                   # (B,|CAND|)
                # ---- head 4 的读出(2026-08-06 加)。⚠️ 不加这个的话【残差臂的改进量测不出来】:
                #      训练时诊断头读的是 h_last + α·pooled,评测却只读 lm_head(h_last) ——
                #      辅助分支自己变强,这个指标纹丝不动。
                #      口径对齐:评测里"前缀末尾"就等于训练里的 dx_pos-1,所以 dx_pos := 前缀长度,
                #      池化范围 [0, dx_pos) 正好是整个前缀。α=0 时两个读出【精确相等】,
                #      所以这一列和上面那列可以直接并排比。
                if getattr(m, "dx_pool", "off") != "off":
                    _dxpos = torch.tensor(last, device=dev) + 1                          # 前缀长度
                    _dl, _ = m.dx_pool_logits(h, _dxpos, tok_t)                          # (B,|dx_ids|)
                    lg_dx = _dl.float()
                else:
                    lg_dx = None
                tk = torch.topk(lg, SET_K, dim=1).indices.cpu().numpy()                 # (B,K)
                for bi, (L, j, _, _) in enumerate(chunk):
                    tp = CAND_POS[int(S["primary_token"][int(sel[j])])]
                    ranks[j] = int((lg[bi] > lg[bi, tp]).sum().item())
                    topk[j] = tk[bi]
                    _z = lg[bi].clone(); _t = float(_z[tp]); _z[tp] = float("-inf")
                    marg[j] = _t - float(_z.max())
                    ptrue[j] = float(torch.softmax(lg[bi], -1)[tp])
                    if lg_dx is not None:
                        ranks_dx[j] = int((lg_dx[bi] > lg_dx[bi, tp]).sum().item())
                        _zd = lg_dx[bi].clone(); _td = float(_zd[tp]); _zd[tp] = float("-inf")
                        marg_dx[j] = _td - float(_zd.max())
                        ptrue_dx[j] = float(torch.softmax(lg_dx[bi], -1)[tp])
                    # 前缀就是喂进去的 token,直接查 —— 和训练侧 StayLoader 的 dx_seen 同义
                    _pt_np = tok_t[bi, :L].cpu().numpy()
                    seen_arr[j] = bool((_pt_np == int(S["primary_token"][int(sel[j])])).any())
                    prefix_len[j] = L
                    n_lab_prefix[j] = int(np.isin(_pt_np, _LAB_T).sum())
        assert (ranks >= 0).all()
        res[hname] = ranks
        _report(hname, ranks, sel, S, DIRTY, NAME, seen=seen_arr)
        _rank_margin(hname, ranks, marg, ptrue, seen_arr, S, sel)
        if (ranks_dx >= 0).any():
            _rank_margin(hname + " · head4", ranks_dx, marg_dx, ptrue_dx, seen_arr, S, sel)
        if (ranks_dx >= 0).any():
            _paired_report(ranks, ranks_dx, sel, S, seen_arr)
        if (ranks_dx >= 0).any():
            # 并排报:上面是 lm_head 的单点读出(和历史数字可比),这里是诊断头的读出。
            # α=0 时两者精确相等;差值就是残差分支【实际带来的】增量。
            print("\n  [head 4 读出] 同一批前缀,诊断头(池化/残差)的排名:")
            _report(hname + " · head4", ranks_dx, sel, S, DIRTY, NAME, seen=seen_arr)
        _set_report("模型 · %s" % hname, topk, TGT, HIST_SET, sel, S)

    if args.out_json:
        # ⚠️ 只 dump ranks 不够。要做【跨臂配对 rank 比较】就必须同时写出:
        #   ① sel —— 选了哪些 stay。select_stays 在 (seed, n, split) 相同时是确定的,
        #      但"应该相同"和"确实相同"是两回事,对齐前要拿它断言,别靠假设。
        #   ② 分层协变量 —— 尾部恶化到底出在哪类病例上,没有协变量就只能猜。
        _extra = {
            "sel": sel.tolist(),
            "stay_uid": S["stay_uid"][sel].tolist(),
            "subject_id": S["subject_id"][sel].tolist(),
            "primary_token": S["primary_token"][sel].tolist(),
            "seen": seen_arr.tolist(),
            "margin": [None if not np.isfinite(x) else float(x) for x in marg],
            "p_true": [None if not np.isfinite(x) else float(x) for x in ptrue],
            "margin_dx": [None if not np.isfinite(x) else float(x) for x in marg_dx],
            "p_true_dx": [None if not np.isfinite(x) else float(x) for x in ptrue_dx],
            "ranks_dx": ranks_dx.tolist(),
            "prefix_len": prefix_len.tolist(),
            "n_lab_prefix": n_lab_prefix.tolist(),
            "primary_train_freq": [int(_TRAIN_FREQ.get(int(t), 0))
                                   for t in S["primary_token"][sel]],
            "_meta": {"ckpt": args.ckpt, "n": len(sel), "seed": 0,
                      "read_frac": args.read_frac, "split": args.split,
                      "force_agg": args.force_agg,
                      "step": ck.get("step"), "val": ck.get("val")},
        }
        _extra.update({("ranks_%s" % k): v.tolist() for k, v in res.items()})
        json.dump(_extra, open(args.out_json, "w"))
        print("\n逐样本记录写出 %s (%d 条,含 rank/margin/p_true/分层协变量)"
              % (args.out_json, len(sel)))


SET_K = 20                       # 出院诊断集合的取 top-K(中位真值 8,p75 12,取 20 够宽)


def _set_report(tag, pred, TGT, HIST, sel, S, copy_baseline=False):
    """出院诊断【集合】的召回/精确率。

    三个数分开报,因为"照抄前史"能白拿三成召回(实测出院诊断里 31.8% 前史已出现过):
      全集合   —— 含老毛病复发,好看但虚
      新诊断   —— 只算前史里【没有】的,这才是"学到了东西"的证据
      前史部分 —— 老毛病那部分,和照抄基线直接可比
    """
    ks = (5, 10, 20) if not copy_baseline else (None,)
    print("\n  [出院诊断集合] %s" % tag)
    print("    %-8s %-9s %8s %8s %8s %8s"
          % ("取 top", "口径", "召回", "精确率", "F1", "n"))
    for K in ks:
        for nm, sub in (("全集合", None), ("新诊断", "new"), ("前史里有的", "old")):
            rec, pre_, f1, n = [], [], [], 0
            for j in range(len(sel)):
                t = TGT[j]
                if sub == "new":
                    t = np.setdiff1d(t, HIST[j], assume_unique=True)
                elif sub == "old":
                    t = np.intersect1d(t, HIST[j], assume_unique=True)
                if not len(t):
                    continue
                p = pred[j] if K is None else pred[j][:K]
                hit = len(np.intersect1d(p, t))
                rec.append(hit / len(t))
                pre_.append(hit / max(len(p), 1))
                f1.append(2 * hit / max(len(p) + len(t), 1))
                n += 1
            # ⚠️ 子行(新诊断 / 前史里有的)【只报召回】。
            #    精确率和 F1 的分母是完整的 top-K,而靶子已经被缩到子集了,所以那个数是
            #    "top-K 里有多少是新诊断且命中",不是"对新诊断集合的精确率" —— 模型这 K 个
            #    预测是冲着【全部】靶子去的,不是冲着子集去的,对子集谈精确率没有定义。
            #    这和照抄前史基线的精确率不可比。召回是有定义的:新诊断里找回了几个。
            if sub is None:
                print("    %-8s %-9s %7.2f%% %7.2f%% %7.3f %8d"
                      % ("前史" if K is None else "top-%d" % K, nm,
                         100 * np.mean(rec), 100 * np.mean(pre_), np.mean(f1), n))
            else:
                print("    %-8s %-9s %7.2f%% %8s %8s %8d"
                      % ("前史" if K is None else "top-%d" % K, nm,
                         100 * np.mean(rec), "—", "—", n))
        if copy_baseline:
            break


def _rank_margin(tag, ranks, marg, ptrue, seen, S, sel):
    """真值 token 的排名分布 + margin + 概率。

    ⚠️ top-1 只告诉你 margin 的【符号】。两个模型可以 top-1 相同而 margin 分布完全不同:
       一个是"稳稳压住第二名",另一个是"擦边"。margin 的中位数和分位数说明改进有多结实。
       p_true 是校准量:世界模型口径下,采样命中率 ≈ E[p_true],所以它直接预告自由生成
       能兑现多少 —— 比 accuracy 更接近"生成时会怎样"。
    """
    print("\n  [排名 / margin] %s" % tag)
    print("    %-16s %7s %8s %8s %9s %9s %9s"
          % ("分层", "n", "中位rank", "p90rank", "margin中位", "margin>0", "p_true均值"))
    for nm, m in (("全部", np.ones(len(sel), bool)),
                  ("新发主诊断", ~seen), ("前缀里已出现过", seen)):
        r, g, q = ranks[m], marg[m], ptrue[m]
        ok = np.isfinite(g)
        if not ok.any():
            continue
        print("    %-16s %7d %8.0f %8.0f %9.3f %8.1f%% %9.4f"
              % (nm, m.sum(), np.median(r), np.percentile(r, 90),
                 np.median(g[ok]), 100 * float((g[ok] > 0).mean()), float(np.mean(q[ok]))))


def _paired_report(r_lm, r_dx, sel, S, seen):
    """两个读出的【配对】比较。

    ⚠️ 不能拿两边的边际 CI 重不重叠来判断 —— 那是给独立样本用的。这里两个读出跑的是
       【同一批前缀、同一个模型】,配对差的方差远小于各自的方差,边际 CI 重叠得一塌糊涂
       时配对差仍可能显著。所以直接对【差】做按病人聚类的 bootstrap。
    """
    pid = S["subject_id"][sel]
    print("\n  [配对比较] head4 − lm_head(同一批前缀,按病人聚类 bootstrap)")
    print("    %-16s %8s %10s %10s %s" % ("分层", "n", "lm_head", "head4", "差值 95%CI"))
    for nm, m in (("全部", np.ones(len(sel), bool)),
                  ("新发主诊断", ~seen), ("前缀里已出现过", seen)):
        for K, kn in ((1, "top-1"), (10, "top-10")):
            a = (r_lm[m] < K).astype(np.float64)
            b = (r_dx[m] < K).astype(np.float64)
            lo, hi = cluster_bootstrap(b - a, pid[m])
            sig = "" if (lo <= 0 <= hi) else "  ← 显著"
            print("    %-16s %8d %9.2f%% %9.2f%%  [%+.2fpp, %+.2fpp]%s"
                  % (nm + " " + kn, m.sum(), 100 * a.mean(), 100 * b.mean(),
                     100 * lo, 100 * hi, sig))


def _report(hname, ranks, sel, S, DIRTY, NAME, seen=None):
    """seen: (len(sel),) bool —— 真实主诊断【在前缀里已经出现过】。

    ⚠️ 这一层是判断双头有没有用的【正判据】,不是总体准确率。实测 16.0%(test)的样本
       主诊断已在前缀里,照抄就能答对;这批样本会把总体数抬起来,掩盖住"对新发诊断
       到底有没有变强"。诊断头的价值只能在【新发主诊断】那一行上兑现。

    ⚠️ 别和 _set_report 里的"新诊断/前史里有的"混:那两个分的是【出院诊断集合】的召回,
       这里分的是【主诊断】top-k。两个量不同,数字不可比。
    """
    pid = S["subject_id"][sel]
    pt = S["primary_token"][sel]
    clean = ~np.isin(pt, list(DIRTY))
    strata = [
        ("全部", np.ones(len(sel), bool)),
        ("排掉化疗/放疗/既往史", clean),
        ("  急诊来", S["has_ed"][sel] == 1),
        ("  非急诊", S["has_ed"][sel] == 0),
        ("  首次住院", S["stay_ord"][sel] == 1),
        ("  复诊", S["stay_ord"][sel] > 1),
    ]
    if seen is not None:
        strata += [
            ("  ▶新发主诊断(判据)", ~seen),
            ("  前缀里已出现过", seen),
        ]
    print("\n--- 读点 %s ---" % hname)
    print("  %-22s %7s %8s %8s %8s %8s   %s"
          % ("分层", "条数", "top-1", "top-5", "top-10", "MRR", "top-10 的 95%CI(按病人聚类)"))
    for nm, mask in strata:
        r = ranks[mask]
        if not len(r):
            continue
        t1, t5, t10 = (r < 1).mean(), (r < 5).mean(), (r < 10).mean()
        mrr = (1.0 / (r + 1.0)).mean()
        lo, hi = cluster_bootstrap((r < 10).astype(float), pid[mask])
        print("  %-22s %7d %7.2f%% %7.2f%% %7.2f%% %8.3f   [%.2f%%, %.2f%%]"
              % (nm, len(r), 100 * t1, 100 * t5, 100 * t10, mrr, 100 * lo, 100 * hi))


if __name__ == "__main__":
    main()
