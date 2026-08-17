#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""eval_stay_freegen.py -- 住院级【自由生成】评测。这是这次数据重做的验收。

为什么这是验收而不是加分项
--------------------------
重做的起因(memory: project-bundle-structure-breaks-freegen)是旧的病人级模型
**不知道该停**:实测它在"诊断坨已经结束"的位置仍然给"下一个还是诊断" 99.21%,
和"坨还在继续"时的 99.37% 只差 0.0016;对"一簇有几个"是 0.994 的平线。
住院原生帧(一条 = 一次住院,以 EOS_STAY 收尾)就是为了修这个。

所以第一问不是"猜得准不准",是**"它现在会不会停"**。

做法
----
给一个读点的前缀(和 eval_stay_primary 用同一个 build_prefix,同一套截断规则),
自由 roll 到 EOS_STAY 或 max_new 为止,然后量七件事(⑦ 是 BLEU/ROUGE):

    ① 会不会停      走到 EOS 的比例 | 生成长度 vs 真实
    ② 出院去向      恰好一个吗
    ③ 诊断坨大小    生成几个 vs 真实几个
    ④ 住院多久      生成的跨度 vs 真实 LOS
    ⑤ 主诊断        EOS 前最后一个诊断 == 真主诊断
    ⑥ 出院诊断集合   召回/精确率/F1(这里的精确率【有定义】——预测集合是模型自己吐的)

⚠️ max_new 必须报截断率,而且"没停下来"只在【真实长度 ≤ max_new】的样本上算。
   实测本次段行数 中位 86 / p75 178 / p90 570 / max 20886:
       max_new=128 只覆盖 65.6%,256 覆盖 81.4%,512 覆盖 88.8%,1024 覆盖 94.7%
   预算给小了会得到一个假的坏结论 —— 模型"停不下来"其实是没轮到它停。

规矩(都是已定的)
  · Δt 用【中位数桶】解码(architecture.decode_dt 的默认),内容照常采样
  · **不跟 copy 基线比**,只报模型自己的数
  · 置信区间按【病人】聚类

用法:
    python3 eval_stay_freegen.py --ckpt <run>.pt --n 3000
    python3 eval_stay_freegen.py --ckpt <run>.pt --shard 0/8 --dump out.json   # 分片
"""
import os
import csv
import json
import argparse

import numpy as np

from ehr_world import config                                           # noqa: E402
from ehr_world.evaluation.diagnosis import (                            # noqa: E402
    build_prefix, candidate_tokens, cluster_bootstrap, select_stays)
from ehr_world.evaluation.trajectory_metrics import (modality_mix, mix_distance,  # noqa: E402
                                  summarize_rollout, stop_stats,        # noqa: E402
                                  disp_stats, count_stats, set_prf,
                                  bleu_breakdown_lines, ref_cut, text_metrics,
                                  frac_cut_row, copy_floor)
from ehr_world.data.stay_loader import C_T, C_TOK, C_FG, C_ORD          # noqa: E402

# rollout 是 O(T^2),跑不起 eval_stay_primary 那五个读点。挑这三个:
#   入院时刻 / +24h  —— 长程滚动,考"会不会停、生成得像不像一次住院"
#   出院前(全给)   —— ⚠️ 这个读点【必加】。它的参考正好只剩出院簇,实测
#                       CHART 0% / LAB 0% / 诊断类 78.4%(1000 条 test),
#                       中位只要生成 11 个 token。BLEU/ROUGE 只有在这个读点上
#                       量的才是"猜没猜中病";另两个读点 85% 是监护化验流。
#                       而且它最便宜,不加白不加。
READ_POINTS = [(0, "入院时刻"), (24, "+24h"), (None, "出院前(全给)")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--frame", default=os.path.join(os.path.dirname(config.FRAME), "frame_stay.npy"))
    ap.add_argument("--index", default=os.path.join(os.path.dirname(config.FRAME), "stay_index.npz"))
    ap.add_argument("--vocab", default=os.path.join(os.path.dirname(config.LABELS), "labels_v9_stay.csv"))
    ap.add_argument("--n", type=int, default=3000, help="抽多少条 test 住院")
    ap.add_argument("--max_new", type=int, default=1024, help="rollout 步数上限(覆盖 94.7%%)")
    ap.add_argument("--max_ctx", type=int, default=4096)
    ap.add_argument("--temp", type=float, default=1.0)
    # ---- 贪心退化的解药。2026-08-06 实测:temp=0 把主诊断从 6.47% 翻倍到 12.87%,
    #      但 22.7% 的 rollout 停不下来(EOS 100%->77.3%)、BLEU-1 跌 43%。
    #      top-k/top-p 限制在高概率集合里但保留随机性,正是为这种情况设计的。
    ap.add_argument("--true_dt", action="store_true",
                    help="时间【教师强制】、token 自由生成:时钟按真实 Δt 序列推进,而不是"
                         "由 dt 头解码。"
                         "⚠️ 加这个是因为时间头的簇语义是错的(79.2%% 的簇是多 token,簇内"
                         "dt 桶 100%% 相同且 99%% 非零 -> 生成时每个 token 都推进一次时钟,"
                         "跨度膨胀约 6 倍)。而生成的 Δt 会喂回 set_dt 和时间 RoPE,所以"
                         "【token 序列本身】也被污染 —— 不加这个,测的就不是'模型想象的病程"
                         "好不好',而是'模型在错误时钟下会乱成什么样'。"
                         "代价:不是完全自由的 rollout。但它把 token 生成质量和时间头正确性"
                         "解耦,后者已知是坏的。时间头修好后应当去掉这个开关重测。")
    ap.add_argument("--n_samples", type=int, default=1,
                    help="每个 stay 采几条 rollout。1(默认)=旧行为。"
                         "⚠️ 世界模型口径下忠实采样本来就是随机的,单次采样报出来的 BLEU "
                         "是一次抽签;多采几条取平均,并报单次采样的波动幅度")
    ap.add_argument("--top_k", type=int, default=0, help="只在概率最高的 k 个里采样。0=不限")
    ap.add_argument("--top_p", type=float, default=0.0, help="核采样:累计概率 p 以内。0=不限")
    ap.add_argument("--time_decode", default="median",
                    choices=["median", "expected", "sample", "mode",
                             "conditional_median", "conditional_sample", "conditional_mode"],
                    help="conditional_* 三臂共享 p0>=0.5 的 boundary 判定，只改变 B>0 后 q 的读法")
    ap.add_argument("--sampling_seed", type=int, default=0,
                    help="event-token sampling RNG seed；decoder 配对臂必须相同")
    ap.add_argument("--time_seed", type=int, default=0,
                    help="time sampling 的独立 CPU RNG seed；避免 sample-q 改写后续 token RNG")
    ap.add_argument("--dump_tok", action="store_true",
                    help="把生成/已给/该生成的 token 序列也写进 dump(诊断用,文件会大很多)")
    ap.add_argument("--read_frac", type=float, default=0.0,
                    help="按【本次住院段的比例】切:给前 f,自由生成剩下。设了就【替换】"
                         "上面那三个按时间的读点。例:0.3")
    ap.add_argument("--services", default="",
                    help='只评这些入院科室,逗号分隔。内科用 "MED,CMED,OMED,NMED"。'
                         '空 = 全 test')
    ap.add_argument("--shard", default="", help="i/N:只跑 sel[i::N],给 eval_shard.sbatch 用")
    ap.add_argument("--dump", default="", help="把逐条结果写成 json(分片合并用)")
    ap.add_argument("--dt_feedback", default="pred", choices=["pred", "clamp", "zero"],
                    help="【调试用的时间反馈隔离】,不是最终方法。"
                         "pred=正常闭环;clamp=预测的 Δt 截到 --dt_clamp 以内再喂回去;"
                         "zero=时钟冻住。目的是回答'是不是时间闭环拖死了 event 生成':"
                         "如果关掉反馈之后停止行为/诊断突然正常,污染源就是时间闭环,不是 pooling。"
                         "⚠️ 只改【喂回去的】值,记录的尾桶命中率等诊断量仍是模型原始输出。"
                         "⚠️ 别拿 clamp 当最终方案 —— 它不炸,但掩盖了模型真正的问题。")
    ap.add_argument("--dt_clamp", type=float, default=1440.0,
                    help="--dt_feedback clamp 的上限(分钟),默认 24h")
    ap.add_argument("--dt_max_bucket", type=int, default=-1,
                    help="生成住院内容时,把 dt 解码的支撑集限制到桶 <= 这个值(-1=不限制)。"
                         "⚠️ 定位是 coverage-risk operating point,【不是】hard support boundary:"
                         "K=25 覆盖段内正间隔的 99.9664%%,同时把单次解码跳跃限制在约 5.8 天。"
                         "K 以上【仍有】真实的段内间隔(0.0336%%),所以不能说'训练支撑到此为止'。"
                         "它限制的是低概率分类错误的最大物理代价,不提高时间头的分类准确率。"
                         "⚠️ 必须看报告里的【生效频次】—— 频繁生效说明模型还是想吐长间隔,"
                         "那是另一个要报告的问题,不能被这个限制悄悄盖住。")
    # ------------------------------------------------------------------ 三态 transition gate
    ap.add_argument("--gate", action="store_true",
                    help="按三态 transition gate 生成(--gate 训练的臂【必须】开)。"
                         "停止由 stop logit 决定,不再是'吐出 EOS_STAY'—— 那个 token "
                         "在这一臂的事件空间里根本不存在,不开的话它永远停不下来,"
                         "而报表会把它记成 100%% 跑飞。"
                         "⚠️ 跨度比的分母会自动换成【最后一个临床事件时刻】:gate 臂按设计"
                         "不建模'最后一次观测 -> 出院'那段(中位 586 分/P90 3196),"
                         "拿真实出院时刻当分母会让它假性偏短。原出院跨度另存 t_span_ref_disch,"
                         "只作 secondary descriptive,不能拿它和旧 EOS 臂做 primary 对比。")
    ap.add_argument("--gate_decode", choices=["sample", "argmax"], default="sample",
                    help="三态怎么解码。sample = 从 P(same/adv/stop) 忠实采样(默认,和事件采样一致);"
                         "argmax = 取最大。⚠️ gate 【不吃 --temp】:temp 是内容解码的旋钮,"
                         "拿它缩放 gate 等于直接调停止率,那测出来的'会不会停'就不是模型性质了。")
    ap.add_argument("--canonical_order", action="store_true",
                    help="评测时也按 (t, ord_key, token_id) 排同一时刻的事件。"
                         "⚠️ 训练用了 --canonical_order 的臂【必须】也开这个,否则 train/eval 错配:"
                         "模型只见过一种簇内序,评测却给帧的自然序(建帧时的源迭代顺序)。"
                         "随机排列训练的臂开不开都行(帧序是它见过的排列之一)。")
    ap.add_argument("--gold_cont", action="store_true",
                    help="额外算一路【gold 续写】对照:池化 30%% 真实 + 70%% 【真实】续写(而不是生成的),"
                         "同一个读出、同一批病人。这是性能上界,也是判'生成有没有稀释信号'的对照。"
                         "⚠️ 真实续写里含真实主诊断和 EOS,都要屏蔽掉,否则是直接看答案。"
                         "只多一趟 TF 前向,不用生成。")
    ap.add_argument("--dt_audit_bucket", type=int, default=25,
                    help="审计用的 K:每步记 mask【之前】的长间隔质量 M_{>K}=Σ_{k>K}p(k)。"
                         "⚠️ 和 --dt_max_bucket 无关 —— 测量永远做,干预可选。"
                         "只记'mask 生效几次'会掩盖两个健康度完全不同的模型:"
                         "M=1e-5 和 M=0.65 生成上都没有极端跳跃,但后者是模型本身就想吐长间隔。"
                         "负数=关闭审计。")
    ap.add_argument("--dt_reprs", default="auto",
                    help="桶代表值的 sidecar(build_dt_reprs.py 产出)。"
                         "auto=在帧目录下自动找 dt_bucket_reprs.json(找不到就退回几何中点);"
                         "geom=强制用几何中点;其它=显式路径。"
                         "而几何中点在桶 0(算出 0.0316,该是 0)和尾桶(人造右边界 -> 14.14 年)上明确错。")
    ap.add_argument("--trace", type=int, default=0,
                    help="给前 N 条留【逐步】轨迹并画对齐曲线:每一步的尾桶概率 P_t(b>=tail)、"
                         "解出的桶、Δt̂、分布熵。对齐到第一次异常跳跃,回答一个还没有证据的问题:"
                         "尾桶命中是第一颗多米诺(先命中->时钟跳->RoPE越界->概率暴涨),"
                         "还是最后一颗(普通误差先把状态推离分布->尾桶概率升->才命中)?"
                         "两者都能解释观测,但一个要修解码、一个要修表示/反馈。")
    ap.add_argument("--trace_tail_from", type=int, default=32,
                    help="从哪个桶起算'尾部'。默认 32 —— 实测段内训练样本为 0 的起点")
    ap.add_argument("--show", type=int, default=0,
                    help="逐条打印前 N 例的具体内容做 sanity check(真实/生成长度、停止原因、"
                         "三个诊断答案、Δt 序列、累计时间)。聚合数字对不代表每一条都合理 —— "
                         "长度比 1.00 可以是'一半太短一半太长'凑出来的。")
    args = ap.parse_args()

    import torch
    from ehr_world.model import architecture as EM

    torch.manual_seed(args.sampling_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.sampling_seed)

    vrows = list(csv.DictReader(open(args.vocab)))
    NAME = {int(r["token_id"]): r["event_name"] for r in vrows}
    N_VOCAB = max(NAME) + 1
    CAND = set(int(x) for x in candidate_tokens(vrows))
    # ⚠️ 排序过的候选列表 + 反查表。set 没有顺序,不能拿来当 logit 下标(踩过一次)。
    CANDL = sorted(CAND)
    CIX = {t: q for q, t in enumerate(CANDL)}
    EOS = next(t for t, n in NAME.items() if n == "EOS_STAY")
    DISP = {t for t, n in NAME.items() if n.startswith("STAY:hosp_discharge")}

    z = np.load(args.index, allow_pickle=False)
    S = {c: z[c] for c in z["cols"]}
    n_header = int(S["n_header"][0])
    d = np.load(args.frame, mmap_mode="r")
    # token_id -> event_type。给"生成的事件类型分布 vs 真实分布"用(世界模型的核心校准)。
    VNS = {}
    with open(args.vocab) as _f:
        for _r in csv.DictReader(_f):
            VNS[int(_r["token_id"])] = _r.get("event_type") or _r["event_name"].split(":")[0]
    edges = json.load(open(os.path.join(os.path.dirname(args.frame), "frame_meta.json")))["dt_edges_min"]

    sel = select_stays(S, args.n, seed=0, services=args.services, index_path=args.index)
    if args.shard:
        i, N = (int(x) for x in args.shard.split("/"))
        sel = sel[i::N]

    ck = torch.load(args.ckpt, map_location="cpu")
    a = ck["args"]
    assert a.get("stay"), "这个 ckpt 不是 --stay 训出来的"
    # A-FRAME-1 和 eval_stay_primary 同一条规则:帧必须是 checkpoint 训练时那个。
    # 2026-08-06 踩过 —— 默认 --frame 指向 frame_v9_fullpop(每条 9 个诊断),而
    # stay4Bv2/v3 训在 frame_v9_stay2(每条 1 个)。两帧 stay 数/test 数完全一样,
    # 断言全过、评测跑完出数,只有"③ 诊断个数 真实 1.0 vs 9.0"泄露了不对。
    _ckf = a.get("stay_frame", "")
    if _ckf:
        assert os.path.realpath(_ckf) == os.path.realpath(args.frame), (
            "帧不匹配:checkpoint 训在\n    %s\n现在评在\n    %s\n"
            "加 --frame %s --index %s"
            % (os.path.realpath(_ckf), os.path.realpath(args.frame), _ckf,
               os.path.join(os.path.dirname(_ckf), "stay_index.npz")))
    dev = "cuda"
    _CT = torch.tensor(CANDL, device=dev)     # 候选 token 张量,gen_rank 用
    # 桶代表值:给了 sidecar 就用经验中位数,否则退回几何中点(行为和从前逐位相同)
    _REPRS = None
    _rp = (os.path.join(os.path.dirname(os.path.abspath(args.frame)), "dt_bucket_reprs.json")
           if args.dt_reprs == "auto" else args.dt_reprs)
    _RSRC = "geom"
    _REFC = None
    if args.dt_reprs == "geom":
        _rp = ""
        print("  桶代表值:几何中点(--dt_reprs geom 显式指定)")
    elif os.path.exists(_rp):
        _rj = json.load(open(_rp))
        assert int(_rj["n_dt_buckets"]) == len(edges) + 1, \
            "sidecar 的桶数 %s 和帧的 %d 对不上" % (_rj["n_dt_buckets"], len(edges) + 1)
        _REPRS = _rj["repr"]
        _REFC = _rj.get("count_in")      # 训练集段内的桶直方图,给 Δt 分布 TVD 当参照
        _RSRC = os.path.basename(_rp)
        print("  桶代表值:经验中位数(%s) | 段内有样本的最高桶 %s"
              % (os.path.basename(_rp), _rj.get("max_bucket_in_stay")))
    elif args.dt_reprs not in ("auto", "geom"):
        raise SystemExit("--dt_reprs 指了 %s 但文件不存在" % _rp)
    elif args.dt_reprs == "auto":
        print("  ⚠️ 桶代表值:几何中点(没找到 %s)。尾桶会解出 14.14 年"
              "(开口区间的右边界是 pad_dt_edges 造的 dt_edges[-1]*2,那个 x2 没有经验依据);"
              "桶 11 [60,90) 会解出 73.5 分而经验中位是 60(每小时查房),偏 22%%。"
              "(桶 0 已在 repr_dt 里特判成 0,不受影响。)" % os.path.basename(_rp))
    if args.dt_max_bucket >= 0:
        print("  ⚠️ dt 解码支撑集限制到桶 <= %d" % args.dt_max_bucket)
    DXP = None       # 诊断头的候选集下标表;单头 ckpt 没有 head 4 就保持 None
    DXI = []         # 反查:logit 下标 -> token_id
    n_dt = json.load(open(os.path.join(os.path.dirname(args.frame), "frame_meta.json")))["n_dt_buckets"]
    _dxp_mode = a.get("dx_pool") or "off"
    _dx_ids = None
    if _dxp_mode != "off":
        _dx_ids = [int(r["token_id"]) for r in vrows
                   if (r["event_name"].startswith("PHECODE:") and not r["event_name"].endswith("H"))
                   or r["event_name"].startswith("EXT:")]
        assert _dx_ids, "候选诊断集是空的"
        DXP = {int(t): i for i, t in enumerate(_dx_ids)}
        # ⚠️ 反查表必须建在 _dx_ids 上,不能拿 eval 自己的 CAND 去下标:
        #    dx_pool_logits 的输出顺序由【模型的 dx_ids】决定,和 eval 端候选集的顺序无关
        #    (何况 CAND 是 set,本来就没有顺序)。
        DXI = [int(t) for t in _dx_ids]
        print("  head 4:%s | 候选诊断 %d 个 -> 会在【生成前缀】上算 p(d*|Â)"
              % (_dxp_mode, len(_dx_ids)))
    # ---- 三态 gate:开关必须和 ckpt 一致,而且【不能靠调用方记得加 --gate】。
    # 忘了加的后果不是报错,是 **静默地量错**:gate 臂的事件空间里没有 EOS_STAY,
    # 走老的 generate(stop_tok=EOS) 它永远吐不出那个 token -> 100% 记成跑飞,
    # 报表照常出数。所以这里双向断言。
    _ck_gate = bool(a.get("gate", False))
    assert _ck_gate == bool(args.gate), (
        "ckpt 的 gate=%s,命令行 --gate=%s —— 两边必须一致。\n"
        "  ckpt 是 gate 臂而不加 --gate:它的事件空间里没有 EOS,会 100%% 记成跑飞;\n"
        "  ckpt 不是 gate 臂却加 --gate:时间头只有 %d 列,transition_probs 会当场断言。"
        % (_ck_gate, bool(args.gate), int(n_dt)))
    # 事件空间的禁用集。⚠️ 必须和 train.py 那段【逐条同构】,否则 train/inference 不一致:
    # 训练时压根没在这些 token 上算过 CE,生成时却让它们参与 softmax。
    _ban = None
    if _ck_gate or a.get("lm_no_dx", False):
        _ban = sorted(int(r["token_id"]) for r in vrows
                      if r["event_name"].startswith("PHECODE:")
                      or r["event_name"].startswith("EXT:"))
        if _ck_gate:
            _ban = sorted(set(_ban) | {int(EOS)})     # gate 臂:EOS 也退出事件空间
        print("  事件空间禁用 %d 个 token(%s)"
              % (len(_ban), "gate:诊断 + EOS_STAY" if _ck_gate else "--lm_no_dx:诊断"))
    m = EM.build_ehr_qwen(dev, N_VOCAB, int(n_dt), dt_form=a.get("dt_form", "native"),
                          gate=_ck_gate, ban_ids=_ban,
                          alog_init=a.get("alog_init", "none"),
                          random_init=a.get("random_init", False),
                          # The full checkpoint replaces embeddings, so the
                          # training-only semantic-init tensor is unnecessary.
                          semantic_emb=False,
                          rope_on_t=a.get("rope_on_t", True), rope_theta_t=a.get("rope_theta_t", 1e8),
                          dt_unit=a.get("dt_unit", 1.0), model_size=a.get("model_size", "4B"),
                          model_name_or_path=(a.get("model_name_or_path") or None),
                          semantic_embedding_path=(a.get("semantic_embedding_path") or None),
                          emb_tag="_stay",
                          # ⚠️ 不传这几个是【静默失效】:m.dx_pool 恒为 "off",生成前缀上的诊断
                          #    读出整段不会执行,而 ckpt 里的 dx_query/dx_alpha 会被 strict=False
                          #    悄悄丢掉。eval_stay_primary 踩过同一个坑,所以下面把 unexpected
                          #    也断言掉。
                          dx_pool=_dxp_mode, dx_ids=_dx_ids,
                          dx_residual=a.get("dx_residual", False),
                          dx_mask_hist=a.get("dx_mask_hist", False),
                          dx_pproj=a.get("dx_pproj", False),
                          dx_agg=a.get("dx_agg", "attn"),
                          dx_cand_query=a.get("dx_cand_query", "tied"),
                          dx_alpha_fix=a.get("dx_alpha_fix", -1.0))
    sd = {k.replace("_fsdp_wrapped_module.", "").replace("_checkpoint_wrapped_module.", "")
           .replace("module.", ""): v for k, v in ck["model"].items()}
    miss = m.load_state_dict(sd, strict=False)
    assert not miss.missing_keys, "有参数没载进去:%s" % miss.missing_keys[:5]
    assert not miss.unexpected_keys, \
        "ckpt 里有参数没被接住(建模型时漏传开关):%s" % miss.unexpected_keys[:8]
    m.eval()

    print("=" * 78)
    print("住院级 自由生成 | %d 条 | max_new=%d | Δt 解码 %s | temp %.1f | 人群 %s"
          % (len(sel), args.max_new, args.time_decode, args.temp,
             args.services or "全 test"))
    print("=" * 78)

    RP = READ_POINTS
    if args.read_frac > 0:
        assert 0 < args.read_frac < 1, "--read_frac 要在 (0,1) 之间"
        RP = [("FRAC", "前%d%% -> 生成剩下" % round(100 * args.read_frac))]

    out = {}
    for hours, hname in RP:
        rows, truth, pids, trunc = [], [], [], []
        for j, i in enumerate(sel):
            i = int(i)
            seg = np.asarray(d[int(S["row_start"][i]):int(S["row_end"][i])]).astype(np.int64)
            # ⚠️ 评测端的簇内顺序必须和【训练时】一致,否则 canonical 训的臂会被不公平惩罚。
            #    帧的自然顺序 = 建帧时 lexsort((ord, t)) 的结果,并列组内是源迭代顺序 ——
            #    它既不是训练时的随机排列、也不是 canonical 的 (t, ord, token_id)。
            #    对随机训练的臂无所谓(帧序是它见过的排列之一);
            #    对 --canonical_order 训的臂就是【train/eval 错配】。
            if args.canonical_order:
                seg = seg[np.lexsort((seg[:, C_TOK], seg[:, C_ORD], seg[:, C_T]))]
            te, ts = int(S["t_end"][i]), int(S["t_start"][i])
            if hours == "FRAC":
                cs = int(S["cur_start"][i])
                cut = frac_cut_row(seg[:, C_T], cs, args.read_frac)
                tok, tmin = build_prefix(seg, ts, te, None, n_header, args.max_ctx,
                                         frac=args.read_frac, cur_start=cs)
            else:
                cut = None
                tok, tmin = build_prefix(seg, ts, te, hours, n_header, args.max_ctx)
            if not len(tok):
                continue
            dt = np.zeros(len(tok), dtype=np.float32)
            dt[1:] = np.maximum(0, tmin[1:] - tmin[:-1])
            # ⚠️ 每个 stay 采 N 条。单次采样 + 单条参考算 BLEU 的方差很大 —— 报一个数
            #    等于报一次随机抽签的结果。标准做法是每个病人多采几条取平均,再按病人
            #    聚类做 bootstrap(同一病人的 N 条自然落进同一个簇,下游聚合不用改)。
            #    世界模型的口径尤其需要这个:忠实采样本来就是随机的,单点没有意义。
            for _si in range(args.n_samples):
              # 真值 Δt:从切点往后的真实间隔序列(本次住院段剩下的部分)
              _tdt = None
              if args.true_dt and cut is not None:
                  _rt = seg[cut:, C_T].astype(np.float64)
                  _prev = float(tmin[-1])
                  _tdt = np.maximum(0.0, np.concatenate([[_rt[0] - _prev], np.diff(_rt)])) if len(_rt) else None
              # 只给前 --trace 条留逐步轨迹(每条几百个 dict,全留会撑爆内存)
              _tr = [] if (args.trace and len(rows) < args.trace) else None
              _cs = {}
              _time_rng = torch.Generator(device="cpu")
              _time_rng.manual_seed(args.time_seed + j * 1000003 + _si)
              _gates = None
              if args.gate:
                  # ---- 三态 gate:先定 transition,再定事件/时间。停止【只】由 stop logit 决定。
                  #      END 哨兵传 EOS,好让下游 summarize_rollout / BLEU 那套按老口径
                  #      "找到 EOS 就算停住"原样复用 —— 它是记账符号,不是模型吐的事件。
                  g, _, gen_t, gen_bk, _gates, _stopped = m.generate_gate(
                      torch.tensor(tok, device=dev), torch.tensor(dt, device=dev),
                      edges, max_new=args.max_new, temp=args.temp,
                      gate_decode=args.gate_decode,
                      top_k=args.top_k, top_p=args.top_p,
                      dt_reprs=_REPRS,
                      dt_max_bucket=(args.dt_max_bucket if args.dt_max_bucket >= 0 else None),
                      trace=(_tr if _tr is not None else None),
                      generator=_time_rng, end_sentinel=EOS)
              else:
                  g, _, gen_t, gen_bk = m.generate(torch.tensor(tok, device=dev), torch.tensor(dt, device=dev),
                                       edges, max_new=args.max_new, temp=args.temp,
                                       top_k=args.top_k, top_p=args.top_p,
                                       time_decode=args.time_decode, stop_tok=EOS,
                                       return_times=True, true_dt=_tdt,
                                       dt_feedback=args.dt_feedback, dt_clamp=args.dt_clamp,
                                       trace=(_tr if _tr is not None else None),
                                       dt_max_bucket=(args.dt_max_bucket
                                                      if args.dt_max_bucket >= 0 else None),
                                       dt_audit_bucket=args.dt_audit_bucket,
                                       tail_from=args.trace_tail_from,
                                       stay_end_tok=EOS,
                                       dt_reprs=_REPRS, clip_stat=_cs,
                                       time_generator=_time_rng)
              gen = g[len(tok):]
              assert len(gen) == len(gen_t), "生成的 token 数和时刻数对不上:%d vs %d" % (len(gen), len(gen_t))
              assert len(gen_bk) == len(gen_t), "dt 桶数和时刻数对不上:%d vs %d" % (len(gen_bk), len(gen_t))
              # generate() 里的 t 从 seed_dt.sum() 起算(= 前缀的总跨度),不是绝对分钟。
              # 所以基准点也要用同一口径:前缀第一行到最后一行的跨度。
              t0_gen = float(tmin[-1] - tmin[0])
              r = summarize_rollout(gen, gen_t, t0_gen, VNS, EOS, DISP, CAND)
              # ---- 时间健康度。⚠️ 这几个数【必须】先于任何诊断指标看:
              #      时钟炸掉 -> 位置编码炸 -> 后续 token / 停止位置 / 诊断【全部】污染。
              #      尾桶(43)的代表值是 5,256,000 分钟 = 10 年,命中 3 次就够生成"28 年住院"。
              _dts = [gen_t[0] - float(tmin[-1] - tmin[0])] + \
                     [gen_t[q] - gen_t[q - 1] for q in range(1, len(gen_t))]
              _nb = int(getattr(m, "n_dt_buckets", 0) or 0)
              _lastb = (_nb - 1) if _nb else max(gen_bk) if gen_bk else -1
              _run, _best = 0, 0
              for _bk in gen_bk:
                  _run = _run + 1 if _bk == _lastb else 0
                  _best = max(_best, _run)
              r["t_span_gen"] = float(gen_t[-1] - (tmin[-1] - tmin[0])) if gen_t else 0.0
              # ⚠️⚠️ 跨度比的分母必须是【这个读点之后真实还剩多久】,不是整条住院的 LOS。
              #    读点在 30%,所以真实剩余只有整条的约 70% —— 拿生成的后 70% 去比整条,
              #    一个完全正确的模型也会得到 0.70,然后被我的 L2c 判成"系统性短 30%"。
              #    我先前就是这么误判的。
              r["t_span_ref"] = float(te - tmin[-1])       # 读点最后一行 -> 出院
              r["t_span_ref_disch"] = r["t_span_ref"]      # 原口径,gate 臂留作 secondary
              if args.gate:
                  # ⚠️⚠️ gate 臂【按设计】不建模"最后一次观测 -> 出院"那一段(它把 ord 15 从
                  #    流里删掉了)。实测那段中位 586 分、均值 1239、P90 3196,只有 7.8% 是 0。
                  #    继续拿真实出院时刻当分母的话,一个完全正确的 gate 模型也会得到
                  #    明显 < 1 的跨度比,然后被判成"系统性偏短" —— 我在 L2c 上已经犯过
                  #    一次同型的错(那次是拿整条 LOS 当分母)。
                  #    正确分母 = 读点 -> 【最后一个临床事件】。删掉的是本次段的 ord 14/15,
                  #    和 loader 的 gate 分支逐条对应。
                  _kp = ~((seg[:, C_ORD] == 14) | ((seg[:, C_ORD] == 15) & (seg[:, C_FG] == 1)))
                  _clin = seg[_kp]
                  if len(_clin):
                      r["t_span_ref"] = float(int(_clin[-1, C_T]) - tmin[-1])
                  r["gate_stopped"] = bool(_stopped)
                  # gate 自己的停止判据 和 "toks 里有没有哨兵" 必须一致 ——
                  # 不一致说明哨兵没写进去,下游 stopped/BLEU 全部是错的。
                  assert bool(_stopped) == bool(r["stopped"]), \
                      ("gate 说 stopped=%s,但 summarize_rollout 从 token 里读出 %s —— "
                       "END 哨兵没对上" % (_stopped, r["stopped"]))
                  if _gates is not None:
                      import collections as _cl
                      _gc = _cl.Counter(_gates)
                      r["n_same"] = int(_gc.get(0, 0))
                      r["n_advance"] = int(_gc.get(1, 0))
                      r["n_stop"] = int(_gc.get(2, 0))
              r["dt_max"] = float(max(_dts)) if _dts else 0.0
              r["dt_n_gt24h"] = int(sum(1 for x in _dts if x > 1440))
              # ⚠️ 按【桶号】数,不能按 dt == 0 数。桶 0 的代表值曾是 0.031623 分(几何中点
              #    对着 1e-3 兜底算出来的),于是这个量恒为 0,看着像模型从不生成簇内 token。
              r["dt_n_zero"] = int(sum(1 for x in gen_bk if x == 0))
              r["dt_n_lastbin"] = int(sum(1 for x in gen_bk if x == _lastb))
              r["dt_run_lastbin"] = int(_best)
              for _k in ("n", "sum_mass", "max_mass", "n_mass_gt_01",
                         "n_mass_gt_10", "n_argmax_gt", "n_median_gt"):
                  r["aud_" + _k] = _cs.get(_k, 0)
              r["_gen_bk"] = [int(x) for x in gen_bk]
              r["_gen_tok"] = [int(x) for x in gen]
              r["dt_lastbin_rate"] = (r["dt_n_lastbin"] / len(gen_bk)) if gen_bk else float("nan")
              # 真值:本次段里出院簇的诊断集合 + 本次段总长
              cur = seg[seg[:, C_FG] == 1]
              true_dx = sorted({int(k) for k in cur[cur[:, C_T] == te][:, C_TOK] if int(k) in CAND})
              # BLEU / ROUGE 的参考 = 前缀截断点【之后】的真实 token,也就是这个读点上
              # 模型本该生成的那一段(含出院簇和 EOS)。
              # ⚠️ 口径随读点变,报告里必须写清楚(1000 条 test 实测):
              #      入院时刻 中位 76 token,CHART 47.3% + LAB 37.4%,诊断类只有 4.1%
              #      +24h     中位 32 token,CHART 51.9% + LAB 35.6%,诊断类 5.1%
              #      出院前   中位 11 token,CHART 0% + LAB 0%,  诊断类 78.4%
              #    也就是说【只有出院前那个读点】的 BLEU/ROUGE 量的是"猜没猜中病",
              #    前两个读点量的是"监护化验这条流对不对"。
              if cut is not None:
                  ref = seg[cut:, C_TOK]
                  # 地板:把【本次段已给的那部分】循环重放到参考长度。零预测能力。
                  # ⚠️ 这条线必须跟模型数一起报 —— 实测它就有 BLEU-1 0.36 / BLEU-2 0.30,
                  #    因为一次住院里同一批化验反复抽。不带它,0.45 会被读成"模型很强"。
                  cf = copy_floor(seg[cs:cut, C_TOK], len(ref))
                  m0 = text_metrics(cf, ref)
                  r["bleu_copy"] = m0["bleu"]
                  r["rouge1_copy"], r["rougeL_copy"] = m0["rouge1"], m0["rougeL"]
              else:
                  ref = seg[seg[:, C_T] > ref_cut(ts, te, hours)][:, C_TOK]
              r.update(text_metrics(gen, ref))
              # ---- 生成前缀上的诊断读出 p(d*|Â)。⚠️ 这和 TF 下的 p(d*|A*) 是【不同的条件】:
              #      前者喂模型自己生成的住院过程,后者喂真实的。两者不能互相换算,必须各报各的。
              #      有了这一对,"TF 提升能不能兑现到自回归"才是同人群同分层的比较。
              if True:      # ⚠️ endpoint 读出对【所有臂】都做:单头只有 gen_rank,双头两个都有
                  # ⚠️⚠️ 生成序列必须【切在第一个诊断/EOS 之前】再拼回去。
                  #   直接拼整段是标签泄漏:池化范围 [0, dx_pos) 会包含模型自己生成的
                  #   主诊断和 EOS,head4 于是看见了它要预测的答案,ar_p_true 近乎自证,
                  #   和 teacher-forcing 的 p(d*|A*) 完全不可比。
                  #   正确语义:p(d*|Â) 里的 Â 是模型生成的【住院过程】,不含它生成的诊断。
                  # ---- 生成到【END】为止,再诊断。停点由 generation head 决定:
                  #        T̂ = min{t : x̂_t = END_ADM}
                  #      而不是"碰到第一个诊断就停" —— 后者等于我们替模型决定了何时该诊断,
                  #      而"何时停"本来就是 generation head 通过 END_ADM 学的东西。
                  #
                  #      ⚠️ 但我们帧里【诊断在 END 前一格】(实测 400/400 条,间隔恒为 1),
                  #         所以池化 [0,T̂) 会把模型自己生成的诊断吃进去 -> 自证泄漏。
                  #         解法:池化范围取到 T̂,但把范围内【所有诊断 token 屏蔽掉】。
                  #         这样停点归 generation head,证据归 diagnosis head,
                  #         而模型自己的诊断猜测不参与 —— 三件事各归各位。
                  _cut = len(gen)
                  for _q, _tk in enumerate(gen):
                      if int(_tk) == EOS:
                          _cut = _q            # T̂:END 之前
                          break
                  _keepm = np.array([int(t) not in CAND for t in gen[:_cut]], dtype=bool)
                  # ⚠️ 必须显式给 dtype。gen_body 为空(模型第一个 token 就吐诊断/EOS)时,
                  #    np.concatenate([int64数组, []]) 会把空列表当 float64,整个结果被提升成
                  #    double,传给 embedding 直接 RuntimeError。实测 13 个生成作业全挂在这。
                  _gb = np.asarray(gen[:_cut], dtype=np.int64).reshape(-1)
                  _gt = np.asarray(gen_t[:_cut], dtype=np.float64).reshape(-1)
                  gen_body = _gb[_keepm] if len(_gb) else _gb        # 屏蔽掉自己生成的诊断
                  gen_tb = _gt[_keepm] if len(_gt) else _gt
                  r["ar_n_dx_dropped"] = int((~_keepm).sum()) if len(_keepm) else 0
                  # ---- gold 续写对照(上界)。池化【30% 真实 + 70% 真实】而不是生成的。
                  #      为什么必须有它:自由生成的读出点证据比 TF 探针多得多(30% 真实 +
                  #      模型生成的续写,而且模型多生成 60% 的 token)。就算它赢了探针,
                  #      也【不能】说"生成的事件是对的" —— 模型生成的续写是从它自己的信念里
                  #      采的,池化它可能只是把自己的先验再读一遍(自我一致性的锐化效应),
                  #      不是新增了真实信息。
                  #      三路才分得开:
                  #        ① TF 探针     池化 30% 真实                  证据最少
                  #        ② gold 续写   池化 30% 真实 + 70% 【真实】    上界(本条)
                  #        ③ 自由生成    池化 30% 真实 + 70% 【生成】    交付物
                  #      ③>① = 生成加了东西;③≈② = 生成忠实;③<<② = 生成在稀释信号。
                  #      ⚠️ ② 里也要屏蔽诊断 —— 真实续写里含真实主诊断,不屏蔽就是直接看答案。
                  _gold_pack = None
                  if args.gold_cont and cut is not None:
                      _gt_tok = seg[cut:, C_TOK].astype(np.int64)
                      _gt_tm = seg[cut:, C_T].astype(np.float64)
                      _gk = np.array([int(t) not in CAND and int(t) != EOS for t in _gt_tok],
                                     dtype=bool)
                      _gold_pack = (np.concatenate([np.asarray(tok, dtype=np.int64), _gt_tok[_gk]]),
                                    np.concatenate([np.asarray(tmin, dtype=np.float64), _gt_tm[_gk]]))
                  full = np.concatenate([np.asarray(tok, dtype=np.int64), gen_body])
                  _tm = np.concatenate([np.asarray(tmin, dtype=np.float64), gen_tb + float(tmin[0])])
                  # ⚠️ 上下文截断。长前缀 + 生成段可以超过模型上下文(4096),
                  #    不截的话最后这一趟前向和训练分布不一致,甚至直接爆。
                  #    截【尾部】—— 读出点在最后一格,前面截掉的是最老的既往史。
                  if len(full) > args.max_ctx:
                      r["ar_ctx_cut"] = int(len(full) - args.max_ctx)
                      full = full[-args.max_ctx:]
                      _tm = _tm[-args.max_ctx:]
                  _dt = np.zeros(len(full), dtype=np.float32)
                  _dt[1:] = np.maximum(0, _tm[1:] - _tm[:-1])
                  _ids = torch.tensor(full, device=dev).unsqueeze(0)
                  _dtt = torch.tensor(_dt, device=dev).unsqueeze(0)
                  EM.set_dt(m, _dtt)
                  _pos = EM.rope_positions(_dtt) if getattr(m, "rope_on_t", False) else None
                  # no_grad:这是额外的一趟 4B 前向,不包起来会保留完整计算图,长序列直接 OOM
                  with torch.no_grad():
                      _h = m.backbone(input_ids=_ids, position_ids=_pos).last_hidden_state
                      if DXP is not None:
                          _lg, _ = m.dx_pool_logits(_h, torch.tensor([len(full)], device=dev), _ids)
                          _lg = _lg.float()[0]
                          _tp = DXP.get(int(S["primary_token"][i]))
                          if _tp is not None:
                              r["ar_rank"] = int((_lg > _lg[_tp]).sum())
                              r["ar_p_true"] = float(torch.softmax(_lg, -1)[_tp])
                          r["ar_top1_tok"] = DXI[int(_lg.argmax())]
                      # ---- 生成头的 endpoint 读出:同一趟前向、同一格,lm_head 限制到候选集。
                      #      ⚠️ 这一项【单头臂也有】,所以主表能把单头和双头放在一起比。
                      #         head4 的 top-K 只有双头有,拿它当唯一主指标的话单头没有对应口径。
                      _lm = m.lm_head(_h[0, -1]).float()[_CT]
                      _ti = CIX.get(int(S["primary_token"][i]))
                      if _ti is not None:
                          r["gen_rank"] = int((_lm > _lm[_ti]).sum())
                          r["gen_p_true"] = float(torch.softmax(_lm, -1)[_ti])
                      r["ar_cut"] = int(_cut)
                      r["ar_n_kept"] = int(len(gen_body))
                      # ---- gold 续写那一路。同一个读出、同一格,只换池化的内容。
                      if _gold_pack is not None:
                          _gf, _gm = _gold_pack
                          if len(_gf) > args.max_ctx:
                              _gf, _gm = _gf[-args.max_ctx:], _gm[-args.max_ctx:]
                          _gd = np.zeros(len(_gf), dtype=np.float32)
                          _gd[1:] = np.maximum(0, _gm[1:] - _gm[:-1])
                          _gi = torch.tensor(_gf, device=dev).unsqueeze(0)
                          _gdt = torch.tensor(_gd, device=dev).unsqueeze(0)
                          EM.set_dt(m, _gdt)
                          _gp = EM.rope_positions(_gdt) if getattr(m, "rope_on_t", False) else None
                          _gh = m.backbone(input_ids=_gi, position_ids=_gp).last_hidden_state
                          _glm = m.lm_head(_gh[0, -1]).float()[_CT]
                          if _ti is not None:
                              r["gold_gen_rank"] = int((_glm > _glm[_ti]).sum())
                          if DXP is not None:
                              _glg, _ = m.dx_pool_logits(_gh, torch.tensor([len(_gf)], device=dev), _gi)
                              _glg = _glg.float()[0]
                              if _tp is not None:
                                  r["gold_ar_rank"] = int((_glg > _glg[_tp]).sum())
                          r["gold_n_kept"] = int(len(_gf))
              # 事件类型分布的匹配度。BLEU 高低和这个是两回事 —— 见 modality_mix 的注释。
              _mg, _mr = modality_mix(gen, VNS), modality_mix(ref, VNS)
              r["mix_tvd"] = mix_distance(_mg, _mr)
              r["mix_gen"], r["mix_ref"] = _mg, _mr
              # true_body = 整个本次住院段有多长(和读点无关,报告里当背景信息)
              if args.dump_tok:
                  # 诊断用:把生成的 token 序列、以及本次段【已给的】和【该生成的】都存下来。
                  # 只有拿到这三样才能回答"模型生成的词袋像不像这个病人" —— 词袋重合度
                  # 正是 BLEU-1 在量的东西,而照抄基线赢就赢在这里。
                  r["gen_tok"] = [int(x) for x in gen]
                  # decoder 对照还需要实际解出的桶；没有它只能比较累计 span，无法按 stay
                  # bootstrap 时间分布 TVD。expected 没有唯一桶时这里会保留 -1。
                  r["gen_bk"] = [int(x) for x in gen_bk]
                  if cut is not None:
                      r["given_tok"] = [int(x) for x in seg[cs:cut, C_TOK]]
                      r["ref_tok"] = [int(x) for x in seg[cut:, C_TOK]]
              r["true_body"] = int(len(cur))
              r["true_n_dx"] = len(true_dx)
              r["true_dx_set"] = true_dx
              r["true_primary"] = int(S["primary_token"][i])
              r["true_los_min"] = te - ts
              if _tr is not None:
                  r["_trace"] = _tr
              r["subject_id"] = int(S["subject_id"][i])
              # ⚠️ 稳定 uid:跨臂配对比较必须能把同一条住院对上。
              #    不能用列表下标 —— 分片、抽样种子、services 过滤任一变化下标就错位。
              #    row_start 是这条住院在帧里的物理起点,唯一且不随任何评测参数变。
              r["stay_uid"] = "%d:%d" % (int(S["subject_id"][i]), int(S["row_start"][i]))
              if args.show:
                  # sanity 打印用的原始素材。只在 --show 打开时留,免得 dump 变大。
                  r["_sn"] = {"gen": [int(x) for x in gen[:400]],
                              "gen_t": [float(x) for x in gen_t[:400]],
                              "n_ref": int(len(ref)) if ref is not None else -1,
                              "given": [int(x) for x in tok[-8:]],
                              "t_span_given": float(tmin[-1] - tmin[0])}
              r["sample_idx"] = _si
              rows.append(r)
              pids.append(int(S["subject_id"][i]))
              # ⚠️ 截断判据用 n_ref(这个读点上【本该生成】多少),不是 len(cur)(整段多长)。
              #    两者只在"入院时刻"读点上近似相等。出院前读点只要吐 ~11 个 token,拿整段
              #    长度去比会把长住院全判成"装不下预算",然后从"会不会停"里踢掉 —— 那正是
              #    最该考它会不会停的样本。
              trunc.append(r["n_ref"] > args.max_new)
            if (j + 1) % 200 == 0:
                print("   … %d / %d" % (j + 1, len(sel)), flush=True)
        out[hname] = rows
        _ok_time = _time_health(rows, NAME)          # ⚠️ 先于诊断指标
        if _REFC is not None:
            _dt_dist_tvd(rows, _REFC)
        _dup_audit(rows, NAME)
        if args.trace:
            if args.gate:
                _gate_drift(rows)                    # 判据⑤:病灶就在这条曲线上
            else:
                _trace_drift(rows)                   # 误差随深度怎么变(正题)
                _trace_align(rows, NAME, args.trace_tail_from)
        _endpoint_table(rows, np.array(pids), NAME)  # 主指标
        _report(hname, rows, np.array(pids), np.array(trunc), args.max_new, NAME)
        if not _ok_time:
            print("\n⚠️⚠️ 上面的时间闭环没过硬线 —— 下面所有诊断/文本指标都在被污染的 rollout 上算的。")
        if args.show:
            _show_examples(rows, NAME, CAND, EOS, args.show)
            for _r in rows:
                _r.pop("_sn", None)          # 别把原始素材写进 dump

    for _hn in out:
        for _r in out[_hn]:
            _r.pop("_trace", None)           # 逐步轨迹只用于打印,别写进 dump(每条几百个 dict)
            _r.pop("_gen_bk", None)
            _r.pop("_gen_tok", None)
    if args.dump:
        # ⚠️ 把 max_new 一起写出去。合并端拿不到它就只能用 max(生成长度) 去猜,
        #    而 rollout 全都早停时那个值很小,于是每条都被误判成"被截断"。
        json.dump({"_meta": {"max_new": args.max_new, "temp": args.temp,
                             "n_samples": args.n_samples, "true_dt": args.true_dt,
                             "top_k": args.top_k, "top_p": args.top_p,
                             "time_decode": args.time_decode, "ckpt": args.ckpt,
                             # ⚠️ 这三个【改变解码结果】,必须记进产出。
                             #    不记的话,一个分片用 --dt_max_bucket 25 另一个不用,
                             #    合并出来是一张表,而 merge 的一致性断言看不见它们。
                             "dt_max_bucket": args.dt_max_bucket,
                             "dt_audit_bucket": args.dt_audit_bucket,
                             "dt_reprs": _RSRC,
                             "dt_feedback": args.dt_feedback, "dt_clamp": args.dt_clamp,
                             "canonical_order": args.canonical_order,
                             "sampling_seed": args.sampling_seed, "time_seed": args.time_seed},
                   "rows": out}, open(args.dump, "w"))
        print("\n写出 %s" % args.dump)


def _endpoint_table(rows, pids, NAME):
    """**主指标**:自由生成到 END 之后,在同一格上读出的主诊断排名。

    两个读出都报,因为它们回答不同问题、而且【单头臂只有前者】:
      gen_*   lm_head 限制到 1660 个候选 —— 生成头自己的排序。所有臂都有。
      ar_*    head 4 池化读出 —— 只有双头有。
    拿 head4 当唯一主指标的话,单头就没有对应口径,整张表不可比。

    ⚠️ 未停止的 rollout 必须单独处理。在 max_new 截断点上读诊断,读到的是
       "模型还没打算结束住院"时的分布,和"模型自己决定结束"是两回事。
       所以三行都报:
         P(成功停止)        生成头会不会结束住院
         topK | 已停止      在它自己认为该结束的地方,诊断读得准不准
         joint              未停止一律算失败(这才是端到端的交付口径)
    """
    import numpy as _np
    Ks = (1, 5, 10, 20)
    stp = _np.array([bool(r.get("stopped")) for r in rows])
    print("\n" + "=" * 78)
    print("主指标:自由生成到 END 之后的主诊断排名(n=%d,其中成功停止 %d)"
          % (len(rows), int(stp.sum())))
    print("=" * 78)
    lo, hi = cluster_bootstrap(stp.astype(float), pids)
    print("  P(成功停止) %.2f%%  95%%CI[%.2f%%, %.2f%%]" % (100 * stp.mean(), 100 * lo, 100 * hi))
    for key, lbl in (("gen_rank", "生成头 lm_head[候选] | 池化 30%真实+70%生成"),
                     ("ar_rank", "诊断头 head4 池化   | 池化 30%真实+70%生成"),
                     ("gold_gen_rank", "生成头 lm_head[候选] | 池化 30%真实+70%【真实】(上界)"),
                     ("gold_ar_rank", "诊断头 head4 池化   | 池化 30%真实+70%【真实】(上界)")):
        has = _np.array([key in r for r in rows])
        if not has.any():
            print("\n  %s:本臂没有(单头 ckpt 没有 head4)" % lbl)
            continue
        rk = _np.array([r.get(key, 10 ** 9) for r in rows], dtype=float)
        print("\n  %s" % lbl)
        # ⚠️ 三列的含义【不同】,判断诊断能力只能看中间那列:
        #   无条件      在【实际生成终点】强制读出(吐了 EOS 就在 EOS,没吐就在 max_new)。
        #               这是【诊断头的能力】,不掺停止行为。
        #   topK|已停止  条件在"停住了"这个事件上 —— 而它和病人难度相关(实测跑飞组的病人
        #               本身更好诊断:同样喂真实续写 gold_ar_rank 31.11% vs 24.76%),
        #               所以在停止率不同的臂之间【不可比】。只当描述,不当判据。
        #   joint       未停止一律算失败 = 端到端交付口径。它把"不会结束住院"和"诊断不准"
        #               压成一个数 —— 实测 pred vs gold 时钟的 −11pp 里,主导项是口径本身
        #               (无条件读出全部 ns),不是诊断质量。
        print("     %-8s %-28s %-26s %-26s"
              % ("K", "无条件(实际终点)← 判诊断用这个", "topK | 已停止(有偏)", "joint(未停止算失败)"))
        for K in Ks:
            u = ((rk < K) & has).astype(float)
            l0, h0 = cluster_bootstrap(u, pids)
            m_c = has & stp
            hit_c = (rk < K) & m_c
            a = hit_c[m_c].astype(float)
            l1, h1 = cluster_bootstrap(a, pids[m_c]) if m_c.sum() > 1 else (float("nan"),) * 2
            j = ((rk < K) & stp & has).astype(float)
            l2, h2 = cluster_bootstrap(j, pids)
            print("     top-%-4d %6.2f%% [%5.2f%%,%5.2f%%]      %6.2f%% [%5.2f%%,%5.2f%%]      "
                  "%6.2f%% [%5.2f%%,%5.2f%%]"
                  % (K, 100 * u.mean(), 100 * l0, 100 * h0,
                     100 * a.mean() if m_c.sum() else float("nan"), 100 * l1, 100 * h1,
                     100 * j.mean(), 100 * l2, 100 * h2))
        _fin = rk[has & _np.isfinite(rk) & (rk < 10 ** 8)]
        print("     真值排名 中位 %.0f | p90 %.0f  (候选集 1660)"
              % (_np.median(_fin), _np.percentile(_fin, 90)) if len(_fin) else "     (无)")
    _cc = sum(1 for r in rows if r.get("ar_ctx_cut", 0) > 0)
    if _cc:
        print("\n  ⚠️ %d 条(%.1f%%)的前缀+生成段超过 max_ctx,读出前截掉了最老的一段"
              % (_cc, 100.0 * _cc / max(len(rows), 1)))


def _dup_audit(rows, NAME):
    """R_dup:生成的【时间簇】里有多少是重复 token。

    动机:训练时模型学的是"给定集合的一个随机排列,下一个是谁" —— 它没有任何机制知道
    "这个簇的集合已经吐完了,该走了"。而簇内 Δt=0 让"继续留在同一时刻"完全合法。
    所以自由生成可能在同一个簇里打转。这直接关系到实测的【长度比 1.609】。

        R_dup = Σ_g (|g| − |unique(g)|) / Σ_g |g|
    """
    import numpy as _np
    got = [r for r in rows if r.get("_gen_bk") and r.get("_gen_tok")]
    if not got:
        return
    tot = dup = 0
    csz_g, csz_r = [], []
    per = []
    for r in got:
        bk, tk = r["_gen_bk"], r["_gen_tok"]
        n = min(len(bk), len(tk))
        # 桶 0 = Δt 到下一个 token 为 0 -> 下一个 token 和当前同簇
        cur = [tk[0]] if n else []
        pd = pt = 0
        for q in range(1, n):
            if bk[q - 1] == 0:
                cur.append(tk[q])
            else:
                pt += len(cur); pd += len(cur) - len(set(cur)); csz_g.append(len(cur))
                cur = [tk[q]]
        if cur:
            pt += len(cur); pd += len(cur) - len(set(cur)); csz_g.append(len(cur))
        tot += pt; dup += pd
        if pt:
            per.append(pd / pt)
        if r.get("true_cluster_sizes"):
            csz_r.extend(r["true_cluster_sizes"])
    if not tot:
        return
    print("\n  簇内重复审计(R_dup)")
    print("     R_dup = %.4f%%  (%d / %d 个生成 token 是同簇内的重复)"
          % (100.0 * dup / tot, dup, tot))
    if per:
        print("     每条 rollout 的 R_dup:中位 %.4f%% | p90 %.4f%% | >0 的占 %.1f%%"
              % (100 * _np.median(per), 100 * _np.percentile(per, 90),
                 100 * float((_np.array(per) > 0).mean())))
    if csz_g:
        print("     生成的簇大小:中位 %.0f | 均值 %.2f | p90 %.0f | max %d   (训练集段内均值 6.38)"
              % (_np.median(csz_g), _np.mean(csz_g), _np.percentile(csz_g, 90), max(csz_g)))
    print("     ⚠️ R_dup 高 = 模型在同一时刻里打转 —— 它没有'这个簇吐完了'的机制。")


def _dt_dist_tvd(rows, ref_counts, seed=0):
    """生成的 Δt 桶分布 vs 训练集【段内】桶分布的 TVD。

    ⚠️ 这是"时间对不对"的正面指标。之前那三条硬线全是"没炸"的检查:
       一个每步都吐 Δt=0 的模型全部通过,而它的分布距离会是 0.15(零占比 100% vs 84.65%)。

    同时报【抽样噪声地板】:从训练分布里抽同样多的样本,TVD 会是多少。
    模型的 TVD 接近地板 = 分布对上了;远高于地板 = 没对上,而地板告诉你差多少才算显著。
    """
    import numpy as _np
    ref = _np.asarray(ref_counts, dtype=_np.float64)
    if ref.sum() <= 0:
        return None
    P = ref / ref.sum()
    obs = _np.zeros(len(P))
    n = 0
    for r in rows:
        for b in r.get("_gen_bk", []):
            if 0 <= b < len(P):
                obs[b] += 1; n += 1
    if n < 100:
        return None
    Q = obs / n
    tvd = 0.5 * float(_np.abs(Q - P).sum())
    rng = _np.random.default_rng(seed)
    floor = []
    for _ in range(200):
        d = rng.multinomial(n, P) / n
        floor.append(0.5 * float(_np.abs(d - P).sum()))
    fl = float(_np.mean(floor)); fhi = float(_np.percentile(floor, 95))
    print("\n  Δt 桶分布 vs 训练集段内分布")
    print("     TVD %.4f   |   抽样噪声地板 %.4f (95%% 分位 %.4f)   |   n=%d"
          % (tvd, fl, fhi, n))
    print("     零间隔占比  生成 %.2f%%  vs  训练 %.2f%%" % (100 * Q[0], 100 * P[0]))
    if tvd <= fhi:
        print("     ✅ 落在抽样噪声之内 —— 时间分布对上了")
    else:
        print("     ❌ 超出噪声地板 %.1f 倍 —— 分布没对上,不能说'时间修好了'" % (tvd / max(fl, 1e-9)))
    return tvd, fl, fhi


def _within_depth(got, key, bins, ref=(0, 32), label="", fmt="%13.6f"):
    """**同一条住院内配对**地看某个逐步量随 rollout 深度怎么变。

    ⚠️⚠️ 这个函数存在的唯一理由:【按深度区间取均值会被幸存者选择彻底带偏】。
       深区间里只剩"还没停下来"的住院,而"没停"按定义就是 hazard 低的那些。
       区间均值同时混着
         (a) 这个量真的随深度漂移   <- 要测的
         (b) 幸存者选择             <- 纯构造性偏倚
       两者在区间均值上无法分离。

    实测教训(2026-08-09):三态 gate 的 mean P(stop) 按区间是 0.0092 -> 0.00035
    (26×,看着就是"塌了"),而**同一条住院内配对**之后是 1.3~2.3 倍的【上升】——
    整个塌陷都是幸存者选择。旧结构的 mean P(EOS) 0.0082 -> 0.00036 形状一模一样,
    所以"P(EOS) 在深 rollout 里塌掉"这个说法必须用配对口径重新检验,不能沿用区间均值。

    做法:只取【同时有浅段和深段】的住院,比它自己两段的中位数。住院间的选择被配对消掉。
    返回 [(lo, hi, n, 浅段中位, 深段中位, 比值中位, 深>浅的条数)]。
    """
    # ⚠️ 本文件里 numpy 在【函数作用域】里以 _np 之名导入(_trace_drift / _gate_drift 各一份)。
    #    这个函数是模块级的,不在那些作用域里 —— 漏了这一行就是 NameError,
    #    而且它在【打完表头之后】才炸,日志里看着像"表格空了",实际是崩溃。已踩。
    import numpy as _np
    out = []
    print("\n  同一条住院内配对(消掉幸存者选择):%s 深段 vs 该住院自己的 [%d,%d)"
          % (label or key, ref[0], ref[1]))
    print("  %-13s %5s %13s %13s %11s %s" % ("深区间", "n条", "浅段中位", "深段中位", "比值中位", "深>浅"))
    for lo, hi in bins[1:]:
        pr = []
        for r in got:
            t = r["_trace"]
            a = [x.get(key) for i, x in enumerate(t)
                 if ref[0] <= i < ref[1] and x.get(key) is not None and x.get(key) == x.get(key)]
            b = [x.get(key) for i, x in enumerate(t)
                 if lo <= i < hi and x.get(key) is not None and x.get(key) == x.get(key)]
            if len(a) >= 5 and len(b) >= 5:
                pr.append((float(_np.median(a)), float(_np.median(b))))
        if len(pr) < 5:
            continue
        a = _np.array([p[0] for p in pr]); b = _np.array([p[1] for p in pr])
        rat = float(_np.median(b / _np.maximum(_np.abs(a), 1e-12)))
        up = int((b > a).sum())
        print(("  [%4d,%5s) %5d " + fmt + " " + fmt + " %11.3f %d/%d")
              % (lo, ("inf" if hi > 10 ** 8 else str(hi)), len(pr),
                 float(_np.median(a)), float(_np.median(b)), rat, up, len(pr)))
        out.append((lo, hi, len(pr), float(_np.median(a)), float(_np.median(b)), rat, up))
    if not out:
        print("  (撑到深处的住院太少,配对样本不足 —— 这本身就说明模型停得早)")
    return out


def _verdict(out, what):
    if not out:
        return
    r = out[-1][5]
    if r < 0.1:
        print("  ⚠️ 【配对后】最深段的 %s 仍塌了一个数量级 —— 这才是真的随深度失效。" % what)
    elif r > 3.0:
        print("  ⚠️ 【配对后】深处 %s 显著上升 —— 查生成内容是不是已经退化。" % what)
    else:
        print("  ✅ 【配对后】%s 在深度上没有数量级漂移。"
              "上面区间均值若在跌,那是幸存者选择,不是真的衰减。" % what)


def _gate_drift(rows, ref_same=0.8383, ref_adv=0.1571, ref_stop=0.0046):
    """判据⑤:三态概率随 rollout 深度怎么走。**这是最直接对准病灶的一条。**

    要验的【不是】"新头 TF 准不准" —— 那个大概率又会很准(旧参数化的边界 AUPRC 就有
    0.970,而自由生成照样 28% 停不下来)。要验的是:rollout 深到 128/256/512 之后,
    P(stop) 会不会像旧结构的 P(EOS) 那样塌掉(实测塌到 2e-6)。

    健康的签名是【平稳】:三个概率不随步数系统漂移,而且 P(stop) 在深处不该单调趋零。
    参照是训练集的标签比例 same 83.83% / advance 15.71% / stop 0.46%。

    ⚠️ 只看均值会被"少数长 rollout"主导 —— 深区间里剩下的恰恰是【还没停下来的那些】,
       本身就是有偏子集(会停的早停了)。所以同时报 stay 数:深区间的 n_stays 掉得越快,
       那一行越是"幸存者"的性质,不能直接和浅区间比绝对值。
    """
    import numpy as _np
    got = [r for r in rows if r.get("_trace")]
    if not got:
        return
    BINS = [(0, 32), (32, 64), (64, 128), (128, 256), (256, 512), (512, 10 ** 9)]
    print("\n" + "=" * 84)
    print("判据⑤ 三态概率 × rollout 深度 | %d 条 | 训练集标签比例 "
          "same %.2f%% / adv %.2f%% / stop %.2f%%"
          % (len(got), 100 * ref_same, 100 * ref_adv, 100 * ref_stop))
    print("=" * 84)
    print("  %-11s %7s %7s %11s %11s %11s %11s %9s"
          % ("步区间", "stay", "步数", "P(same)", "P(adv)", "P(stop)",
             "P(stop)中位", "选STOP%"))
    out = []
    for lo, hi in BINS:
        pairs = [(r, x) for r in got for q, x in enumerate(r["_trace"]) if lo <= q < hi]
        e = [x for _, x in pairs]
        if len(e) < 30:
            continue
        ps = _np.array([x.get("p_same", _np.nan) for x in e], dtype=float)
        pa = _np.array([x.get("p_advance", _np.nan) for x in e], dtype=float)
        pt = _np.array([x.get("p_stop", _np.nan) for x in e], dtype=float)
        chose = _np.array([x.get("gate") == "STOP" for x in e])
        nstay = len({r["stay_uid"] for r, _ in pairs})
        out.append({"lo": lo, "hi": hi, "n": len(e), "n_stays": nstay,
                    "p_same": float(_np.nanmean(ps)), "p_advance": float(_np.nanmean(pa)),
                    "p_stop_mean": float(_np.nanmean(pt)),
                    "p_stop_median": float(_np.nanmedian(pt)),
                    "chose_stop_frac": float(chose.mean())})
        print("  [%4d,%5s) %7d %7d %11.4f %11.4f %11.6f %11.6f %8.3f%%"
              % (lo, ("inf" if hi > 10 ** 8 else str(hi)), nstay, len(e),
                 out[-1]["p_same"], out[-1]["p_advance"], out[-1]["p_stop_mean"],
                 out[-1]["p_stop_median"], 100 * out[-1]["chose_stop_frac"]))
    # ------------------------------------------------------------------ 判读
    # ⚠️⚠️ 【不能拿上面按区间汇总的均值下结论】—— 深区间只剩"还没停下来"的住院。
    #    判读一律走 _within_depth 的配对口径,理由和实测教训见那个函数的 docstring。
    _pw = _within_depth(got, "p_stop", BINS, label="P(stop)")
    _verdict(_pw, "stop hazard")
    for r in rows:
        r.setdefault("_gate_drift", None)
    if rows:
        rows[0]["_gate_drift"] = out
    return out


def _trace_drift(rows, ref_zero_frac=0.8469, ref_pos_median=40.0):
    """按 rollout 深度拆 boundary、positive magnitude 和 EOS hazard。

    ⚠️ 三条"没炸"的硬线(尾桶命中率/跨度比/连续尾桶)【判不了这个】:
       一个每步都吐 Δt=0 的模型会全部通过。误差累积也不需要炸 —— 每步偏一点,
       200 步之后就跑偏了,三条线一条都不响。

    时钟健康的签名是【平稳】:boundary probability、条件正间隔分布及其熵都不该随
    步数系统漂移；P(EOS) 则告诉我们生成状态有没有靠近 TF 中的终末锚。
    对照的是训练集的段内统计(30,000 条实测):
       零间隔占比 84.69%   非零间隔中位 40 分
    """
    import numpy as _np
    got = [r for r in rows if r.get("_trace")]
    if not got:
        return
    BINS = [(0, 32), (32, 64), (64, 128), (128, 256), (256, 10 ** 9)]
    print("\n" + "=" * 78)
    print("按 rollout 深度看漂移 | %d 条 | 训练集参照:零间隔 %.2f%% / 非零中位 %.0f 分"
          % (len(got), 100 * ref_zero_frac, ref_pos_median))
    print("=" * 78)
    print("  %-11s %7s %7s %10s %10s %11s %11s %11s"
          % ("步区间", "stay", "步数", "mean P+", "median P+", "H(q)中位",
             "q中位(分钟)", "mean P(EOS)"))
    rowsout = []
    for lo, hi in BINS:
        pairs = [(r, x) for r in got for q, x in enumerate(r["_trace"]) if lo <= q < hi]
        e = [x for _, x in pairs]
        if len(e) < 30:
            continue
        b = _np.array([x["b"] for x in e])
        dt = _np.array([x["dt"] for x in e])
        pplus = _np.array([x.get("p_boundary", _np.nan) for x in e])
        qent = _np.array([x.get("q_ent", _np.nan) for x in e])
        qmed = _np.array([x.get("q_median_min", _np.nan) for x in e])
        peos = _np.array([x.get("p_eos", _np.nan) for x in e])
        zf = float((b == 0).mean())
        pos = dt[b > 0]
        nstay = len({r["stay_uid"] for r, _ in pairs})
        rowsout.append({"lo": lo, "hi": hi, "n": len(e), "n_stays": nstay,
                        "zero_frac": zf,
                        "decoded_positive_median": float(_np.median(pos)) if len(pos) else float("nan"),
                        "p_boundary_mean": float(_np.nanmean(pplus)),
                        "p_boundary_median": float(_np.nanmedian(pplus)),
                        "q_entropy_median": float(_np.nanmedian(qent)),
                        "q_median_min": float(_np.nanmedian(qmed)),
                        "p_eos_mean": float(_np.nanmean(peos)),
                        "p_eos_p95": float(_np.nanquantile(peos, .95))})
        z = rowsout[-1]
        print("  %-11s %7d %7d %10.4f %10.4f %11.4f %11.1f %11.6f"
              % ("%d-%d" % (lo, min(hi, 99999)), nstay, len(e), z["p_boundary_mean"],
                 z["p_boundary_median"], z["q_entropy_median"], z["q_median_min"],
                 z["p_eos_mean"]))
    if len(rowsout) < 2:
        return
    f0, fL = rowsout[0], rowsout[-1]
    print()
    print("  首尾对比(%d-%d 步 vs %d-%d 步):" %
          (f0["lo"], f0["hi"], fL["lo"], min(fL["hi"], 99999)))
    print("     mean P(boundary) %.4f -> %.4f   (训练 prevalence %.4f)"
          % (f0["p_boundary_mean"], fL["p_boundary_mean"], 1.0 - ref_zero_frac))
    print("     conditional q median %.0f -> %.0f 分   (训练正间隔中位 %.0f 分)"
          % (f0["q_median_min"], fL["q_median_min"], ref_pos_median))
    print("     H(q) 中位 %.4f -> %.4f" %
          (f0["q_entropy_median"], fL["q_entropy_median"]))
    print("     mean P(EOS) %.6f -> %.6f | late p95 %.6f" %
          (f0["p_eos_mean"], fL["p_eos_mean"], fL["p_eos_p95"]))
    # ⚠️⚠️ 上面这行 mean P(EOS) 的下降【不能直接读成"深 rollout 里停止信号塌了"】。
    #    深区间只剩"还没停下来"的住院,而"没停"按定义就是 P(EOS) 低的那些 ——
    #    这正是"P(EOS)->2e-6"那个说法的统计来源,而它是有偏的。
    #    实测(2026-08-09):三态 gate 的 mean P(stop) 有一模一样的形状
    #    (0.0092->0.00035,26×),但**同一条住院内配对**之后是 1.3~2.3 倍的【上升】。
    #    所以这里也必须用配对口径重新判一遍,两套机制才可比。
    _ew = _within_depth(got, "p_eos", BINS, label="P(EOS)")
    _verdict(_ew, "EOS hazard")
    # 时间那条"深处 Δt 从 60 分塌到 10 分"同样是区间均值,同样要配对。
    _qw = _within_depth(got, "q_median_min", BINS, label="正间隔条件中位(分钟)", fmt="%13.2f")
    _verdict(_qw, "条件正间隔幅度")
    bad = []
    if abs(fL["p_boundary_mean"] - (1.0 - ref_zero_frac)) > 0.10:
        bad.append("深处 mean P(boundary) 偏离训练 prevalence 超过 10pp")
    if abs(fL["p_boundary_mean"] - f0["p_boundary_mean"]) > 0.10:
        bad.append("P(boundary) 随深度漂移 %.1fpp" %
                   (100 * abs(fL["p_boundary_mean"] - f0["p_boundary_mean"])))
    if fL["q_entropy_median"] > f0["q_entropy_median"] * 1.3:
        bad.append("H(q) 随深度涨了 %.1f%%" %
                   (100 * (fL["q_entropy_median"] / max(f0["q_entropy_median"], 1e-9) - 1)))
    if (fL["q_median_min"] > f0["q_median_min"] * 2 or
            fL["q_median_min"] < f0["q_median_min"] / 2):
        bad.append("conditional q 中位随深度变了 %.1f 倍" %
                   (fL["q_median_min"] / max(f0["q_median_min"], 1e-9)))
    print()
    if bad:
        print("  ❌ 有漂移:%s" % " | ".join(bad))
        print("     -> 时钟不是'修好了',只是没有灾难性跳跃。")
    else:
        print("  ✅ 平稳:P(boundary)、conditional q 中位和 H(q) 都没有随深度系统漂移。")
    print("  ⚠️ 深层 bin 只包含尚未停止的 rollout，存在 survivor-composition 变化；"
          "它是定位图，不是因果效应。")
    print("  ⚠️ 这张表只说【自洽】。要证明时钟【对】,还要看 --true_dt 对照:")
    print("     同一批前缀,喂真值时钟 vs 自己的时钟,token 统计(TVD/长度比)分不分得开。")


def _trace_align(rows, NAME, tail_from, jump_min=2880.0):
    """对齐到【第一次异常跳跃】,看尾桶概率是怎么起来的。

    要分开的两个假说:
      甲 尾桶是第一颗多米诺:P_tail 一直贴地,某一步突然命中 -> 时钟跳 -> 之后才暴涨
         签名:命中【前】几步的 P_tail 仍然 ~0,命中【后】才抬起来
         -> 那是解码/支撑集的问题,重划桶就能大幅缓解
      乙 尾桶是最后一颗:普通误差先把状态推离训练分布,P_tail 逐步爬升,最后才命中
         签名:命中前 5~10 步 P_tail 已经单调上升几个数量级
         -> 那是表示/反馈的问题,重划桶只能减小后果,治不了漂移

    异常跳跃的阈值默认 2880 分(2 天):实测段内 >2 天的间隔只占 0.47%。
    """
    import numpy as _np
    got = [r for r in rows if r.get("_trace")]
    if not got:
        return
    print("\n" + "=" * 78)
    print("逐步轨迹:对齐到第一次 Δt > %.0f 分(%.1f 天)的跳跃 | %d 条"
          % (jump_min, jump_min / 1440, len(got)))
    print("=" * 78)
    W = 8                                     # 跳跃前后各看几步
    band = {k: [] for k in range(-W, W + 1)}
    n_jump, n_first_step = 0, []
    for r in got:
        tr = r["_trace"]
        j = next((q for q, e in enumerate(tr) if e["dt"] > jump_min), None)
        if j is None:
            continue
        n_jump += 1
        n_first_step.append(j)
        for k in range(-W, W + 1):
            if 0 <= j + k < len(tr):
                band[k].append(tr[j + k]["p_tail"])
    if not n_jump:
        print("  这批里【没有】出现异常跳跃 —— 时间闭环看起来是稳的。")
        return
    print("  %d / %d 条出现了异常跳跃 | 第一次跳跃发生在第 %.0f 步(中位)"
          % (n_jump, len(got), _np.median(n_first_step)))
    print()
    print("  %8s %14s %14s %10s   %s" % ("相对步", "P_tail 中位", "P_tail 均值", "样本数", ""))
    for k in range(-W, W + 1):
        v = _np.array(band[k]) if band[k] else _np.array([_np.nan])
        med = _np.median(v)
        bar = "#" * min(48, int(48 * med)) if med == med else ""
        tag = "  ← 跳跃就在这一步" if k == 0 else ""
        print("  %+8d %13.6f %14.6f %10d   %s%s" % (k, med, _np.mean(v), len(band[k]), bar, tag))
    pre = [_np.median(band[k]) for k in range(-W, 0) if band[k]]
    if len(pre) >= 3:
        rise = pre[-1] / max(pre[0], 1e-12)
        print()
        print("  跳跃【前】%d 步内 P_tail 中位从 %.3g 涨到 %.3g(%.1f 倍)"
              % (len(pre), pre[0], pre[-1], rise))
        if rise > 10:
            print("  => 假说【乙】:命中之前尾桶概率就在爬。是状态漂移把它推上去的,")
            print("     重划桶只能减小后果,治不了漂移本身。")
        else:
            print("  => 假说【甲】:命中之前尾桶概率一直贴地,是突然命中的。")
            print("     解码/支撑集的问题 —— 重划桶(顶桶 14.14 年 -> 7 天)能大幅缓解。")


def _time_health(rows, NAME):
    """⚠️ 这张表【必须】先于任何诊断指标看。

    理由:时钟是闭环的 —— Δt̂_t -> t̂_t -> 时间编码 -> h_{t+1} -> x̂_{t+1}, Δt̂_{t+1}。
    时间一炸,后面的 event token、停止位置、诊断【全部】跟着污染。
    拿一个 28 年跨度的 rollout 去报 top-1 是没有意义的。

    判 invalid 的三条硬线(任何一条不过,这个 ckpt 的自由生成结果不进主表):
      ① 尾桶命中率  中位 > 0        —— 尾桶代表值是 10 年,中位命中就是塌陷
      ② 生成跨度    中位 > 真实 LOS 中位 × 10
      ③ 连续尾桶    最大 run >= 3   —— 连着吐尾桶 = 闭环已经跑飞
    """
    import numpy as _np
    def q(k, f=lambda x: x):
        v = [f(r[k]) for r in rows if k in r and r[k] == r[k]]
        return _np.array(v) if v else _np.array([_np.nan])
    los = q("true_los_min", lambda x: x / 60.0)
    spn = q("t_span_gen", lambda x: x / 60.0)
    ref = q("t_span_ref", lambda x: x / 60.0)   # 读点之后【真实】还剩多久 —— 这才是分母
    print("\n" + "=" * 78)
    print("时间健康度 —— 先看这张,不过就别看诊断了")
    print("=" * 78)
    print("  %-26s 中位 %12.1f   均值 %12.1f   p90 %12.1f" % ("真实 LOS(小时)",
          _np.median(los), _np.mean(los), _np.percentile(los, 90)))
    print("  %-26s 中位 %12.1f   均值 %12.1f   p90 %12.1f" % ("生成跨度(小时)",
          _np.median(spn), _np.mean(spn), _np.percentile(spn, 90)))
    print("  %-26s 中位 %12.1f   均值 %12.1f   p90 %12.1f" % ("读点后真实剩余(小时)",
          _np.median(ref), _np.mean(ref), _np.percentile(ref, 90)))
    # 逐样本的比值(不是中位数之比 —— 中位数不能相除当比值的中位数用)
    _sp = q("t_span_gen"); _rf = q("t_span_ref")
    _okr = _np.isfinite(_sp) & _np.isfinite(_rf) & (_rf > 0)
    _rt = float(_np.median(_sp[_okr] / _rf[_okr])) if _okr.any() else float("nan")
    _rt_old = _np.median(spn) / max(_np.median(los), 1e-9)
    print("  %-26s %.3f      ← L2c 用这个(分母 = 读点后真实剩余)" % ("跨度比 逐样本中位", _rt))
    print("  %-26s %.3f      (分母错成整条 LOS 的旧口径,仅供对照)" % ("  旧口径 跨度中位/LOS中位", _rt_old))
    for k, lbl, unit in [("dt_max", "单步最大 Δt", "分钟"), ("dt_n_gt24h", "超过 24h 的 Δt 个数", "个"),
                         ("dt_n_zero", "零间隔个数(簇内)", "个"), ("dt_n_lastbin", "命中尾桶次数", "次"),
                         ("dt_run_lastbin", "连续尾桶最长", "次")]:
        v = q(k)
        print("  %-26s 中位 %12.1f   均值 %12.1f   p90 %12.1f  (%s)"
              % (lbl, _np.median(v), _np.mean(v), _np.percentile(v, 90), unit))
    _an = q("aud_n")
    if float(_np.nansum(_an)) > 0:
        _N = float(_np.nansum(_an))
        _mean_m = float(_np.nansum(q("aud_sum_mass"))) / _N
        _per = q("aud_sum_mass") / _np.maximum(q("aud_n"), 1)     # 每条 rollout 的均值
        print()
        print("  长间隔质量审计 M_{>K} = Σ_{k>K} p(k)  ← mask【之前】的原始分布,和干预无关")
        print("     %-30s %.6g" % ("每步平均 M_{>K}", _mean_m))
        print("     %-30s 中位 %.6g | p90 %.6g" % ("每条 rollout 的平均 M_{>K}",
              _np.median(_per), _np.percentile(_per, 90)))
        print("     %-30s %.6g" % ("单步最大 M_{>K}", float(_np.nanmax(q("aud_max_mass")))))
        for k, lbl in (("aud_n_mass_gt_01", "M_{>K} > 0.01 的步"),
                       ("aud_n_mass_gt_10", "M_{>K} > 0.10 的步"),
                       ("aud_n_argmax_gt", "argmax 落在 K 以上的步"),
                       ("aud_n_median_gt", "中位桶落在 K 以上的步(mask 会真的改结果)")):
            v = q(k)
            print("     %-30s %d / %.0f = %.4f%%   有过的病人占 %.1f%%"
                  % (lbl, int(_np.nansum(v)), _N, 100 * float(_np.nansum(v)) / _N,
                     100 * float((v > 0).mean())))
        print("     ⚠️ 两个模型都被 mask 住、生成上都没有极端跳跃,但 M_{>K}=1e-5 和 0.65")
        print("        健康度完全不同。这几行才是模型【本身】想不想吐长间隔的读数。")
    lr = q("dt_lastbin_rate")
    print("  %-26s 中位 %11.2f%%   均值 %11.2f%%   >0 的占 %.1f%%"
          % ("尾桶命中率", 100 * _np.median(lr), 100 * _np.mean(lr),
             100 * float((lr > 0).mean())))
    bad = []
    if _np.median(lr) > 0:
        bad.append("尾桶命中率中位 %.2f%% > 0" % (100 * _np.median(lr)))
    if _rt == _rt and not (0.1 <= _rt <= 10.0):
        bad.append("跨度比 %.2f 超出 L1 线 [0.1, 10]" % _rt)
    if _np.percentile(q("dt_run_lastbin"), 90) >= 3:
        bad.append("p90 连续尾桶 %.0f 次" % _np.percentile(q("dt_run_lastbin"), 90))
    # L2c 单独报,不进 L1 的 INVALID 判定 —— 两层的阈值不一样,混在一起就是我先前
    # 拿 L1 的 [0.1,10] 去放行一个 L2 该判掉的偏差。
    if _rt == _rt:
        print("  %-26s %s  (L2c 线 [0.8, 1.25])"
              % ("L2c 跨度比", "✅ 过" if 0.8 <= _rt <= 1.25 else "❌ 不过"))
    print()
    if bad:
        print("  ❌ 时间闭环 INVALID(L1):%s" % " | ".join(bad))
        print("     -> 这个 ckpt 的自由生成结果【不进主表】。先修时间,别读下面的诊断数。")
    else:
        print("  ✅ L1 三条硬线通过(注意:L1 只判'没炸',判不了误差累积)")
    return not bad


def _show_examples(rows, NAME, CAND, EOS, n):
    """逐条打印前 n 例。聚合数字全对、每一条却荒唐,这是我在这个项目上栽过的坑 ——
       长度比中位 1.00 完全可以由"一半 3 个 token 就停 + 一半跑满 1024"凑出来。"""
    def nm(t):
        return NAME.get(int(t), "?%d" % int(t))
    got = [r for r in rows if "_sn" in r][:n]
    if not got:
        return
    print("\n" + "=" * 78)
    print("逐条 sanity(前 %d 例)—— 聚合数字对 ≠ 每一条都合理" % len(got))
    print("=" * 78)
    for j, r in enumerate(got):
        sn = r["_sn"]
        gen, gt = sn["gen"], sn["gen_t"]
        # 停止原因:是自己吐了 END,还是被 max_new 掐掉的
        if any(int(t) == EOS for t in gen):
            k = next(q for q, t in enumerate(gen) if int(t) == EOS)
            stop = "自己吐 END(第 %d 步)" % k
        else:
            stop = "**没吐 END,被上限掐断**"
        # 生成里出现的诊断(generation head 自己说的)
        gdx = [nm(t) for t in gen if int(t) in set(CAND)]
        print("\n[%d] 病人 %s" % (j + 1, r.get("subject_id", "?")))
        print("    长度   真实该生成 %-5s 实际生成 %-5s 比值 %s"
              % (sn["n_ref"], len(gen),
                 ("%.2f" % (len(gen) / sn["n_ref"])) if sn["n_ref"] > 0 else "-"))
        print("    停止   %s" % stop)
        # ⚠️ generate() 返回的 t 从 seed_dt.sum()(= 前缀总跨度)起算,不是从 0。
        #    直接打 gt[-1] 会把前缀跨度算进"生成跨度"里 —— 必须减掉基准点。
        _t0 = sn["t_span_given"]
        _span = ((gt[-1] - _t0) if gt else 0.0)
        print("    时间   真实 LOS %.1f h | 生成跨度 %.1f h | 已给前缀跨度 %.1f h(病人全部既往史)"
              % (r["true_los_min"] / 60.0, _span / 60.0, _t0 / 60.0))
        _d = [gt[0] - _t0] + [gt[q] - gt[q - 1] for q in range(1, len(gt))]
        print("    Δt(前12,分钟) %s" % " ".join("%.0f" % x for x in _d[:12]))
        if _d:
            _mx = max(_d)
            _big = sum(1 for x in _d if x > 1440)          # 超过一天的跳
            print("    Δt 统计     最大 %.0f 分钟(%.1f 天)| 超过一天的跳 %d/%d 个 | 零间隔 %d 个"
                  % (_mx, _mx / 1440.0, _big, len(_d), sum(1 for x in _d if x == 0)))
        print("    真主诊断      %s" % nm(r["true_primary"]))
        print("    生成头说的    %s" % (", ".join(gdx[:4]) if gdx else "(一个诊断都没吐)"))
        print("    诊断头说的    %s  | 真值排名 %s / p_true %s"
              % (nm(r["ar_top1_tok"]) if "ar_top1_tok" in r else "(无诊断头)",
                 r.get("ar_rank", "-"),
                 ("%.4f" % r["ar_p_true"]) if "ar_p_true" in r else "-"))
        print("    池化范围      切在第 %s 步(END 前)| 屏蔽掉自己生成的诊断 %s 个 | 实用 %s 个 token"
              % (r.get("ar_cut", "-"), r.get("ar_n_dx_dropped", "-"), r.get("ar_n_kept", "-")))
        print("    已给结尾      %s" % " ".join(nm(t) for t in sn["given"]))
        print("    生成开头      %s" % " ".join(nm(t) for t in gen[:8]))
    print("\n看这几样:① 有没有一条'没吐 END' ② 生成跨度和真实 LOS 是不是同量级")
    print("         ③ Δt 是不是一串 0(簇内)夹着大跳 ④ 生成头和诊断头说的是不是同一个病")


def _report(hname, rows, pids, trunc, max_new, NAME):
    print("\n" + "-" * 78)
    print("读点 %s | %d 条" % (hname, len(rows)))
    print("-" * 78)
    fit = ~trunc                                     # 真实长度装得下 max_new 的那些
    print("  真实长度 > max_new(%d)的:%d 条 (%.1f%%) —— 这些【不参与】'会不会停'"
          % (max_new, int(trunc.sum()), 100 * trunc.mean()))

    st = stop_stats([r for r, f in zip(rows, fit) if f])
    lo, hi = cluster_bootstrap([float(r["stopped"]) for r, f in zip(rows, fit) if f], pids[fit])
    print("\n  ① 会不会停(只算装得下的 %d 条)" % st.get("n", 0))
    print("     走到 EOS_STAY: %.2f%%  95%%CI[%.2f%%, %.2f%%]" % (100 * st["stop_rate"], 100 * lo, 100 * hi))
    print("     生成长度 中位 %.0f | p90 %.0f" % (st["n_gen_median"], st["n_gen_p90"]))

    dp = disp_stats(rows)
    print("\n  ② 出院去向")
    print("     恰好 1 个 %.2f%% | 0 个 %.2f%% | 多于 1 个 %.2f%% | 平均 %.2f"
          % (100 * dp["exactly_one"], 100 * dp["zero"], 100 * dp["more_than_one"], dp["mean"]))

    # ⚠️ 生成长度要跟 n_ref 比(这个读点【本该生成】多少),不是 true_body(整段多长)。
    #    两者只在"入院时刻"读点近似相等。出院前读点上 true_body 中位 150 而 n_ref 中位
    #    只有 14 —— 拿前者当分母会报出"比值 0.14,生成得远远不够",而实际是生成了 29 个、
    #    偏多一倍。同一份报告里 ⑦ 印的是对的,③ 印的是错的,自相矛盾。
    #    这和截断判据是同一个根因:true_body 与读点无关。
    for key, tkey, nm in (("n_dx", "true_n_dx", "③ 诊断坨大小"),
                          ("n_body", "n_ref", "  生成长度(对比:这个读点本该生成多少)")):
        c = count_stats([r[key] for r in rows], [r[tkey] for r in rows], nm)
        print("\n  %s" % nm)
        print("     生成中位 %.1f vs 真实中位 %.1f | 比值中位 %.2f | 绝对误差中位 %.1f"
              % (c["gen_median"], c["true_median"], c["ratio_median"], c["abs_err_median"]))

    # 两个口径都报。"恰好是最后一个"是很严的【位置】要求(模型得学会 ord_key 把主诊断
    # 排在末尾这个约定);"在集合里"只问内容对不对。两个数分开看才知道错在哪一层。
    v_last = [float(r["last_dx"] == r["true_primary"]) for r in rows]
    v_in = [float(r["true_primary"] in set(r["dx_set"])) for r in rows]
    lo2, hi2 = cluster_bootstrap(v_last, pids)
    lo3, hi3 = cluster_bootstrap(v_in, pids)
    print("\n  ⑤ 主诊断")
    print("     严格(EOS 前最后一个就是它) %.2f%%  95%%CI[%.2f%%, %.2f%%]"
          % (100 * np.mean(v_last), 100 * lo2, 100 * hi2))
    print("     宽松(出现在生成的诊断里)   %.2f%%  95%%CI[%.2f%%, %.2f%%]"
          % (100 * np.mean(v_in), 100 * lo3, 100 * hi3))

    pr = [set_prf(r["dx_set"], r["true_dx_set"]) for r in rows]
    pr = [x for x in pr if x]
    print("\n  ⑥ 出院诊断集合(精确率在这里【有定义】:预测集合是模型自己吐的)")
    print("     召回 %.2f%% | 精确率 %.2f%% | F1 %.3f | 预测中位 %.0f 个 vs 真实中位 %.0f 个"
          % (100 * np.mean([x["recall"] for x in pr]), 100 * np.mean([x["precision"] for x in pr]),
             np.mean([x["f1"] for x in pr]),
             np.median([x["n_pred"] for x in pr]), np.median([x["n_true"] for x in pr])))

    if rows and "bleu" in rows[0]:
        bl = np.array([r["bleu"] for r in rows], dtype=float)
        print("\n  ⑦ BLEU / ROUGE")
        print("     BLEU-1 %.4f | BLEU-2 %.4f | BLEU-3 %.4f | BLEU-4 %.4f"
              % tuple(bl[:, k].mean() for k in range(4)))
        print("     ROUGE-1 %.4f | ROUGE-2 %.4f | ROUGE-L %.4f"
              % (np.mean([r["rouge1"] for r in rows]), np.mean([r["rouge2"] for r in rows]),
                 np.mean([r["rougeL"] for r in rows])))
        print("     生成中位 %.0f token vs 参考中位 %.0f token"
              % (np.median([r["n_gen"] for r in rows]), np.median([r["n_ref"] for r in rows])))
        # ⚠️ BLEU 的两个分量必须并排出现,否则"少写"会被读成"变好了"
        # (x8 加权实测 长度 -33% 而 BLEU 反涨且显著)。格式在 bleu_breakdown_lines,
        # 那是唯一出处 —— merge_freegen 打的是同一份。
        for _ln in bleu_breakdown_lines(rows):
            print("     " + _ln)
        if "bleu_copy" in rows[0]:
            bc = np.array([r["bleu_copy"] for r in rows], dtype=float)
            print("     ── 地板(把已给的那段循环重放,零预测能力)──")
            print("     BLEU-1 %.4f | BLEU-2 %.4f | ROUGE-1 %.4f | ROUGE-L %.4f"
                  % (bc[:, 0].mean(), bc[:, 1].mean(),
                     np.mean([r["rouge1_copy"] for r in rows]),
                     np.mean([r["rougeL_copy"] for r in rows])))
            print("     模型 − 地板:BLEU-1 %+.4f | BLEU-2 %+.4f"
                  % (bl[:, 0].mean() - bc[:, 0].mean(), bl[:, 1].mean() - bc[:, 1].mean()))
        # 参考段是什么组成的,决定这两个数在量什么。实测(1000 条 test):
        #   入院时刻 CHART 47.3% + LAB 37.4%,诊断类 4.1%
        #   +24h    CHART 51.9% + LAB 35.6%,诊断类 5.1%
        #   出院前  CHART 0%    + LAB 0%,   诊断类 78.4%   <- 只有它量的是"猜没猜中病"
        print("     参考段构成:%s" % ("出院簇,诊断类 78.4%(这个读点量的是猜没猜中病)"
                                      if hname.startswith("出院前") else
                                      "监护化验流为主,诊断类不到 6%(量的是流对不对)"))


if __name__ == "__main__":
    main()
