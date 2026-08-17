#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""stay_loader.py -- 住院级 dataloader。一个样本 = 一次住院(带前几次住院的诊断当前缀)。

替代 dataloader.py(那个是病人级的,一个样本 = 一个病人的一生)。旧文件保留不动 ——
之前所有实验的 checkpoint 还靠它复现。

读 frame_stay.npy(8 列 int32)+ stay_index.npz:

    0 subject_id   1 t_minute   2 token_id   3 dt_bucket
    4 cens         5 cluster_first           6 fg_mask    7 ord_key

三件和旧 loader 根本不同的事
---------------------------
**① 簇内顺序按 ord_key,不再写死 DX_ANCHORS。** 规则一条:按 (t_minute, ord_key) 排,
在相同 (t, ord_key) 的组内随机打乱。ord_key 已经把段次和优先级都编码进去了:

     0 性别      1 年龄     2 种族     3 婚姻     4 BMI     5 年代     6 入院时刻
     7 【1】SEC_PREV_DX
     8 前史锚点(出院去向)   9 前史可打乱   10 前史主诊断
    11 【2】SEC_ED
    12 本次锚点            13 本次可打乱   14 本次主诊断
    15 EOS_STAY

⚠️ 这张表的【唯一权威出处】是 build_frame_stay_v9.py 里的 ORD_* 常量,这里是抄给人看的。
   2026-07-30 加固定表头时整体重编过号,而这份文档当时【漏改了】—— 旧表写的是
   "1 前史锚点 / 3 前史主诊断 / 7 本次主诊断 / 8 EOS",照它写下一个评测会把 ord=3
   (其实是婚姻)当成前史主诊断。改动 ord_key 时这里必须跟着改。

主诊断必须留在 EOS 前面 —— 这是整个设计的落点。旧 loader 对每个时间戳组整组 permute,
会把它洗到中间去。

**② CE 目标由 fg_mask 定,不再用 icd_only 那套写死的区间。**

    tgt[i] = tok[i+1]   当 fg[i+1] == 1(本次住院段)
           = -100        否则(前史段)

边界那一格【是前景】:前史最后一个 token 的目标是本次住院的第一个 token,
等于白拿一个"这个人会再次入院"的信号。

**③ 按长度分桶 + bs>1。** 序列长度中位只有 115、p95 1150。bs=1 + 固定 block 4096 的话
92.9% 的前向算在 pad 上。分桶之后 padding 掉到桶内波动。

顺带修掉一个旧 bug:`F.cross_entropy(reduction='mean')` 在 bs=1 下是【按样本】归一化 ——
一个只有 3 个前景 token 的短住院和一个有 3000 个的长住院对梯度贡献一样大。bs>1 之后
归一化变成按 token across batch,这才是标准做法。

用法:
    dl = StayLoader(FRAME_STAY, INDEX, split="train", sample_by="stay", token_budget=8192)
    b  = dl.get_batch()
"""
import os
import numpy as np

C_SID, C_T, C_TOK, C_DT, C_CENS, C_FIRST, C_FG, C_ORD = range(8)

# 本次住院段主诊断的 ord_key。权威出处:build_frame_stay_v9.py 的
#   ORD_PRIMARY(10) + ORD_SEG_CUR(4) = 14      (ORD_EOS = 15,绝对值不加偏移)
# ⚠️ 光靠"记得同步改"不够 —— 2026-07-30 加固定表头时整体重编过号,这个文件顶上那张
#    说明表当时就漏改了。所以 one_stay 里有一条【对着 stay_index 的 primary_token】
#    的断言守着它:ord 编号一变,第一个 batch 就会响。
ORD_CUR_PRIMARY = 14
ORD_EOS         = 15        # 绝对值,不加段偏移(见上面那张表)

# 分桶边界(token 数)。桶内 T 取桶上界 -> 只有 6 种张量形状,对 ROCm 友好。
BUCKETS = (128, 256, 512, 1024, 2048, 4096)


def truncate_head_tail(seg, T, n_header):
    """裁到 T:【保头 n_header 行 + 保尾】。返回 (seg, nh)。

    保尾是因为主诊断和 EOS 在末尾,是要预测的东西,绝不能裁掉。
    保头是因为表头(性别/年龄/种族/婚姻/BMI/年代/入院时刻 + 【1】)是"每条住院都有"的固定
    条件信息 —— 纯保尾会把 0.84% 最长的住院的表头整个切掉,那它就不是固定表头了。

    ⚠️ 这个函数是【训练和评测的共用出处】。评测时输入构造和训练不一致是最典型的漂移源,
       这个项目已经吃过一次亏,所以两边都调这一个函数,不许各写一份。
    """
    if len(seg) <= T:
        return seg, 0
    nh = min(int(n_header), T // 2)              # T 极小时的安全网(真实最小桶是 128)
    if not nh:
        return seg[-T:], 0
    return np.concatenate([seg[:nh], seg[-(T - nh):]]), nh


class StayLoader:
    def __init__(self, frame_path, index_path, split="train", block_max=4096,
                 token_budget=8192, sample_by="stay", seed=0, bucket_seed=0,
                 device="cpu", pad_id=0, vocab_path=None, use_ignore_loss=False,
                 shuffle_clusters=True, dt_loss_all=False, min_bs=1, max_bs=64,
                 dt_next_token=False, dx_not_in_stream=False, dt_positive_only=False,
                 canonical_order=False, gate=False):
        """
        split       : "train" | "val" | "test" | None(全要)
        sample_by   : "stay"    每条住院等概率(反复入院的重病人权重大)
                      "patient" 先等概率抽病人再抽他的一条住院(每个病人权重相同)
        token_budget: 每步的 token 预算,bs = clip(budget // T, min_bs, max_bs)。
                      让每步的计算量大致恒定,不然长桶会 OOM、短桶会闲着。
        seed        : 抽【哪几条住院】的随机源。多卡训练时【每个 rank 不同】。
        bucket_seed : 抽【哪个桶】的随机源。多卡训练时【所有 rank 必须相同】。
                      分成两个随机源的理由:
                      ① 每步的耗时由最慢的 rank 决定。各 rank 独立抽桶的话,
                         86% 的步里至少有一个 rank 落在最贵的 T=4096 桶(1-(1-0.22)^8),
                         等于几乎每步都按最贵的桶付钱。同步抽桶后每步耗时才是各桶的加权平均。
                      ② 梯度 all-reduce 是按 rank 平均的。各 rank token 数不同时,
                         长序列会被轻微降权;同桶之后 token 数一致,权重就是干净的按 token。
        dt_loss_all : True = 所有位置都算时间损失;False(默认)= 只在 cluster_first
        """
        self.data = np.load(frame_path, mmap_mode="r")
        assert self.data.shape[1] == 8, "frame_stay 应该是 8 列,拿到 %d 列" % self.data.shape[1]
        z = np.load(index_path, allow_pickle=False)
        S = {c: z[c] for c in z["cols"]}

        m = np.ones(len(S["stay_uid"]), dtype=bool)
        if split is not None:
            m = S["split"] == {"train": 0, "val": 1, "test": 2}[split]
        self.idx = {k: v[m] for k, v in S.items()}
        self.n = int(m.sum())
        assert self.n > 0, "split=%s 里没有 stay" % split

        self.block_max = int(block_max)
        self.token_budget = int(token_budget)
        self.sample_by = sample_by

        # ---------- 固定表头的长度(性别/年龄/种族/婚姻/BMI/年代/入院时刻 + 【1】段标记)
        # 每条 stay 都有,恒定。截断时必须保住它 —— 见 one_stay。
        # 老帧没有这一列,取 0 就退回原来的纯保尾行为。
        self.n_header = int(self.idx["n_header"][0]) if "n_header" in self.idx else 0
        if self.n_header:
            assert len(np.unique(self.idx["n_header"])) == 1, \
                "n_header 不恒定,截断保头的假设不成立"
        self._seed, self._bucket_seed = int(seed), int(bucket_seed)
        self.rng = np.random.default_rng(seed)                # 抽哪几条(每 rank 不同)
        self.bkt_rng = np.random.default_rng(bucket_seed)     # 抽哪个桶(所有 rank 相同)

        # ---------- ignore_loss:哪些 token【不该被要求预测】
        #
        # 这是词表里一直存在的一列,标的是"模型该看见、但不该被考"的 token:
        #   VASO 升压药 / DIURETIC 利尿剂 / PROC 插管上机影像 / MICRO 培养 / OUTPUT 引流
        #     -> 这些是【医生的动作】。要求模型预测医生下一步会怎么处置,学到的是治疗习惯,不是疾病
        #   EDDX 急诊初诊 -> 那是急诊医生当场的判断,实测 39.4% 到出院并没有被确认
        #   PHECODE:*H 既往史码 -> "以前得过",不是这次发生的
        #
        # ⚠️ 从 6 列帧换到 8 列帧时,我只接了新的 fg_mask 那条轴,把这一列漏了。
        #    结果是词表说"别打分"、帧说"要打分",loader 静默地只听了后者 —— 那些 token
        #    一直在被当预测目标训练。这里补上:CE 目标必须【两个条件同时满足】。
        #
        # dt 头不受影响:它预测的是"下一件事什么时候发生",和那件事是不是医生的动作无关。
        self.use_ignore_loss = bool(use_ignore_loss)
        if vocab_path is None:
            # 先找【帧文件同目录】(build_frame_stay_v9.py --out-vocab 默认就写在这儿,
            # 新的 frame_v9_stay2 布局是这样);找不到再退到旧布局
            # data/frame_v9_fullpop/frame_stay.npy + data/labels_v9_stay.csv(两层深)。
            cand1 = os.path.join(os.path.dirname(os.path.abspath(frame_path)), "labels_v9_stay.csv")
            cand2 = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(frame_path))),
                "labels_v9_stay.csv")
            vocab_path = cand1 if os.path.exists(cand1) else cand2
        self.ignore_tok = np.zeros(1 << 16, dtype=bool)
        # 词表大小【从词表文件读】,不能用 config.N_VOCAB 那个写死的 3395 ——
        # 住院原生帧的词表加了 39 个表头 token(AGE/RACE/MARITAL/BMI/ERA/HOUR),现在是 3434。
        # 写死的话 embedding / lm_head 会小 39 行,表头 token 一进来就越界。
        import csv as _csv
        with open(vocab_path) as f:
            _rows = list(_csv.DictReader(f))
        self.n_vocab = max(int(r["token_id"]) for r in _rows) + 1
        self.vocab_path = vocab_path
        if self.use_ignore_loss:
            for r in _rows:
                if r.get("ignore_loss", "0") == "1":
                    self.ignore_tok[int(r["token_id"])] = True
            self.n_ignore = int(self.ignore_tok.sum())
        else:
            self.n_ignore = 0
        self.device = device
        self.pad_id = int(pad_id)
        self.shuffle_clusters = bool(shuffle_clusters)
        self.dt_loss_all = bool(dt_loss_all)
        self.dt_next_token = bool(dt_next_token)
        self.dx_not_in_stream = bool(dx_not_in_stream)
        self.dt_positive_only = bool(dt_positive_only)
        self.canonical_order = bool(canonical_order)
        # --- 三态 transition gate(--gate)
        # 生成流里【同时】删掉本次主诊断(ord 14)和本次 EOS(ord 15),停止改由时间头的
        # 第 45 类(STOP)负责。理由见 architecture.loss_transition 的 docstring:
        #   ① 旧结构 622/624 个 EOS 的前驱就是主诊断 -> "看见诊断就 EOS"的捷径。
        #      诊断已经被 dx_not_in_stream 拿走了,再留着 EOS CE 就是让生成头去猜
        #      一个它再也看不见前驱的 token。
        #   ② EOS 留在事件 CE 里 + 新增 stop 类 = 两套互相竞争的停止机制。
        # ⚠️ gate 蕴含 dx_not_in_stream 和 dt_next_token,不是可选组合(下面断言)。
        self.gate = bool(gate)
        if self.gate:
            assert dx_not_in_stream, "--gate 必须配 --dx_not_in_stream(诊断先出流)"
            assert dt_next_token, "--gate 必须配 --dt_next_token(same/advance 就是它的语义)"
            assert not dt_positive_only, \
                "--gate 和 --dt_positive_only 互斥:gate 的第 0 类就是 hurdle 的边界项"
            assert not dt_loss_all, "--gate 的掩码由 fg + STOP 定,不能再用 --dt_loss_all"
        # 删失审计计数器(见 one_stay 末尾)。gate 拿掉了删失机制,前提是目标全是观测到的;
        # 这两个数就是那个前提的实测证据,train.py 开跑前打印。
        self.gate_cens_hit = 0        # 被监督的 transition 位置里,原 cens != 0 的个数(描述用)
        self.gate_cens_bad = 0        # 其中【是 ADVANCE】的个数 —— 违反前提,必须为 0
        self.gate_cens_sup = 0        # 被监督的 transition 位置总数
        self._dt_edges = None
        if self.dt_next_token:
            import json as _j
            _mp = os.path.join(os.path.dirname(os.path.abspath(frame_path)), "frame_meta.json")
            assert os.path.exists(_mp), "dt_next_token 需要 frame_meta.json 里的 dt_edges_min"
            self._dt_edges = np.asarray(_j.load(open(_mp))["dt_edges_min"], dtype=np.float64)
        self.min_bs, self.max_bs = int(min_bs), int(max_bs)

        # dt 桶数:优先读 frame_meta.json。别去扫 data[:, C_DT] —— 那是跨列步进,
        # 会把整个 5.5 GB 帧读一遍,只为拿一个最大值。
        self.n_dt_buckets = None
        _meta = os.path.join(os.path.dirname(os.path.abspath(frame_path)), "frame_meta.json")
        if os.path.exists(_meta):
            import json
            self.n_dt_buckets = int(json.load(open(_meta))["n_dt_buckets"])
        if self.n_dt_buckets is None:
            mx = 0
            for k in range(0, len(self.data), 20_000_000):
                mx = max(mx, int(np.asarray(self.data[k:k + 20_000_000, C_DT]).max()))
            self.n_dt_buckets = mx + 1

        # ---------- 采样权重
        if sample_by == "stay":
            w = np.ones(self.n, dtype=np.float64)
        elif sample_by == "patient":
            # 每个病人总权重 1,均分给他的每条住院。注意分母要用【本 split 内】的条数,
            # 不能用索引里的 n_stays_of_pat —— split 是按病人切的,所以两者相等,
            # 但显式重算一遍,免得以后 split 规则改了这里静默出错。
            _, inv, cntv = np.unique(self.idx["subject_id"], return_inverse=True,
                                    return_counts=True)
            assert (cntv[inv] == self.idx["n_stays_of_pat"]).all(), \
                "split 内的住院数和索引里的 n_stays_of_pat 不一致,采样权重会算错"
            w = 1.0 / cntv[inv].astype(np.float64)
        else:
            raise ValueError("sample_by 只能是 stay / patient,拿到 %r" % sample_by)

        # ---------- 分桶
        assert self.block_max <= BUCKETS[-1], \
            "block_max %d 超过最大桶 %d,超出的 stay 会永远抽不到" % (self.block_max, BUCKETS[-1])
        L = np.minimum(self.idx["seq_len"], self.block_max)
        self.bkt_of = np.minimum(np.searchsorted(np.array(BUCKETS), L, side="left"),
                                 len(BUCKETS) - 1)
        self.buckets = []                       # [(T, rows, cdf, weight_sum, bs), ...]
        for bi, T in enumerate(BUCKETS):
            rows = np.flatnonzero(self.bkt_of == bi)
            if not len(rows):
                continue
            ww = w[rows]
            bs = int(np.clip(self.token_budget // T, self.min_bs, self.max_bs))
            bs = min(bs, len(rows))
            self.buckets.append((int(T), rows, np.cumsum(ww) / ww.sum(), float(ww.sum()), bs))

        # ⚠️ 选桶概率必须 ∝ 权重 / bs,不能 ∝ 权重。
        #    每步从某个桶抽 bs 条,而 bs 各桶不同(短桶 64、长桶 2)。若按权重选桶,
        #    短序列会被系统性超采样 —— 而住院次数多的病人前史长、落在长桶,就被压下去了。
        #    实测这个偏差不小:sample_by="stay" 下"抽到的住院其病人平均住院次数"
        #    从理论的 7.69 掉到 6.01。除以 bs 之后每步来自各桶的期望样本数正好 ∝ 权重。
        #    副作用是长桶被选中的频率变高,但每步的有效 token 数反而【上升】(长序列 pad 少)。
        pr = np.array([b[3] / b[4] for b in self.buckets], dtype=np.float64)
        self.bkt_cdf = np.cumsum(pr) / pr.sum()
        self.bkt_prob = pr / pr.sum()

    def __len__(self):
        return self.n

    # ------------------------------------------------------------------ 桶统计
    def bucket_report(self):
        out = []
        for j, (T, rows, _, wsum, bs) in enumerate(self.buckets):
            Ls = np.minimum(self.idx["seq_len"][rows], self.block_max)
            out.append(dict(T=T, n=len(rows), share=wsum, bs=bs,
                            p_step=float(self.bkt_prob[j]),
                            mean_len=float(Ls.mean()),
                            pad=1.0 - float(Ls.mean()) / T))
        return out

    # ------------------------------------------------------------------ 复位随机数
    def reset_rng(self):
        """把两个随机源复位到构造时的种子。

        ⚠️ 【每次 val 评测前必须调】。不复位的话随机流会一直往前走,于是每个评测点抽到的
           是【不同的一批住院】—— 实测跨 10 个评测点,平均序列长在 823 ~ 1488 之间摆
           (变异 19%)。长住院和短住院的 loss 尺度差很多,val 曲线的起伏就主要来自
           "这次抽到了哪些桶"而不是模型有没有变好:
             · best_val 可能只是运气好抽到简单的一批
             · improved = vtot < best_val 在比不可比的数
             · early stop 的 patience 判据建立在噪声上
           复位之后每个评测点看同一批住院,val 曲线才是可比的。
        """
        self.rng = np.random.default_rng(self._seed)
        self.bkt_rng = np.random.default_rng(self._bucket_seed)

    # ------------------------------------------------------------------ 单条住院
    def one_stay(self, i, T):
        """返回这条住院裁到 T 之后的各个数组。i 是【本 split 内】的下标。"""
        a, b = int(self.idx["row_start"][i]), int(self.idx["row_end"][i])
        seg = np.asarray(self.data[a:b]).astype(np.int64)

        # --- 簇内打乱:按 (t, ord_key) 分组,组内随机排。
        #     一次 lexsort 搞定,不用逐组 permutation:主键 t、次键 ord_key、末键随机数,
        #     相同 (t, ord_key) 的行就被随机数排成一个均匀随机排列。
        # --- canonical serialization(--canonical_order):同一时刻永远按同一套确定性规则排。
        #     动机(实测):簇内不同 ord_key 的个数【中位是 1】,所以 96.32% 的 token 处在
        #     随机并列组里 —— 生成头 96% 的时间在学一个【没有正确答案】的顺序。
        #     同一个集合 {A,B,C} 这次排成 A→C→B、下次 B→A→C,模型被迫预测 serialization
        #     artifact,产生不可约的排列熵。
        #     ⚠️ 真实时间【完全不动】:同簇仍然 Δt=0。改的只是 serialization coordinate。
        #     排序键 (t, ord_key, token_id)。token_id 天然就是模态序 —— 实测词表的
        #     命名空间在 token_id 上连续成块(35 块 / 3434 个 token),所以不用另建映射。
        if getattr(self, "canonical_order", False) and len(seg) > 1:
            seg = seg[np.lexsort((seg[:, C_TOK], seg[:, C_ORD], seg[:, C_T]))]
        elif self.shuffle_clusters and len(seg) > 1:
            r = self.rng.random(len(seg))
            seg = seg[np.lexsort((r, seg[:, C_ORD], seg[:, C_T]))]

        seg, nh = truncate_head_tail(seg, T, self.n_header)

        # --- 把本次住院的主诊断【从生成流里整个删掉】(--dx_not_in_stream)。
        #     动机:生成头只负责"病程怎么走 + 什么时候 END",诊断交给诊断头。
        #     这比"生成完再把自己吐的诊断屏蔽掉"干净 —— 后者是补丁,前者从构造上就没有泄漏。
        #     ⚠️ 必须删在【dt 重算之前】:删掉一行会改变"到下一个 token 的间隔",
        #        删在后面的话 dtb / cluster_first / tmin 全对不上。
        #     ⚠️ 只删【本次住院】那一个(ORD_CUR_PRIMARY)。前史里的诊断是合法输入(病人已知既往史),
        #        模型不需要"生成"它们,留着。
        _dx_cut = None
        if getattr(self, "dx_not_in_stream", False):
            _q = np.flatnonzero(seg[:, C_ORD] == ORD_CUR_PRIMARY)
            if len(_q) == 1:
                # 删完之后原来那一格就是 EOS_STAY,池化范围 [0, _q) 恰好 = 全部观测,不含 EOS。
                _dx_cut = (int(_q[0]), int(seg[_q[0], C_TOK]))
                seg = np.delete(seg, _q[0], axis=0)

        # --- 三态 gate:本次段的 EOS 也从流里删掉(--gate)。必须【同样删在 dt 重算之前】。
        #     ⚠️ 判据带 fg==1。实测前史段 0 个 EOS(400 条采样),但帧要是哪天把前次住院的
        #        结束标记也写进来,那是【合法输入】(病人确实出过院),不能连着删。
        #     ⚠️ 删掉之后"最后一个临床事件 -> 出院"这段间隔就没有监督了 ——
        #        实测中位 586 分/均值 1239/P90 3196,只有 7.8% 是 0。这是【已知代价】,
        #        换来的是"停止"不再和 3434 个事件 token 在同一个 softmax 里竞争。
        #        评测的跨度比分母因此必须换成"最后一个临床事件时刻",不是出院时刻。
        _eos_cut, _cens_orig = False, None
        if getattr(self, "gate", False):
            _e = np.flatnonzero((seg[:, C_ORD] == ORD_EOS) & (seg[:, C_FG] == 1))
            if len(_e):
                seg = np.delete(seg, _e, axis=0)
                _eos_cut = True

        # --- cluster_first 【无条件重算】,不能只在打乱时算。
        #     保尾截断如果切在簇中间,首行从帧里带来的 first=0 会让那一簇整个丢掉时间监督。
        #     它只是时间戳的函数,重算很便宜。
        if len(seg) > 1:
            tt = seg[:, C_T]
            f = np.zeros(len(seg), dtype=np.int64)
            f[0] = 1
            f[1:] = (tt[1:] != tt[:-1]).astype(np.int64)
            seg[:, C_FIRST] = f
        else:
            seg[:, C_FIRST] = 1

        L = len(seg)
        tok, tmin = seg[:, C_TOK], seg[:, C_T]
        dtb, cens, cf, fg = seg[:, C_DT], seg[:, C_CENS], seg[:, C_FIRST], seg[:, C_FG]
        if getattr(self, "dt_next_token", False):
            # ---- next-token Δt 语义(修 rollout 的时间膨胀)
            # 帧里的 C_DT 存的是"到【下一个不同时间戳】的间隔",同一簇里每一行都带着它。
            # 但生成时是【每个 token】都用一次 dt 推进时钟 —— 同刻的 6 个 token 就把时钟
            # 推了 6 次,跨度膨胀约 6 倍(实测 79.2% 的簇是多 token,簇内 dt 桶 100% 相同
            # 且 99% 非零)。而生成的 Δt 还会喂回 set_dt 和时间 RoPE,所以生成的 token
            # 序列本身也被污染。
            #
            # 正确目标是"到【下一个 token】的间隔":簇内为 0,簇末才是正间隔。
            # 帧里有 t_minute,可以现算,不用重建帧。
            # ⚠️ 分桶必须 side="right" —— 在【簇末行】上重算和帧里存的值 100.00% 逐位相同
            #    (实测 10,604 个位置),side="left" 只有 62.14%。这条等价性就是约定的证据。
            # 影响面:84.4% 的位置目标从"到下一簇"变成 0,所以时间头必须重训。
            _nx = np.zeros(L, dtype=np.float64)
            _nx[:-1] = np.maximum(0.0, tmin[1:] - tmin[:-1])
            dtb = np.searchsorted(self._dt_edges, _nx, side="right").astype(np.int64)
            dtb[-1] = seg[-1, C_DT]        # 最后一格没有"下一个",保留原值(它 carry 生存信息)
            if getattr(self, "gate", False):
                # --- 第 45 类 = STOP。三态 gate 的联合 NLL 与"44 桶 + 1 个 stop logit"的
                #     45 类 flat softmax 【代数等价】(证明见 architecture.loss_transition),
                #     所以这里只要把末格目标标成 n_dt_buckets 就够了,不必另开一路二分类。
                #     等价性还顺带保证了"分母统一"这条:flat CE 的 reduction='mean' 除的就是
                #     M_all,而分层各自取 mean 会把 stop 样本悄悄放大 ~217 倍(0.46% -> 1/3)。
                # ⚠️ EOS 真的被删掉了、且末格属于本次段,才能标 STOP。
                #    否则这一格没有"住院在此结束"的语义,不监督。
                dtb = dtb.copy()
                dtb[-1] = int(self.n_dt_buckets) if (_eos_cut and fg[-1] == 1) else -100
                # gate 的目标【全部是观测到的】:内部每一格都看得见下一个 token 的时刻,
                # 末格的"住院结束"也是观测事件。所以删失机制在这一臂整个不参与。
                #
                # 这不是"少到可以忽略",是【结构上不存在被删失的转移】。实测依据:
                #   · 帧里的 cens 标的是【终末簇那一行】,而 gate 的目标是【到下一个 token
                #     的转移】—— 两者不是一回事。
                #   · 删掉 dx(ord 14)和 EOS(ord 15)之后,扫 3000 条住院 / 1,009,096 个
                #     非末位 transition 位置,只剩 35 个带非零 cens,而这 35 个
                #     【100.00% 都是 gap==0 的簇内 SAME 转移】(ED 离院那一簇的同刻生命体征),
                #     它们的下一个 token 就在眼前,完全观测。gap!=0 的一个都没有。
                # 所以不变量是:【受监督位置里,带非零 cens 的必定不是 ADVANCE】。
                # one_stay 末尾按这条不变量计数,train.py 开跑前断言 —— 这是个可证伪的判据,
                # 不是"数量少所以放过"的阈值。
                _cens_orig = cens.copy()
                cens = np.zeros(L, dtype=np.int64)

        dt_inject = np.zeros(L, dtype=np.float32)
        dt_inject[1:] = np.maximum(0, tmin[1:] - tmin[:-1]).astype(np.float32)

        # --- CE 目标:只看 fg_mask
        #     落进本次住院段(fg_mask==1)就是目标,前史是提示不考。
        #
        # ⚠️ 2026-08-03 去掉了"再和词表 ignore_loss 做与运算"那一步。三条理由:
        #   ① plan 定的就是"本次住院段全前景,词表全开,【不按 token 类型分】",而且
        #      明确警告过按类型划分正是教出"答案永远是诊断"的原因。
        #   ② 词表那一列对测量来说本来就不是权威。build_mvp_final_vocab.py:8 原文:
        #      "item 模态默认 ignore_loss=1(背景)…真正前景/背景由训练 config 定"。
        #      后来 rebuild_mvp_vocab_v3 把一批化验显式翻成 0,V8 新加的 14 项和 V15
        #      新加的尿检 10 项没人翻,一直挂着默认 1 —— 那 24 个整项不训练的化验
        #      (ALT/AST/ALP/钙/氯/镁/磷/血常规分类/MCV/RDW/尿常规)是词表建设历史的
        #      意外,不是临床判断。
        #   ③ 实测后果:本次住院段 20.2% 的 token 从没被要求预测过,自由生成时那些
        #      位置只能瞎填(生成里 MICRO/VASO 占比 0.0%),自回归链被打断。
        #
        # 医生的动作(VASO/PROC/DIURETIC)、STATUS、EDDX 现在是【在建帧时整类删掉行】,
        # 不再靠这个开关屏蔽 —— 见 build_frame_stay_v9.py 的 DROP_NS。
        tgt = np.full(L, -100, dtype=np.int64)
        if L > 1:
            ok = fg[1:] == 1
            if self.use_ignore_loss:
                ok = ok & ~self.ignore_tok[tok[1:]]
            tgt[:-1] = np.where(ok, tok[1:], -100)
            # ⚠️ 截断保头保尾之后,表头最后一格的"下一个 token"其实是【删掉一大段之后】的
            #    那一格 —— 中间的真实事件全没了。让它去预测那一格是伪标签,而且是跨越
            #    任意长空洞的一次跳转。实测 test 里 230 条住院受影响。屏蔽掉。
            if nh and len(seg) > 0:
                tgt[nh - 1] = -100

        # --- 时间损失的掩码
        # 位置 i 的 dt 预测的是"从 i 所在簇到下一簇"的间隔,所以要看【下一簇】是不是前景。
        # 最后一簇没有下一簇,它carry的是生存信息(cens),要留。
        if self.dt_loss_all:
            dtm = np.ones(L, dtype=np.int64)
            # ⚠️ 截断守护在这一支也要有。表头那一簇的 dt 标签是原序列的"到第一次前史多久",
            #    拼上尾巴之后已经失效 —— else 分支末尾那个 dtm[:nh]=0 就是干这个的,
            #    早先只写在了那边。--dt_loss_all 是消融开关(默认关),但漏了就是错标签。
            if nh:
                dtm[:nh] = 0
        else:
            chg = np.flatnonzero(tmin[1:] != tmin[:-1]) + 1
            cid = np.zeros(L, dtype=np.int64)
            cid[chg] = 1
            cid = np.cumsum(cid)
            nc = int(cid[-1]) + 1
            # 下一簇【有没有任何一行】是前景。
            # ⚠️ 不能只看下一簇的第一行。段标记 SEC_ED 的 fg 是 0,而它按 ord_key 恰好排在
            #    "入院锚点那一簇"的第一位 —— 只看首行的话,前史最后一簇的时间监督会被
            #    整个吃掉,而那一格的 dt 目标正是【再入院间隔】,是白拿的信号。
            any_fg = np.bincount(cid, weights=(fg == 1).astype(np.float64),
                                 minlength=nc) > 0
            nxt = np.minimum(cid + 1, nc - 1)
            # 最后一簇没有下一簇,它 carry 的是生存信息(cens),要留
            ok = (cid + 1 >= nc) | any_fg[nxt]
            dtm = cf * ok.astype(np.int64)
            if getattr(self, "dt_next_token", False):
                # ⚠️ 新语义下目标是"到【下一个 token】的间隔",所以掩码判据也要换成
                #    "下一个 token 是不是前景",和 CE 掩码一致 —— 不能再用 cf(簇首)
                #    去挑位置,那是旧语义(一簇只训一次)的产物。簇内每一格都要训,
                #    因为生成时每一格都会用 dt 推进时钟。
                dtm = np.zeros(L, dtype=np.int64)
                dtm[:-1] = (fg[1:] == 1).astype(np.int64)
                dtm[-1] = 1                      # 最后一格 carry 生存信息(cens)
                # ⚠️ 截断接缝的 dt 目标也是伪的,和 CE 目标一样要屏蔽。
                #    保头保尾拼接后,表头最后一格的"下一个 token"隔着被删掉的一整段 ——
                #    实测那 5 个位置的间隔是 7,794 到 3,851,205 分钟(7 年)。
                #    不屏蔽的话时间头会学到"住院中途会跳七年"。
                if nh:
                    dtm[nh - 1] = 0
                # --- 只训正间隔(--dt_positive_only)。把【真值 Δt = 0】的位置从时间损失里去掉。
                #     动机:实测 84.65% 的段内转移是簇内(Δt=0),44 类 softmax 的绝大部分容量
                #     花在回答"下一个 token 是不是同一时刻"上,而那是个和"隔多久"性质完全
                #     不同的问题。后果:总准确率 91.54% 但【非零间隔】只有 50.2%。
                #     这个开关用来测:去掉不平衡之后,非零准确率能不能抬起来。
                #       抬起来 -> 不平衡确实在拖累,hurdle 值得做
                #       没抬   -> 85/15 不是瓶颈,hurdle 可以砍掉
                #     ⚠️ 这个臂【不能】用来做自由生成:屏蔽之后模型不知道什么时候该停在同一簇,
                #        生成时时钟会每一格都推进。它只用来测时间头的学习能力。
                if getattr(self, "dt_positive_only", False):
                    _z = np.zeros(L, dtype=bool)
                    _z[:-1] = (tmin[1:] == tmin[:-1])      # 下一个 token 同时刻 -> 真值 0
                    dtm[_z] = 0
            # 截断拼接处:表头那一簇的 dt 标签还是原序列的"到第一次前史多久",拼上尾巴之后
            # 已经失效。那一簇直接不做时间监督(只影响 >T 的 0.84%,一条一格)。
            if nh:
                dtm[:nh] = 0

        # --- head 4(池化主诊断头)要的两样:主诊断【在裁剪后序列里】的位置,和它的 token id
        # ⚠️ 位置必须在【打乱 + 截断之后】现算,不能用索引里的行号 —— 簇内打乱会移动它,
        #    保头保尾截断会整体平移。算错就等于把池化范围切在别处,泄漏防线失效。
        # ⚠️ ORD_CUR_PRIMARY 的权威出处是 build_frame_stay_v9.py 的
        #    ORD_PRIMARY(10) + ORD_SEG_CUR(4)。这里不只是抄常量,下面还【对着真实产物
        #    断言】token 必须等于索引里的 primary_token —— 哪天 ord 重新编号(2026-07-30
        #    加表头时就整体重编过一次,而 loader 顶上那张表当时漏改了),这条会立刻响。
        dx_pos, dx_tok = -1, -1
        if _dx_cut is not None:
            # 诊断已经从流里删掉了,ORD_CUR_PRIMARY 搜不到 —— 用删之前记下的位置和 token。
            dx_pos, dx_tok = _dx_cut
            if "primary_token" in self.idx:
                assert dx_tok == int(self.idx["primary_token"][i]), \
                    "删掉的那一格 token %d 和索引里的 primary_token %d 对不上" \
                    % (dx_tok, int(self.idx["primary_token"][i]))
            if dx_pos == 0:
                dx_pos, dx_tok = -1, -1
            elif getattr(self, "gate", False) and _eos_cut:
                # gate 臂把 dx 和 EOS 【都】删了 -> 剩下的整段全是观测,池化范围就是 [0, L)。
                # ⚠️ 不能沿用 _dx_cut[0](那是"dx 原来在哪")。实测 399/400 条里 dx 恰在
                #    倒数第二格,于是 _dx_cut[0] 正好等于删完后的 L;但有 1/400 不是,
                #    照抄会把 dx 之后的真实事件排除在池化之外 —— 少喂证据,静默不报。
                dx_pos = L
        p = np.flatnonzero(seg[:, C_ORD] == ORD_CUR_PRIMARY)
        if _dx_cut is not None:
            assert len(p) == 0, "开了 dx_not_in_stream 却还能搜到本次主诊断"
        elif len(p):
            assert len(p) == 1, "一条住院不该有多个本次主诊断,拿到 %d 个(i=%d)" % (len(p), i)
            dx_pos = int(p[0])
            dx_tok = int(tok[dx_pos])
            # 真实的 stay_index.npz 一定有 primary_token(eval_stay_primary 就在用它);
            # 合成测试的 fixture 可能没有,那种情况跳过 —— 但真实帧上这条【必须】生效,
            # 它是 ORD_CUR_PRIMARY 唯一的守卫。
            if "primary_token" in self.idx:
                pt = int(self.idx["primary_token"][i])
                assert dx_tok == pt, \
                    "ord==%d 那一格的 token 是 %d,索引里的 primary_token 是 %d —— ord 编号变了" \
                    % (ORD_CUR_PRIMARY, dx_tok, pt)
            # 池化范围是 [0, dx_pos)。为 0 就没东西可池化,当作"这条没有"处理。
            if dx_pos == 0:
                dx_pos, dx_tok = -1, -1
        # 主诊断有没有在【前面】出现过(= 前史里已经有这个诊断)。
        # 实测 17.0% 的样本是这样,诊断头学"复读前史"就能答对 —— 训练侧要能给它降权,
        # 评测侧 eval_stay_primary 已经有"新诊断 / 前史里有的"分层。
        dx_seen = 0
        if dx_pos > 0 and dx_tok >= 0:
            dx_seen = int((tok[:dx_pos] == dx_tok).any())
        # --- gate 臂:删失不变量的审计。gate 把删失机制整个拿掉了,前提是目标全是观测到的。
        #     判据不是"非零 cens 的个数够小",而是【带非零 cens 的受监督位置里不能有 ADVANCE】:
        #       · SAME(目标 0)  下一个 token 同刻,就在眼前 -> 观测
        #       · STOP(目标 n_dt)住院结束本身就是观测事件   -> 观测
        #       · ADVANCE(1..n_dt-1)才是"隔多久"这个会被删失的量 -> 出现即违反前提
        #     gate_cens_bad 只要非零,train.py 就当场拒绝开跑。
        if getattr(self, "gate", False) and _cens_orig is not None:
            _sup = (dtm == 1) & (dtb >= 0)
            _nz = _sup & (_cens_orig != 0)
            self.gate_cens_hit += int(_nz.sum())
            self.gate_cens_bad += int((_nz & (dtb >= 1) & (dtb < self.n_dt_buckets)).sum())
            self.gate_cens_sup += int(_sup.sum())
        return tok, dt_inject, tgt, dtb, cens, dtm, tmin, dx_pos, dx_tok, dx_seen

    # ------------------------------------------------------------------ 一个 batch
    def _draw_bucket(self):
        # 用 bkt_rng(所有 rank 同一个种子)-> 每步全卡同桶,消掉最慢 rank 拖累
        j = int(np.searchsorted(self.bkt_cdf, self.bkt_rng.random()))
        return self.buckets[min(j, len(self.buckets) - 1)]

    def get_batch(self, batch_size=None):
        T, rows, cdf, _, bs = self._draw_bucket()
        # `batch_size or bs` 会把显式的 0 吞成默认值;而且外面传进来的 bs 绕过了构造时的
        # min(bs, len(rows)) 钳位(get_batch(64) 在 T=4096 桶上会开 64x4096 而不是预算算出的 2)。
        if batch_size is not None:
            assert batch_size > 0, "batch_size 要么不传,要么 > 0,拿到 %r" % batch_size
            bs = min(int(batch_size), len(rows))
        # searchsorted 可能返回 len(rows):rng.random() 取自 [0,1),而 cdf[-1] 在
        # sample_by="patient" 下不是精确的 1.0(实测 T=128 差 -5.9e-13)。概率 ~1e-13,
        # 但上面 _draw_bucket 已经做了同样的钳位,这里不做就是不对称的疏漏。
        pick = rows[np.minimum(np.searchsorted(cdf, self.rng.random(bs)), len(rows) - 1)]

        input_ids = np.full((bs, T), self.pad_id, dtype=np.int64)
        dt_inject = np.zeros((bs, T), dtype=np.float32)
        tgt_token = np.full((bs, T), -100, dtype=np.int64)
        tgt_dtbkt = np.full((bs, T), -100, dtype=np.int64)
        cens = np.zeros((bs, T), dtype=np.int64)
        dt_loss_m = np.zeros((bs, T), dtype=np.int64)
        pad_mask = np.zeros((bs, T), dtype=np.int64)
        dx_pos = np.full(bs, -1, dtype=np.int64)
        dx_tok = np.full(bs, -1, dtype=np.int64)
        dx_seen = np.zeros(bs, dtype=np.int64)      # 1 = 主诊断在前史里出现过
        for k, i in enumerate(pick):
            tok, dti, tg, dtb, cn, dtm, _, dxp, dxt, dxs = self.one_stay(int(i), T)
            dx_pos[k], dx_tok[k], dx_seen[k] = dxp, dxt, dxs
            L = len(tok)
            input_ids[k, :L] = tok
            dt_inject[k, :L] = dti
            tgt_token[k, :L] = tg
            tgt_dtbkt[k, :L] = dtb
            cens[k, :L] = cn
            dt_loss_m[k, :L] = dtm
            pad_mask[k, :L] = 1
        return self._to_torch(dict(
            input_ids=input_ids, dt_inject=dt_inject, tgt_token=tgt_token,
            tgt_dtbkt=tgt_dtbkt, cens=cens, dt_loss_m=dt_loss_m, pad_mask=pad_mask,
            dx_pos=dx_pos, dx_tok=dx_tok, dx_seen=dx_seen,
            stay_uid=self.idx["stay_uid"][pick].astype(np.int64)))

    def _to_torch(self, d):
        import torch
        out = {}
        for k, v in d.items():
            t = torch.from_numpy(np.ascontiguousarray(v))
            out[k] = t.to(self.device, non_blocking=True) if self.device != "cpu" else t
        return out


if __name__ == "__main__":
    import sys
    from ehr_world.config import STAY_DIR
    FP = os.environ.get("EHR_WORLD_STAY", STAY_DIR)
    dl = StayLoader(os.path.join(FP, "frame_stay.npy"), os.path.join(FP, "stay_index.npz"),
                    split="train", sample_by=sys.argv[1] if len(sys.argv) > 1 else "stay")
    print("train stay %d | dt 桶 %d | 采样 %s" % (len(dl), dl.n_dt_buckets, dl.sample_by))
    rep = dl.bucket_report()
    wtot = sum(r["share"] for r in rep)
    print("\n%-6s %9s %9s %10s %5s %10s %8s" %
          ("T", "条数", "该占样本", "选桶概率", "bs", "平均长度", "pad"))
    for r in rep:
        print("%-6d %9d %8.2f%% %9.2f%% %5d %10.1f %7.1f%%"
              % (r["T"], r["n"], 100 * r["share"] / wtot, 100 * r["p_step"],
                 r["bs"], r["mean_len"], 100 * r["pad"]))
    # 校验无偏:每步来自各桶的期望样本数占比,应该等于该桶的权重占比
    smp = np.array([r["p_step"] * r["bs"] for r in rep])
    print("\n无偏校验(每步各桶期望样本占比 vs 该桶权重占比):")
    for r, s in zip(rep, smp / smp.sum()):
        print("   T=%-5d %6.2f%% vs %6.2f%%   偏差 %+.3f pp"
              % (r["T"], 100 * s, 100 * r["share"] / wtot, 100 * (s - r["share"] / wtot)))
    eff = sum(r["p_step"] * r["bs"] * r["mean_len"] for r in rep)
    tot = sum(r["p_step"] * r["bs"] * r["T"] for r in rep)
    nsmp = smp.sum()
    print("\n期望:每步 %.0f 个有效 token / %.0f 个张量位置 -> 利用率 %.1f%%"
          % (eff, tot, 100 * eff / tot))
    print("   (对比 bs=1 + 固定 block 4096:利用率 7.1%%)")
    print("   期望每步样本数 %.1f -> 一个 epoch 约 %d 步(bs=1 要 %d 步)"
          % (nsmp, int(len(dl) / nsmp), len(dl)))
    b = dl.get_batch()
    print("\n一个 batch:")
    for k, v in b.items():
        print("   %-11s %s %s" % (k, tuple(v.shape), v.dtype))
