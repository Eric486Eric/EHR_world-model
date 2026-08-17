#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ehr_qwen_model.py -- EHR world model architecture (Qwen3.5 GatedDeltaNet + continuous time; lm+dt heads, optional dx).

STANDALONE, self-contained architecture spec. Consolidates what used to live in model_qwen35.py
(model body) and train_qwen35.py (build_full / pretrained-body loader) into ONE file, with every
default set to the structure DETERMINED on the 5000-patient pilot (15-axis ablation). Reading this
file top-to-bottom is reading the finalized design + the evidence behind each choice.

================================================================================================
FINALIZED STRUCTURE (the pilot's deliverable -- carry verbatim to full data)
================================================================================================
  backbone       : pretrained Qwen3.5-4B GatedDeltaNet body (32 layers = 24 GDN + 8 full-attn,
                   1-in-4 via config.full_attention_interval=4; vision tower dropped)
  embeddings     : semantic init from the v9 vocab (embed_init_<size>.pt), copied into lm_head (NOT weight-tied)
  Δt injection   : native  -- learned Qwen gate, NO clock into the gate. log1p is REDUNDANT with RoPE-on-time
                   (matched-pair dt-NLL t=-0.10); log1p/clamped kept as --dt_form options. [READ side: GDN gate]
  heads          : lm + dt (dx is OPTIONAL, default OFF via USE_DX -- no measured benefit, +4.2M params)
  A_log init     : none    -- keep pretrained A_log (the "coherent" re-init had ZERO benefit)
  position enc   : RoPE-on-time -- the 8 attention layers rotate by wall-clock minutes, not index
  rope_theta_t   : 1e8     -- FLAT axis (1e7/1e9 tie within noise); 1e8 is just a safe default
  head dims      : lm (n_vocab, CE) | dt (44 buckets, censored survival NLL) | dx (1735 PHECODE, BCE) -- dx OFF by default
  dt buckets     : 44      -- tied with 64 on token-CE & PIT; 44 chosen for clinical readability
  dt loss mask   : cluster-first only (D2) -- 85% of transitions are Δt=0; masking them is correct
  concurrency    : D8 within-timestamp shuffle each epoch (order-agnostic autoregressive)

RECOMMENDED TRAINING CONFIG (data/optim, not baked into the module -- set at the trainer):
  lambda_dt ~ 0.25 (LOWER than 0.5: token-CE improves monotonically as lambda_dt drops, dt unharmed)
  lambda_dx = 0.5  (insensitive -- any value in 0.25..1.0 is equivalent)
  block >= 4096 (2048 is worse; 8192's long-context benefit only shows at full-data scale)
  minute time resolution (hour aggregation costs +0.23 token-CE -- loses within-hour order)

DELIBERATELY OPEN (decided at full-data scale, NOT here):
  model_size -- 0.8/2/4B all within 0.02 token-CE on 11.6M pilot tokens (data-saturated ~1B); the
                saturation ceiling MOVES with data volume, so size is swept at full scale. 9B has an
                un-debugged first-step hang that must be fixed before the full-data phase.

FULL-DATA MIGRATION: only n_vocab changes (2065 pilot -> ~3395 full-cohort) plus a size sweep. The
structural decisions above transfer unchanged. Rebuild embed_init_<size>.pt on the final vocab.

================================================================================================
Time enters TWICE (different Δt -- do NOT conflate):
  READ  side: real Δt (minutes since previous event) -> RoPE-on-time (the 8 attention layers).
              The GDN decay gate is NATIVE by default and ignores Δt (dt_form=log1p re-enables gate
              injection, but it is redundant with RoPE -- see the injection block below).
  WRITE side: dt_head predicts the bucket of the gap to the NEXT cluster          (dt_head + loss)

Censored survival NLL (MIMIC does not follow patients to death -> most last-gaps are censored):
  exact    (cens 0): -log softmax(dt_logits)[true_bucket]
  interval (cens 1): -log sum_{b>=true_bucket} p     (out-of-hospital death, day precision)
  right    (cens 2): -log sum_{b>=true_bucket} p     (lost to follow-up -- a lower bound only)
================================================================================================
"""
import glob, math, os, types
import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5GatedDeltaNet, apply_mask_to_padding_states)

# --------------------------------------------------------------------------- paths & defaults from config
# Host paths are environment-configurable; see ehr_world.config.
from ehr_world.config import (MODELS_DIR, EMB_DIR, N_DX, USE_DX, TAU_MINUTES,
                              DT_UNIT, DT_FORM, ALOG_INIT, ROPE_ON_T,
                              ROPE_THETA_T)
from ehr_world.config import N_VOCAB as N_VOCAB_PILOT
from ehr_world.config import N_DT_BUCKETS
CLAMP_MAX = None            # set by inject_dt() for the clamped_linear arm only


# ============================================================ Δt injection into GatedDeltaNet (READ side)
# The patched GDN forward is byte-for-byte the transformers qwen3_5 forward (verified against
# modeling_qwen3_5.py forward 441-563, gate line 522, tail out_proj) with ONE inserted block: the Δt
# modulation of the decay gate g. Everything else -- conv1d cache path, qk-l2norm kernel, chunk/recurrent
# delta rule, z-gated norm -- is untouched so the pretrained GDN weights stay valid.
def _patched_gdn_forward(self, hidden_states, cache_params=None, attention_mask=None, **kwargs):
    hidden_states = apply_mask_to_padding_states(hidden_states, attention_mask)
    batch_size, seq_len, _ = hidden_states.shape
    use_precomputed_states = cache_params is not None and cache_params.has_previous_state(self.layer_idx)
    recurrent_state = conv_state = None
    if use_precomputed_states:
        conv_state = cache_params.layers[self.layer_idx].conv_states
        recurrent_state = cache_params.layers[self.layer_idx].recurrent_states
    mixed_qkv = self.in_proj_qkv(hidden_states).transpose(1, 2)
    z = self.in_proj_z(hidden_states).reshape(batch_size, seq_len, -1, self.head_v_dim)
    b = self.in_proj_b(hidden_states)
    a = self.in_proj_a(hidden_states)
    if use_precomputed_states and seq_len == 1:
        mixed_qkv = self.causal_conv1d_update(mixed_qkv, conv_state,
            self.conv1d.weight.squeeze(1), self.conv1d.bias, self.activation)
    else:
        if use_precomputed_states:
            mixed_qkv = torch.cat([conv_state, mixed_qkv], dim=-1)
        if cache_params is not None:
            new_conv_state = F.pad(mixed_qkv, (self.conv_kernel_size - mixed_qkv.shape[-1], 0))
            cache_params.update_conv_state(new_conv_state, self.layer_idx)
        if self.causal_conv1d_fn is not None:
            mixed_qkv = self.causal_conv1d_fn(x=mixed_qkv, weight=self.conv1d.weight.squeeze(1),
                bias=self.conv1d.bias, activation=self.activation, seq_idx=kwargs.get("seq_idx"))
        else:
            mixed_qkv = F.silu(self.conv1d(mixed_qkv)[:, :, : mixed_qkv.shape[-1]])
        if use_precomputed_states:
            mixed_qkv = mixed_qkv[:, :, -seq_len:]
    mixed_qkv = mixed_qkv.transpose(1, 2)
    query, key, value = torch.split(mixed_qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
    query = query.reshape(batch_size, seq_len, -1, self.head_k_dim)
    key = key.reshape(batch_size, seq_len, -1, self.head_k_dim)
    value = value.reshape(batch_size, seq_len, -1, self.head_v_dim)
    beta = b.sigmoid()
    g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)     # (B,T,num_v_heads) learned gate

    # === Δt INJECTION (READ side). form baked at inject_dt(); FINALIZED = native (log1p redundant w/ RoPE) ==
    #   log1p          : g *= log1p(Δt/U)/log(1+TAU). Power-law forgetting; sane over 7 orders of Δt.
    #                    (Breaks the ZOH semigroup -- paper says "power-law forgetting", not ZOH.)
    #                    U = DT_UNIT (minutes per unit) is log1p's KNEE: gaps well below U are all mapped
    #                    to ~no decay, so U sets the finest timescale the gate can still tell apart.
    #                    U=1 minute (default, reproduces the original formula bit-for-bit), 60 hour, 1440 day.
    #                    NOTE the denominator log(1+TAU) is a constant -> exactly absorbable by A_log; U is
    #                    NOT (it reshapes the response), which is why U is the axis worth ablating.
    #   clamped_linear : g *= clamp(Δt/TAU, max=CLAMP_MAX). Linear -> recovers ZOH Abar=exp(A·Δt).
    #   native         : g = the LEARNED Qwen gate (no clock). Ablation control (NOT g=0).
    #   zero           : g = 0. No forgetting. Deliberate ablation arm.
    dt = getattr(self, "_dt", None)
    if dt is None:
        dt = kwargs.get("dt", None)
    form = getattr(self, "_dt_form", DT_FORM)
    if form != "native" and dt is not None:
        dt = dt.to(g.dtype)
        if dt.dim() == 2:
            dt = dt.unsqueeze(-1)                                            # (B,T,1) bcast over heads
        if form == "log1p":
            # per-module, NOT the process global: two arms with different dt_unit must be able to
            # coexist in one process (a multi-arm eval harness would otherwise have the LAST
            # inject_dt silently rewrite the FIRST model's gate). Same reason _dt_form is per-module.
            u = getattr(self, "_dt_unit", DT_UNIT)
            g = g * torch.log1p(dt / u) / math.log(1.0 + TAU_MINUTES)
        elif form == "clamped_linear":
            g = g * torch.clamp(dt / TAU_MINUTES, max=CLAMP_MAX)
        elif form == "zero":
            g = g * 0.0
    # ============================================================================================

    if self.num_v_heads // self.num_k_heads > 1:
        query = query.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)
        key = key.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)
    if use_precomputed_states and seq_len == 1:
        core_attn_out, last_recurrent_state = self.recurrent_gated_delta_rule(
            query, key, value, g=g, beta=beta, initial_state=recurrent_state,
            output_final_state=cache_params is not None, use_qk_l2norm_in_kernel=True)
    else:
        core_attn_out, last_recurrent_state = self.chunk_gated_delta_rule(
            query, key, value, g=g, beta=beta,
            initial_state=recurrent_state if use_precomputed_states else None,
            output_final_state=cache_params is not None, use_qk_l2norm_in_kernel=True,
            cu_seqlens=kwargs.get("cu_seq_lens_q"))
    if cache_params is not None:
        cache_params.update_recurrent_state(last_recurrent_state, self.layer_idx)
    core_attn_out = core_attn_out.reshape(-1, self.head_v_dim)
    z = z.reshape(-1, self.head_v_dim)
    core_attn_out = self.norm(core_attn_out, z).reshape(batch_size, seq_len, -1)
    return self.out_proj(core_attn_out)


def inject_dt(model, tau_minutes=TAU_MINUTES, dt_form=DT_FORM, alog_init=ALOG_INIT, clamp_max=None,
              dt_unit=DT_UNIT):
    """Patch every GDN layer with the Δt-aware forward + (optionally) re-init A_log.
      dt_form  {log1p, clamped_linear, native, zero}
      dt_unit  minutes per Δt unit inside log1p (1=minute, 60=hour, 1440=day). 1.0 == the original formula.
      alog_init{none, coherent, wide}:
        none     -- keep pretrained/random A_log (FINALIZED: coherent's re-init gave zero gain).
        coherent -- half-lives ~1 min .. ~decade UNDER the log1p transform (ablation arm).
        wide     -- old 7-orders log-uniform, rate 1/10yr .. 1 (ablation arm).
    Returns the number of GDN layers patched."""
    global TAU_MINUTES, CLAMP_MAX, DT_UNIT
    TAU_MINUTES = tau_minutes
    DT_UNIT = float(dt_unit)
    TAIL_MIN = 10 * 365 * 24 * 60                                    # 10 yr in minutes (the Δt tail)
    # clamp for clamped_linear: match log1p's g-band ceiling at the tail so the two forms are comparable
    CLAMP_MAX = clamp_max if clamp_max is not None else math.log1p(TAIL_MIN) / math.log(1.0 + tau_minutes)
    n = 0
    for mod in model.modules():
        if isinstance(mod, Qwen3_5GatedDeltaNet):
            mod.forward = types.MethodType(_patched_gdn_forward, mod)
            mod._dt_form = dt_form
            mod._dt_unit = float(dt_unit)
            if alog_init in ("coherent", "wide"):
                V = mod.A_log.numel()
                if alog_init == "coherent":
                    lo = math.log(2) * math.log(1.0 + tau_minutes) / math.log1p(TAIL_MIN)   # ~decade half-life
                    hi = math.log(2) * math.log(1.0 + tau_minutes) / math.log1p(1.0)         # ~1 min half-life
                else:  # wide
                    lo, hi = 1.0 / TAIL_MIN, 1.0
                rates = torch.logspace(math.log10(lo), math.log10(hi), V)
                with torch.no_grad():
                    mod.A_log.copy_(rates.log().to(mod.A_log.dtype))
            n += 1
    return n


def set_dt(model, dt):
    """Stash dt (B,T minutes) on every GDN module -- checkpoint/compile-safe. Call before forward()."""
    for mod in model.modules():
        if isinstance(mod, Qwen3_5GatedDeltaNet):
            mod._dt = dt


# ============================================================ Δt decode (SINGLE SOURCE OF TRUTH)
# 自由生成时"下一件事多久以后发生"是怎么从 dt 头读出来的。这三个函数是【唯一出处】——
# generate() / eval/fulltraj.py / eval/eval_icd.py 都调这里,不许再各抄一份。
# 抄三份的代价已经付过:generate() 里那份一直是采样,而另外两份早就改成了中位数,
# 于是 eval/metrics.py 和 eval/bleu.py(它们调 generate)的时间数字一直是错的。
def pad_dt_edges(dt_edges):
    """把 N-1 条桶边补成 N+1 个端点,好让每个桶都有左右界。"""
    return [0.0] + list(dt_edges) + [dt_edges[-1] * 2]


def repr_dt(padded_edges, b):
    """桶 b 的代表 Δt(分钟)= 左右边界的几何中点。

    ⚠️ 桶 0 例外,直接返回 0。
       它的区间是 [0, 1) 分,而内容【压倒性地是恰好 0】—— 实测段内 84.69% 的相邻 token
       间隔就是 0(同一个 timestamp 簇内的多条记录)。经验中位数 = 0。
       几何中点公式对"质量全压在左端点"的桶不适用:原来靠 max(0, 1e-3) 兜底,
       得到 sqrt(1e-3 × 1) = 0.031623 分。
       后果不是数值大小(209 个 token 里累计漂 5.6 分钟),而是【语义错】:
       同一个 timestamp 簇里的 token 被解码成不同时刻,而簇的定义就是同时刻。
       另外它让"零间隔个数"这个诊断量恒为 0 —— 看着像模型从不生成簇内 token。
    """
    if padded_edges[b] <= 0.0:
        return 0.0
    return math.sqrt(max(padded_edges[b], 1e-3) *
                     max(padded_edges[min(b + 1, len(padded_edges) - 1)], 1e-3))


def decode_dt(probs, padded_edges, mode="median", reprs=None, *,
              generator=None, return_bucket=False):
    """从 dt 头的概率分布解出一个 Δt(分钟)。probs 是 CPU 上的 1-D 概率向量。

    ⚠️ 默认必须是 median。44 个桶里有 7 个是【年】级别的(桶 37 = 447 天 … 桶 43 ≈ 14 年),
       采样只要中几次时间就爆,期望也被这条尾巴的巨大 repr 拖着走。中位数(CDF>=0.5 的
       第一个桶)对尾部免疫。内容照样采样,只有时钟用稳健点估计。
    """
    if mode == "expected":
        # float64:median / sample 走的是 math.sqrt(float64),这里若用 float32 的 reprs
        # 会在末位差 1e-7,退化分布下三种读法就对不上了。
        # ⚠️ 传进来的 reprs 必须【本身】是 float64。之前只写了 `.to(float64)`,那是升
        #    已经圆过的数,救不回来 —— 而 generate() 和 fulltraj.rollout 建的正是 float32,
        #    于是这个保证在生产路径上一直是空的,测试却因为传 reprs=None 而一路绿。
        #    这里直接拒绝,让调用方错得响亮。
        if reprs is None:
            reprs = torch.tensor([repr_dt(padded_edges, b) for b in range(len(padded_edges) - 1)],
                                 dtype=torch.float64)
        assert reprs.dtype == torch.float64, \
            "decode_dt(expected) 的 reprs 必须是 float64,拿到 %s" % reprs.dtype
        _v = float((probs.to(torch.float64) * reprs).sum())
        return (_v, None) if return_bucket else _v

    _allowed = {"median", "sample", "mode",
                "conditional_median", "conditional_sample", "conditional_mode"}
    if mode not in _allowed:
        raise ValueError("time_decode 只能是 expected / %s,拿到 %r" %
                         (" / ".join(sorted(_allowed)), mode))
    _work, _offset, _rule = probs, 0, mode
    if mode.startswith("conditional_"):
        # Boundary 决策固定成和 full median 完全相同:p0>=0.5 -> stay in cluster。
        # 只有已经决定 B>0 后，才在 q=P(B|B>0) 内比较 median/sample/mode。
        if float(probs[0]) >= 0.5:
            _b = 0
            _v = float(reprs[_b]) if reprs is not None else repr_dt(padded_edges, _b)
            return (_v, _b) if return_bucket else _v
        _work = probs[1:] / torch.clamp(probs[1:].sum(), min=1e-30)
        _offset = 1
        _rule = mode[len("conditional_"):]
    if _rule == "sample":
        _b = int(torch.multinomial(_work, 1, generator=generator).item()) + _offset
    elif _rule == "mode":
        _b = int(torch.argmax(_work).item()) + _offset
    else:
        _b = int((torch.cumsum(_work, 0) >= 0.5).nonzero()[0].item()) + _offset
    # ⚠️ 有经验代表值就用它。几何中点在两处明确错:
    #      桶 0  区间 [0,1),内容压倒性是恰好 0 -> 几何中点靠 max(0,1e-3) 兜底算出 0.0316
    #      尾桶  开口区间,pad_dt_edges 造了个 dt_edges[-1]*2 的右边界 -> 14.14 年,那个 x2 没依据
    #    另外桶 11 [60,90) 的经验中位是 60(每小时查房),几何中点 73.5,偏 22%。
    _v = float(reprs[_b]) if reprs is not None else repr_dt(padded_edges, _b)
    return (_v, _b) if return_bucket else _v


class AgeEncoding(nn.Module):
    """Delphi's time construction (ported verbatim from Delphi/model.py::AgeEncoding, for the GDN+Delphi-time
    ablation): sinusoidal encoding of AGE-IN-YEARS (age_days/365.25) with a 10000-base freq ladder, then a
    learned linear projection. The result is ADDED to the token embeddings (Delphi has no other positional)."""
    def __init__(self, n_embd):
        super().__init__()
        # ⚠️ 频率梯【在 forward 里现算 fp32】,不 register_buffer。
        #    buffer 会被 build_ehr_qwen 的 `.to(torch.bfloat16)` 一起转掉(nn.Module.to 转 buffer),
        #    而 train.py 后面的 m.float() 升回来的是【已经圆过的数】,精度找不回来。
        #    bf16 大概 3 位有效数字 -> 频率误差 ~0.4%,乘上年龄(最多 ~90 岁)就是 ~0.3 弧度的
        #    相位偏差。这个模块存在的唯一理由是"逐字照搬 Delphi 好做公平头对头",不逐字就没意义了。
        #    现算的代价是 n_embd/2 = 1280 个 exp,可以忽略。
        self.n_embd = n_embd
        self.linear = nn.Linear(n_embd, n_embd, bias=False)

    def _div_term(self, dev):
        return torch.exp(torch.arange(0, self.n_embd, 2, device=dev, dtype=torch.float32)
                         * (-math.log(10000.0) / self.n_embd))

    def forward(self, age):                                     # age: (B,T) in DAYS
        x = age.float().unsqueeze(-1)                           # (B,T,1)
        arg = x / 365.25 * self._div_term(age.device)          # (B,T,n_embd/2)  -- age in years * freqs
        y = torch.zeros(age.shape[0], age.shape[1], self.n_embd, device=age.device, dtype=self.linear.weight.dtype)
        y[..., 0::2] = torch.sin(arg).to(y.dtype)
        y[..., 1::2] = torch.cos(arg).to(y.dtype)
        return self.linear(y)


# ============================================================ the three-head world model

def rope_positions(dt_inject, T=None, device=None):
    """构造 mRoPE 的 position_ids,形状 (4, B, T)。**这是唯一出处,不许再抄第二份。**

    第 0 行 = 连续索引;第 1-3 行 = 从序列开头起算的【累计分钟】(float,旋转嵌入内部
    会转 fp32,不会被 int64 截断)。同一时刻(簇内)的 token 共享位置 -> 注意力对簇内
    并发顺序不敏感,和 D8 shuffle 配套。

    ⚠️ 2026-08-06:代码里曾有【九份】这个构造的拷贝。其中一份(attn_ablation.py)写成了
       `torch.tensor(t_minute).unsqueeze(0)` —— 形状 (1,T) 而不是 (4,B,T),内容是
       帧里的【绝对分钟】而不是【累计 Δt】。整批注意力消融结论因此作废,而且不只是
       显著性:连"哪些 token 是 top-attention"都是在错误位置下算的。
       抄 N 份就会漂 N 份,所以现在只留这一份。
    """
    dt = dt_inject.float()
    if dt.dim() == 1:
        dt = dt.unsqueeze(0)
    B, Tt = dt.shape
    T = Tt if T is None else T
    assert T == Tt, "T=%d 和 dt 的长度 %d 对不上" % (T, Tt)
    dev = device if device is not None else dt.device
    tmin = torch.cumsum(dt, dim=1)                                   # (B,T) 累计分钟
    ar = torch.arange(T, device=dev).float().unsqueeze(0).expand(B, T)
    return torch.stack([ar, tmin, tmin, tmin], dim=0)                # (4,B,T)


# ============================================================ 三态 transition gate
# 旧结构里"停止"是词表里的一个 token(EOS_STAY),和 3434 个临床事件在同一个 softmax 里
# 竞争,而且 622/624 个 EOS 的前驱恰好是主诊断 —— 于是 TF 下 EOS 几乎完美,学到的其实是
# 【看见主诊断 => 下一步 EOS】。诊断被 --dx_not_in_stream 拿走之后这条捷径就断了,
# 自由生成时 P(EOS) 塌到 2e-6。
#
# 新结构把"下一步时间上发生什么"单独参数化成三态:
#     SAME     当前时间簇还没完      -> Δt = 0,继续采事件
#     ADVANCE  簇完了但住院继续      -> 从【正间隔】条件分布采 Δt,继续采事件
#     STOP     簇完了且住院结束      -> 什么都不采,直接终止
# 于是 stop 只和"同刻/推进"两种转移竞争,不再和 3434 个事件竞争。
GATE_SAME, GATE_ADVANCE, GATE_STOP = 0, 1, 2
GATE_NAMES = ("SAME", "ADVANCE", "STOP")


def transition_probs(time_logits, n_dt_buckets):
    """三态 gate 的**唯一出处**。训练日志、损失诊断、generate() 都必须调它。

    ⚠️ 不许再抄第二份。rope_positions 上面那条注释记着代价:同一个构造抄了九份,
       其中一份写错形状,整批注意力消融结论作废。gate 的定义要是训练和推理各写一遍,
       后果是一样的 —— 而且更隐蔽,因为两边单独看都"能跑"。

    time_logits 最后一维是 n_dt_buckets + 1,**它不是 45 个时间桶**:
        [0]              桶 0    —— "下一个 token 还在同一时间簇"
        [1 : n_dt]       正间隔桶
        [n_dt]           stop logit —— 语义是"住院在此结束",不是一个时间桶。
                         物理上和桶共用一个 Linear,但绝不能当桶用(它没有代表分钟数)。

    返回 (p_gate, q_pos)
        p_gate (..., 3)        softmax([z_same, z_advance, z_stop]),下标见 GATE_* 常量
                               z_same = l_0,z_advance = logsumexp(l_{k>0}),z_stop = l_stop
        q_pos  (..., n_dt-1)   softmax(l_{k>0}) —— ADVANCE 条件下的正间隔分布,
                               第 j 项对应【桶 j+1】。
                               ⚠️ q_pos 里【没有桶 0】,所以 gate 说了 ADVANCE 之后
                                  再采样不可能退回 Δt=0。这是语义自洽的硬保证,
                                  不是靠调用方自觉。

    分层读法(和上面的 softmax 是同一组数,只是换个问法):
        P(C=1)     = p_gate[ADVANCE] + p_gate[STOP]              "当前簇完整了吗"
        P(S=1|C=1) = p_gate[STOP] / (p_gate[ADVANCE]+p_gate[STOP])  "完了之后是不是出院"
    """
    n = int(n_dt_buckets)
    assert time_logits.shape[-1] == n + 1, \
        "gate 的时间头应有 %d 列(%d 个桶 + 1 个 stop logit),拿到 %d" \
        % (n + 1, n, time_logits.shape[-1])
    lg = time_logits.float()
    bucket_logits = lg[..., :n]
    stop_logit = lg[..., n]
    z_same = bucket_logits[..., 0]
    z_advance = torch.logsumexp(bucket_logits[..., 1:], dim=-1)
    p_gate = F.softmax(torch.stack([z_same, z_advance, stop_logit], dim=-1), dim=-1)
    q_pos = F.softmax(bucket_logits[..., 1:], dim=-1)
    return p_gate, q_pos


def tf_calibration_audit(tok_logits, tgt, dx_ids, eos_id):
    """teacher-forced 校准审计。**不依赖任何时间解码,只用现有 val forward 的 logits。**

    为什么需要:整体 CE 平(2.5847-2.5906)【不足以】说"LM 校准不受影响" ——
    诊断和 EOS 这类 token 极稀疏(本次住院段里 PHECODE 0.36% / EOS 0.37%),
    局部概率膨胀会被平均掉。而 tied head4 和一致性蒸馏【直接改 lm_head 的诊断行】,
    所以"不受影响"没有结构保证,必须分模态量。

    返回 dict:
      nll_<模态>   分模态 NLL(测量 / 诊断 / EOS 各自)
      p_dx_mass    全词表里落在 PHECODE/EXT 上的概率质量(不是候选集内重归一化的)
      p_eos        P(EOS)
      brier_dx     "下一个 token 是不是诊断"的 Brier 分数
      brier_eos    同上,EOS
    """
    m = tgt >= 0
    if m.sum() == 0:
        return {}
    lg = tok_logits[m].float()
    y = tgt[m]
    lp = F.log_softmax(lg, dim=-1)
    p = lp.exp()
    out = {}
    is_dx = torch.isin(y, dx_ids)
    is_eos = y == eos_id
    is_obs = ~(is_dx | is_eos)
    nll = -lp.gather(1, y.unsqueeze(1)).squeeze(1)
    for nm, msk in (("obs", is_obs), ("dx", is_dx), ("eos", is_eos)):
        out["nll_" + nm] = float(nll[msk].mean()) if msk.any() else float("nan")
        out["n_" + nm] = int(msk.sum())
    # 全词表上的诊断概率质量。⚠️ 和 eval_stay_primary 的 p_true 不是一回事 ——
    # 那个是候选集内【重归一化】后的条件概率,这个是真实的生成概率。
    out["p_dx_mass"] = float(p[:, dx_ids].sum(-1).mean())
    out["p_eos"] = float(p[:, eos_id].mean())
    # Brier:"下一个 token 属于诊断/EOS"这个二元事件的概率预测准不准
    out["brier_dx"] = float(((p[:, dx_ids].sum(-1) - is_dx.float()) ** 2).mean())
    out["brier_eos"] = float(((p[:, eos_id] - is_eos.float()) ** 2).mean())
    return out


class EHRWorldModel(nn.Module):
    """Shared Qwen3.5 GDN hidden state h_t -> lm + dt heads (+ optional dx head, default OFF via use_dx).

    FSDP note: EVERY head is applied INSIDE forward() while the root params are gathered. Applying a head
    after forward returns (the old "dx on demand" path) touches a param that FSDP has resharded -> silently
    corrupt. Keep every head in forward. (When use_dx=False, dx_head is None and its 4th return value is None.)
    """
    def __init__(self, qwen_text_model, n_vocab=N_VOCAB_PILOT, n_dt_buckets=N_DT_BUCKETS, n_dx=N_DX,
                 tau_minutes=TAU_MINUTES, dt_form=DT_FORM, alog_init=ALOG_INIT, rope_on_t=ROPE_ON_T,
                 dt_unit=DT_UNIT, use_dx=USE_DX, delphi_time=False,
                 dx_pool="off", dx_ids=None, dx_residual=False, dx_mask_hist=False, dx_pproj=False,
                 dx_agg="attn", dx_alpha_fix=-1.0, dx_alpha_init=0.0,
                 dx_roll_rho=-1.0, dx_roll_mode="tail", dx_roll_sample=False,
                 dx_cand_query="tied", gate=False,
                 two_view_rho=-1.0, two_view_dt=True, two_view_clamp_bucket=-1,
                 two_view_mode="tail", ban_ids=None):
        super().__init__()
        self.backbone = qwen_text_model                        # Qwen3_5TextModel (vision dropped)
        H = qwen_text_model.config.hidden_size
        self.n_vocab = n_vocab
        self.n_dt_buckets = n_dt_buckets
        self.rope_on_t = rope_on_t
        self.delphi_time = delphi_time                         # ablation: GDN backbone + Delphi's time construction
        self.lm_head = nn.Linear(H, n_vocab, bias=False)       # head 1: next event token (CE)
        # ---------------------------------------------------------------- 三态 transition gate(--gate)
        # 时间头多【一个输出单元】= stop logit。它不是第 45 个时间桶(没有代表分钟数),
        # 语义是"住院在此结束"。三态的分层参数化和 45 列 flat softmax 代数等价,
        # 证明见 loss_transition;读数的唯一出处是模块级的 transition_probs()。
        self.gate = bool(gate)
        _n_dt_out = n_dt_buckets + (1 if self.gate else 0)
        # head 2 (time): OURS = discrete-bucket censored NLL (dt_head). Delphi-time = NO head (rate = logsumexp of
        # lm logits, continuous exponential loss) + an ADDED age embedding, and our Δt-gate/RoPE-on-t are OFF.
        self.dt_head = None if delphi_time else nn.Linear(H, _n_dt_out, bias=False)
        # ---------------------------------------------------------------- 双视图训练(--two_view_rho)
        # ⚠️ 这条轴【故意做成和 gate 正交】。三臂 nd_cont / nd_gate_mp0 / nd_gate_mp50
        #    必须每步都做两趟前向、loss 取平均,否则 nd_cont 只有一半的 forward 算力,
        #    它就只能叫 step-matched continuation,不能叫算力匹配基线。
        #      ρ < 0   关闭(单趟,老行为)
        #      ρ = 0   两趟,第二趟【一个 token 都不换】—— 算力匹配对照
        #      ρ > 0   两趟,第二趟按 ρ 腐蚀 token(可选连时钟一起)
        #    总损失一律 L = (L_view1 + L_view2)/2,【不是】相加 —— 相加会让梯度尺度
        #    和单趟基线差一倍,那样比的就不只是腐蚀这一件事。
        self.two_view_rho = float(two_view_rho)
        self.two_view_dt = bool(two_view_dt)          # 第二趟是否连时钟一起腐蚀
        self.two_view_clamp_bucket = int(two_view_clamp_bucket)
        self.two_view_mode = two_view_mode            # "tail"(贴近部署) | "random"
        # 事件采样/腐蚀时要禁掉的 token(gate 臂:主诊断候选 + EOS)。非持久 buffer。
        _b = torch.as_tensor(sorted(set(int(x) for x in (ban_ids or []))), dtype=torch.long)
        self.register_buffer("ban_ids_buf", _b, persistent=False)
        # 桶 -> 代表分钟数。第二趟腐蚀时钟时,把"模型自己预测的桶"换算成 Δt 喂回去。
        # 非持久 buffer:不进 checkpoint,热启动旧 ckpt 时不会打架。
        self.register_buffer("dt_reprs_buf", torch.zeros(n_dt_buckets), persistent=False)
        # ⚠️⚠️ 这两个 buffer 的 dtype 【绝对不能】被 FSDP 转掉:
        #      ban_ids_buf 是 token id(int64),转成 bf16 就是静默地禁错 token;
        #      dt_reprs_buf 里有 3196 / 123456 这种量级,bf16 只有 ~3 位十进制有效数字。
        #      现在是安全的,依据是 torch/distributed/fsdp/_runtime_utils.py 里那行:
        #          if not torch.is_floating_point(buffer) or buffer_dtype is None:
        #              buffer.data = buffer.to(device=device)      # 只搬设备,dtype 不动
        #      而 train.py 用的是 MixedPrecision(param_dtype=bf16, reduce_dtype=fp32),
        #      buffer_dtype 保持默认 None -> 两个 buffer 都只搬设备。
        #      【谁要往那个 MixedPrecision 里加 buffer_dtype,必须先回来改这里。】
        self.age_enc = AgeEncoding(H) if delphi_time else None
        # head 3 (OPTIONAL): discharge dx multi-label BCE aux. FINALIZED OFF (use_dx=False): no benefit to
        # the shared representation or generation, +4.2M params. None -> forward returns None for dx logits.
        self.dx_head = nn.Linear(H, n_dx, bias=False) if use_dx else None
        # ---------------------------------------------------------------- head 4: 池化主诊断头(2026-08-06)
        # 和 head 3 是两回事,别混:head 3 是【单点 + BCE 多标签】(已定案关闭),这个是
        # 【池化 + CE 单标签,每条住院一次性损失】。
        #
        # 为什么加:x8 加权(--dx_loss_weight)实测把诊断带上去一点点(自由生成 5.13->6.73%),
        # 代价是把测量生成压塌(长度均值 102.7->69.2、生成/真实比 0.97->0.74、不到一半的
        # 从 33.1% 涨到 40.2%)。机制是加权破坏了 lm_head 的【校准】—— TF 下加权毫无差别
        # (26.22% vs 25.78%,CI 重叠),说明它没让模型多懂病,只是把诊断的概率整体抬高,
        # 生成时提前吐诊断然后 EOS。双头把两个目标拆开:lm_head 的 CE 保持无权重(校准不动),
        # 诊断信号只经共享主干进来。
        #
        # dx_pool:
        #   "off"  不启用
        #   "new"  新投影 nn.Linear(H, |dx_ids|) —— 对照组。它可以学到 lm_head 用不上的特征,
        #          于是"诊断头学好了 lm_head 不跟着好"这个老问题(head 3 栽的地方)还在。
        #   "tied" 【主推】直接用 lm_head.weight[dx_ids] 当投影。零新增参数,而且梯度更新的
        #          就是 lm_head 吐诊断时用的那些行向量 —— "诊断头帮生成头"从"希望"变成结构保证。
        assert not (use_dx and dx_pool != "off"), \
            "head 3(use_dx,单点BCE)和 head 4(dx_pool,池化CE)不许同时开:两者都占 forward 的第 4 个返回位"
        self.dx_pool = dx_pool
        if dx_pool != "off":
            assert dx_ids is not None and len(dx_ids), "dx_pool 开了就必须给 dx_ids(候选诊断的 token id)"
            self.register_buffer("dx_ids", torch.as_tensor(sorted(dx_ids), dtype=torch.long))
            # token_id -> 候选集内的类别下标;不是候选的填 -1(CE 的 ignore_index)
            t2c = torch.full((n_vocab,), -1, dtype=torch.long)
            t2c[self.dx_ids] = torch.arange(len(self.dx_ids), dtype=torch.long)
            self.register_buffer("dx_tok2cls", t2c)
            # ⚠️ 注意力池化的 query 是【零初始化的可学向量】,不是"主诊断前一格的 h"。
            #    用前一格的 h 当 query,开局就能把注意力全塌到最后一格 —— 那样 tied 模式
            #    退化成【和 x8 加权一模一样】的东西(同一个位置、同一组行向量),而加权
            #    已知没用。零初始化 -> 开局 score 全 0 -> 注意力均匀 = 平均池化,梯度均匀
            #    打到范围内每一个位置(这正是普通 next-token CE 给不了的"全局连贯性"信号),
            #    之后再自己学着聚焦(应对"77 个 token 里诊断只占 1 个"的稀释问题)。
            self.dx_query = nn.Parameter(torch.zeros(H))
            self.dx_proj = nn.Linear(H, len(self.dx_ids), bias=False) if dx_pool == "new" else None
            # ---- 残差模式(2026-08-06 加)。诊断头的输入从"纯池化向量"改成
            #      h[dx_pos-1] + α·pooled,α 可学、【初始 0】。
            #      为什么:tied 共享的是输出投影 W,但两个头的【输入不同】—— 诊断头吃池化
            #      向量,lm_head 吃 h[dx_pos-1]。梯度于是把诊断行向量往"和池化向量兼容"
            #      的方向拉,未必改善单点读出,而 TF 天花板量的正是单点读出。
            #      α=0 时 dx_logits 【精确等于】lm_head(h[dx_pos-1])[CAND],也就是 TF 评测
            #      的那个量 —— 诊断 loss 一开始就在直接优化我们要抬的那个数,只会变好。
            self.dx_residual = bool(dx_residual)
            # α 固定住(--dx_alpha_fix)时注册成 buffer 而不是 Parameter —— 注册成 Parameter
            # 再 requires_grad_(False),在 FSDP 下会进 flat param 却拿不到梯度,是自找麻烦。
            self.dx_agg = dx_agg
            self.dx_roll_rho = float(dx_roll_rho)
            self.dx_roll_mode = dx_roll_mode
            self.dx_roll_sample = bool(dx_roll_sample)
            # 候选条件注意力的温度(学 log τ 保证正)。τ₀=e^2≈7.4:开局偏"软",
            # 接近均匀池化那一端 —— 也就是从当前已知最优解出发,让它自己决定要不要变尖。
            # ⚠️ 形状必须是 (1,) 不能是标量。FSDP 明确拒绝 0 维参数:
            #    "FSDP doesn't support scalar parameters. Change dx_tau to a 1D tensor"
            #    写成 torch.tensor(2.0) 的话单机测试全绿、8 卡训练开跑 5 分钟就挂 ——
            #    实测挂了四次(cand / cand_c3 / nt_cand / nt_candq),整个 cand 那条线一直没数据。
            self.dx_tau = nn.Parameter(torch.tensor([2.0])) if dx_agg == "cand" else None
            # 候选条件注意力的 query。tied(默认)复用 lm_head 的诊断行 -> 零新增参数;
            # free 用独立的 q_k -> K×H 新参数。
            self.dx_cand_q = None
            if dx_agg == "cand" and dx_cand_query == "free":
                _q = torch.empty(len(dx_ids), H)
                nn.init.normal_(_q, std=0.02)
                self.dx_cand_q = nn.Parameter(_q)
            # ⚠️ 在【构造期】钉死 cand 的互斥关系,不要等 forward 才断言 —— 那时 4B 模型
            #    已经建完、FSDP 已经包装、backbone 已经跑过一遍,才发现配置无效。
            #    cand 那一支提前返回,residual / W_p / dx_proj 全都走不到;不禁止的话
            #    命令行写了 --dx_residual 模型却没有残差,而 config.json 里记着"有"。
            if dx_agg == "cand":
                assert dx_pool == "tied", \
                    "--dx_agg cand 只支持 tied(用 lm_head 诊断行当 query);给的是 %s" % dx_pool
                assert not dx_residual, "--dx_agg cand 不支持 --dx_residual(那一支走不到残差)"
                assert not dx_pproj, "--dx_agg cand 不支持 --dx_pproj"
                assert dx_alpha_fix < 0, "--dx_agg cand 不支持 --dx_alpha_fix"
            self.dx_alpha_fix = float(dx_alpha_fix)
            if dx_residual and dx_alpha_fix >= 0.0:
                self.register_buffer("dx_alpha", torch.full((1,), float(dx_alpha_fix)))
            elif dx_residual:
                # α₀=0 有个【冷启动】问题:pooled = last + α·p,α 恰好为 0 时 ∂L/∂W_q 精确为 0,
                # 池化分支一步都学不了,必须等 α 自己先离开 0。实测 1000 步时残差臂的 ‖W_q‖
                # 只有无残差臂的 1/10。给一个小的正初值可以绕开这段,代价是开局不再精确等于
                # lm_head 单点读出(那条性质只在 α₀=0 时成立)。
                self.dx_alpha = nn.Parameter(torch.full((1,), float(dx_alpha_init)))
            else:
                self.dx_alpha = None
            # 池化分支先过一个投影再相加:h_last 和 pooled 维度相同但统计分布不一定同。
            # α=0 初始化保证开局不受 W_p 影响(乘了 0),所以加不加都不破坏"开局等于
            # lm_head 单点读出"这条性质,只是给模型多一个自由度。
            self.dx_pproj = nn.Linear(H, H, bias=False) if (dx_residual and dx_pproj) else None
            # ---- 前史诊断屏蔽。实测 17.0% 的样本真主诊断已经出现在池化范围里(前史段),
            #      诊断头学"复读前史"就能答对 —— 是捷径,不转化成预测【新发】诊断的能力。
            #      stay2 帧本次段只有一个诊断(就是 dx_pos 那个),所以池化范围 [0,dx_pos)
            #      里的任何诊断 token 必然来自前史,直接按 token id 屏蔽即可,不用传段边界。
            self.dx_mask_hist = bool(dx_mask_hist)
        if not delphi_time:
            inject_dt(self, tau_minutes=tau_minutes, dt_form=dt_form, alog_init=alog_init, dt_unit=dt_unit)

    def dx_pool_logits(self, h, dx_pos, input_ids=None):
        """head 4:把 [0, dx_pos) 的 hidden state 注意力池化成一个向量,再投影成诊断分布。

        h      : (B,T,H)
        dx_pos : (B,)  本次主诊断【所在】的位置。池化范围是【严格小于】它 —— 主诊断
                 本身和它后面的 EOS 一律不进池化。dx_pos < 0 表示这条被截断掉了/没有
                 主诊断,该行返回全 0 logits 并由损失侧用 -100 忽略。

        ⚠️ 泄漏防线在这里,而且是断言不是注释。新帧的出院簇只剩 [主诊断][EOS] 两个
           token,池化范围多取一格就【直接读到答案】,训练准确率会很漂亮而推理时完全失效
           (评审意见第 6 条)。所以 mask 用 arange < dx_pos,并且 assert dx_pos >= 1。

        右 padding 不用单独 mask:pad 一律在 L 之后,而 dx_pos < L,所以 arange < dx_pos
        已经把 pad 排除干净了(下面有断言守着这个前提)。
        """
        B, T, H = h.shape
        pos = torch.arange(T, device=h.device).unsqueeze(0)          # (1,T)
        valid = dx_pos.clamp(min=0).unsqueeze(1)                     # (B,1)
        keep = (pos < valid) & (dx_pos.unsqueeze(1) >= 0)            # (B,T) 严格小于
        if self.dx_mask_hist and input_ids is not None:
            # 池化范围里的诊断 token 一律屏蔽(必然是前史的,见 __init__ 注释)
            keep = keep & ~torch.isin(input_ids, self.dx_ids)
        # ⚠️ 【别写成 h.float() @ q.float()】—— 那会把整个 (B,T,H) 隐状态复制成 fp32
        #    并挂进计算图,T=4096 时直接 OOM(2026-08-06 实测:两个探针都在 step 3 挂,
        #    57.5/64 GiB)。正确写法是先在 h 自己的 dtype 里做 (B,T,H)@(H,) 的归约,
        #    只把结果 (B,T) 抬成 fp32 —— 中间量从 B·T·H 降到 B·T,少三个数量级。
        #    精度没损失:归约在硬件上本来就用 fp32 累加,而需要 fp32 的是后面的 softmax
        #    (bf16 的 8 位尾数在 T=4096 上会把小权重量化没,均匀初始化就白做了)。
        if getattr(self, "dx_agg", "attn") == "cand":
            # ---- 候选条件注意力:每个候选诊断用【它自己的 lm_head 行】当 query 找证据。
            #   α_{k,t} = softmax_t(s_{k,t}/τ),  s_{k,t} = w_k·h_t
            #   logit_k = w_k·(Σ_t α_{k,t} h_t) = Σ_t α_{k,t} s_{k,t}
            # 中间那步是关键:【不需要】把 1660 个 pooled 向量算出来(那是 1660×H/样本),
            # 只要 T×|dx| 的 score 矩阵,和算 lm_head 限制到诊断行同一量级。
            #
            # 这是一条连续谱,当前最优的均匀池化是它 τ→∞ 的端点:
            #   τ→∞  logit_k = mean_t s_{k,t}   均匀
            #   τ→0  logit_k = max_t  s_{k,t}   只看最有力的一条证据
            # 所以它是对 pmean 的【泛化】而不是另一条路,τ 可学。
            #
            # 动机:单个 query 要给 1660 个候选产出同一份摘要,是不可能的折中 ——
            # "注意力输给均匀"可能是共用 query 的架构限制,不是选择性没用。
            wgt = self.lm_head.weight[self.dx_ids]                    # (K,H) 读出向量 w_k
            # s_{k,t} = w_k·h_t —— 读出用的分数
            sc_kt = torch.einsum("bth,kh->bkt", h, wgt.to(h.dtype)).float()   # (B,K,T)
            # a_{k,t} = q_k·h_t —— 注意力用的分数。
            # ⚠️ 化简 logit_k = w_k·Σ_t α_{k,t} h_t = Σ_t α_{k,t}·s_{k,t} 【不要求 q_k == w_k】,
            #    所以分开 query 也不用 materialize 1660 个 p_k(那是 1660×H/样本),
            #    只是多算一个 (B,K,T) 的分数矩阵。
            #    q_k = w_k(tied):零新增参数,而且 τ→∞ 时精确退化成均匀池化。
            #    q_k 独立(free):K×H 新参数,表达力更强,但丢掉那条退化性质。
            if getattr(self, "dx_cand_q", None) is not None:
                at_kt = torch.einsum("bth,kh->bkt", h, self.dx_cand_q.to(h.dtype)).float()
            else:
                at_kt = sc_kt
            keep_b = keep.unsqueeze(1)                                # (B,1,T)
            tau = self.dx_tau.exp().clamp(min=1e-2, max=1e3).view(1, 1, 1)   # (1,) -> 广播到 (B,K,T)
            # ⚠️ 必须【先除 τ 再掩码】。反过来写成 masked_fill(-inf)/τ 的话,
            #    ∂(-inf/τ)/∂τ = +inf,再乘 softmax 在该位置的 ~0 梯度 -> inf×0 = NaN,
            #    τ 的梯度直接变 NaN(实测)。先除后掩码时 -inf 是常数,不参与对 τ 求导。
            a = (at_kt / tau).masked_fill(~keep_b, float("-inf"))
            dead_b = ~keep.any(dim=1)
            a = torch.where(dead_b.view(-1, 1, 1), torch.zeros_like(a), a)
            w_kt = torch.softmax(a, dim=-1)
            w_kt = torch.where(dead_b.view(-1, 1, 1), torch.zeros_like(w_kt), w_kt)
            lg = (w_kt * sc_kt.masked_fill(~keep_b, 0.0)).sum(-1)     # (B,K)
            # ⚠️⚠️ 返回的第二项是【对候选求平均后】的注意力。训练日志拿它算熵是【坏的】:
            #    每个候选各自很尖、但指向不同位置 -> 平均之后就是均匀 -> 熵/均匀 ≈ 1.000,
            #    和"每个 α 本身就是均匀(机制根本没学到)"读数完全一样。
            #    两个相反的结论共用同一个数 —— 那就不是诊断。
            #    真正要看的是下面这两个,只在 _dx_diag_on 打开的步上算(每 200 步一次):
            #      ent_k  每个候选【自己】的归一化熵,再对候选平均 -> 单个 α 尖不尖
            #      div_k  每个 α_k 到共识 ᾱ 的 TV 距离,再对候选平均 -> 候选之间分不分化
            #    机制成立的签名是【ent_k 下降 且 div_k 上升】。只有 ent_k 降 = 大家一起变尖
            #    但看的是同一批证据,那不叫"逐候选读证据"。
            if getattr(self, "_dx_diag_on", False):
                with torch.no_grad():
                    _wf = w_kt.float()
                    _ne = keep.sum(dim=1).clamp(min=1).float()                  # (B,)
                    _ek = -(_wf.clamp(min=1e-9).log() * _wf).sum(-1)            # (B,K)
                    _ek = _ek / _ne.log().clamp(min=1e-9).unsqueeze(1)
                    _bar = _wf.mean(dim=1, keepdim=True)                        # (B,1,T) 共识
                    _dv = 0.5 * (_wf - _bar).abs().sum(-1)                      # (B,K) TV
                    _ok = keep.any(dim=1)
                    self._dx_diag = {
                        "ent_k": float(_ek[_ok].mean()) if bool(_ok.any()) else float("nan"),
                        "div_k": float(_dv[_ok].mean()) if bool(_ok.any()) else float("nan"),
                        "tau": float(tau.reshape(-1)[0]),
                    }
            # 返回的注意力权重取【真值无关】的平均,只为日志用(诊断不再有单一 α)
            return lg, w_kt.mean(dim=1)
        if getattr(self, "dx_agg", "attn") == "mean":
            # 均匀平均。给全 0 分数走同一条 softmax,而不是绕开它 —— 下面的 -inf 屏蔽和
            # dead 行处理原样复用,两条路只在这一行分叉,不许各写一份池化。
            sc = torch.zeros(B, T, device=h.device, dtype=torch.float32)
        else:
            sc = (h @ self.dx_query.to(h.dtype)).float() / (H ** 0.5)    # (B,T)
        sc = sc.masked_fill(~keep, float("-inf"))
        # 整行都被 mask 掉时(dx_pos<0 或 0)softmax 会出 nan;先把这些行换成合法的
        # 均匀行,权重照算,最后再把它们清零 —— 不让 nan 污染整个 batch 的梯度。
        dead = ~keep.any(dim=1)                                      # (B,)
        sc = torch.where(dead.unsqueeze(1), torch.zeros_like(sc), sc)
        w = torch.softmax(sc, dim=-1)                                # (B,T)
        w = torch.where(dead.unsqueeze(1), torch.zeros_like(w), w)
        pooled = torch.einsum("bt,bth->bh", w.to(h.dtype), h)        # (B,H) 不产生 (B,T,H) 中间量
        if self.dx_residual:
            # α=0 开局 -> 精确等于 lm_head 在 dx_pos-1 那一格的读出(= TF 评测的量)
            last = h[torch.arange(B, device=h.device), (dx_pos - 1).clamp(min=0)]   # (B,H)
            p_ = self.dx_pproj(pooled) if self.dx_pproj is not None else pooled
            pooled = last + self.dx_alpha.to(h.dtype) * p_
        # ⚠️ 投影前把 pooled 对齐到权重的 dtype。FSDP MixedPrecision 下两边都是 bf16
        #    不会出事,但 fp32 权重 + bf16 激活(单卡冒烟、或以后换混精策略)会直接
        #    RuntimeError。对齐的是 (B,H) 这个小张量,代价可忽略。
        if self.dx_pool == "tied":
            # 【本方案的核心】投影矩阵就是 lm_head 里那些诊断行。梯度直接改 lm_head 吐
            # 诊断用的向量,不存在"诊断头学到另一套特征"这条岔路。零新增参数。
            wgt = self.lm_head.weight[self.dx_ids]                   # (|dx|,H)
            return pooled.to(wgt.dtype) @ wgt.t(), w
        return self.dx_proj(pooled.to(self.dx_proj.weight.dtype)), w

    def mixed_prefix_pool(self, tok_logits, input_ids, dt_inject, dx_pos,
                          rho=0.5, mode="tail", sample=False, attention_mask=None):
        """mixed-prefix diagnosis training:诊断头在【模型自己生成的前缀】上再学一遍。

        和 soft_tail_pool 的根本区别
        ---------------------------
        soft:  把输入换成【期望嵌入】(词表上的加权平均) -> 可微,梯度能回到 z_t,
               于是诊断损失会去改生成分布。实测这会伤 next-token CE(2.646 vs 2.587),
               因为它在干扰世界模型的 MLE 目标。
        本函数:换成模型自己的【硬 token】并 detach -> 梯度【不】回到 z_t。
               L_dx^roll -> h̃_t -> θ_Transformer 这条路仍然通,但不会告诉第 20 步
               "你刚才该生成 B 不是 A"。

        所以它解决的是【generated-prefix robustness】:
            诊断头能不能从带偏移的前缀里,仍然读出同一个诊断。
        而不是强迫生成器去产生更容易诊断的轨迹。这两件事必须分开 —— 后者已知有害。

        ⚠️⚠️ 这【不是】真 autoregressive rollout,名字不能说过头。
           这里做的是:  x̃_t = argmax p(x_t | x*_{<t})      ← 全部基于 gold 前缀
           真 rollout 是: x̂_t ~ p(x_t | x*_{≤c}, x̂_{c+1:t-1}) ← 依赖自己前面的预测
           后者要 K 次顺序前向,前者只要 2 次。所以准确的名字是
           【parallel mixed-prefix corruption】,不是 self-generated trajectory。

        ⚠️ 它也【不】回答"模型什么时候该说诊断"。替换到【真实 ICD 位置】为止,
           也就是 T = T*(真实长度)决定何时读诊断,而不是模型自己的 T̂。
           "何时停"是 generation head 通过 END_ADM 学的,不在本函数的射程里。

        硬 token 还有一个软嵌入没有的好处:hidden state 落在【部署时真实会出现的流形】上。
        期望嵌入是词表上的平均,那个点在推理时永远不会出现。

        ⚠️ 绝不能把真实 ICD token 放进去。替换范围和池化范围都严格 < dx_pos,
           gold ICD / 预测出的 ICD / ICD 之后的任何 token 一律不进。

        mode
        ----
        tail   : 替换 [dx_pos - ρ·dx_pos, dx_pos) 这一【连续尾段】。
                 越靠近诊断,自由生成的误差累积越严重,所以尾段是最该练的。
        random : 在 [1, dx_pos) 里均匀随机挑 ρ 比例的位置。

        返回 (dx_logits_roll, attn_w)。gold 视图的 logits 由调用方从第一趟算。

        ⚠️ 显存:第二趟前向让激活翻倍。6144 的 token 预算会 OOM(实测 58.33/63.98 GiB
           已分配后再要 60 MiB 就炸)。和 soft_tail_pool 一样,要把 token_budget 减半
           (6144 -> 4096)、步数加倍(16000 -> 24000),保持样本量 98,304,000 不变。
        """
        B, T = input_ids.shape
        dev = input_ids.device
        pos = torch.arange(T, device=dev).unsqueeze(0)                  # (1,T)
        hi = dx_pos.clamp(min=0).unsqueeze(1)                           # (B,1) 严格小于
        # 位置 t 的输入由 z[t-1] 决定(next-token 预测),所以 t>=1
        lo_all = torch.ones_like(hi)
        if mode == "tail":
            span = (hi - lo_all).clamp(min=0).float()
            lo = (hi.float() - rho * span).ceil().long().clamp(min=1)
        else:
            lo = lo_all
        cand = (pos >= lo) & (pos < hi)                                 # (B,T)
        if mode != "tail":
            # 随机挑 ρ 比例。⚠️ 用 torch.rand 而不是 python random:要在 GPU 上、
            # 且不同 rank 各自随机没关系(替换的是自己那份数据)。
            cand = cand & (torch.rand(B, T, device=dev) < rho)

        # 模型自己的预测:位置 t 用 z[t-1]
        # ⚠️ 禁用集必须在挑 token 【之前】置 -inf。原来这里没有,而 build_second_view 有 ——
        #    在 gate 臂上就是个真 bug:gate 的事件空间里没有诊断和 EOS(1754 个 token),
        #    但全词表 argmax 会把它们塞进腐蚀前缀,于是第二趟看到的是【部署时不存在的分布】。
        #    (mp_* 那六臂不受影响:它们没开 gate,那些 token 本来就在事件空间里,
        #     ban_ids_buf 是空的,下面这段等价于原来的行为。)
        zl = tok_logits
        if self.ban_ids_buf.numel():
            zl = zl.clone()
            zl[..., self.ban_ids_buf] = float("-inf")
        z_prev = torch.cat([zl[:, :1], zl[:, :-1]], dim=1)               # (B,T,V)
        if sample:
            _p = torch.softmax(z_prev.float(), dim=-1)
            own = torch.multinomial(_p.view(-1, _p.shape[-1]), 1).view(B, T)
        else:
            own = z_prev.argmax(dim=-1)                                 # (B,T)
        own = own.detach()                                              # ⚠️ 不回传到 z_t

        mixed = torch.where(cand, own, input_ids)
        # dt 保持真值:时间不是这个实验要动的轴(而且时间头的簇语义本身在另修)
        h2 = self.backbone(input_ids=mixed, attention_mask=attention_mask,
                           position_ids=(rope_positions(dt_inject) if self.rope_on_t else None)
                           ).last_hidden_state
        return self.dx_pool_logits(h2, dx_pos, mixed)

    def soft_tail_pool(self, tok_logits, input_ids, dt_inject, dx_pos, k,
                       tau=1.0, topk=32, attention_mask=None):
        """非 TF 的【两趟软替换】版本:把主诊断前 K 格的输入换成模型自己的期望嵌入,
        再前向一次,诊断头在这一趟的 hidden 上池化。返回 (dx_logits, attn_w)。

        为什么不是真 rollout
        --------------------
        真 rollout 要 K 次【顺序】前向、全部留在计算图里,成本是 K+1 趟、显存 K+1 份。
        现在 peak 已经 57.5/64 GiB,K=8 必 OOM。两趟软替换的成本是【2 趟】,而它买到的
        东西和真 rollout 一样:

            L_dx -> h2 -> e_soft[t] -> p[t] -> z1[t-1] -> lm_head

        也就是"第 t-1 步该生成哪个 token"这条 credit assignment 路径 —— 这正是取消 TF
        唯一要买的东西(共享表征那部分 TF 下本来就通,dxp_tied 已经在跑)。
        test_soft_rollout.py 验过这条通路:soft 每步梯度 1.4e-3,硬 argmax 全是 None。

        差别(要写进 limitation):软嵌入是从【TF 上下文】算出来的,不是从已经 rollout 出来
        的上下文算的。所以它模拟的是"这一步如果按自己的分布走会怎样",而不是"连走 K 步
        会漂到哪"。误差累积那部分它买不到 —— 那要真 rollout。

        tau / topk
        ----------
        topk 必须截断:3434 个 token 的完整期望嵌入 = (B,K,V)@(V,H),V=3434 时又是一个
        大矩阵。取 top-k 之后重归一化,test_soft_rollout 验过截断后梯度仍在(3.5e-3)。
        """
        B, T = input_ids.shape
        E = self.backbone.embed_tokens.weight                       # (V,H)
        emb = self.backbone.embed_tokens(input_ids)                 # (B,T,H) 基线:gold 嵌入
        # 要替换的位置:[dx_pos-k, dx_pos)。位置 t 的输入由 z1[t-1] 决定(下一 token 预测)
        pos = torch.arange(T, device=input_ids.device).unsqueeze(0)  # (1,T)
        lo = (dx_pos - k).clamp(min=1).unsqueeze(1)                  # t>=1 才有前一格
        hi = dx_pos.clamp(min=0).unsqueeze(1)
        rep = (pos >= lo) & (pos < hi) & (dx_pos.unsqueeze(1) > 0)   # (B,T) 要换的格子
        # ⚠️ 【绝不能在这里按 rep.any() 提前返回】。下面第二趟 backbone 前向在 FSDP 下
        #    带 all-gather 集合通信;如果某个 rank 的 batch 恰好没有可替换的位置而提前
        #    返回,它就跳过了集合操作,别的 rank 卡在那儿等 -> NCCL watchdog 超时死锁。
        #    2026-08-06 实测:token_budget 4096 时 T=4096 桶的 bs 可能只有 1,单条住院
        #    没有主诊断(0.4%)就触发,跑了 27 分钟挂掉,报错是一堆 ncclCommWatchdog 栈。
        #    rep 全 False 时下面的索引全是空张量,emb 保持 gold,第二趟退化成一次多余的
        #    TF 前向 —— 结果正确,只浪费一点算力,但【所有 rank 行为一致】。
        # lo 已 clamp(min=1),被替换的位置一定 >=1,所以 ti-1 不会绕到 -1。
        assert bool((~rep[:, 0]).all()), "位置 0 不该被替换(它没有前一格)"
        # ⚠️ 【只对要替换的那 M 个位置算】。整条序列算一遍再 where 掉是同一类
        #    "大张量中间量"错误(和 h.float() 那次一样),实测差 568 倍:
        #      全 T 算:  softmax fp32 (B,T,V) 0.45G + E[ix] (B,T,k,H) 5.37G + ... ≈ 6.21 GB
        #      只算 M:   ≈ 0.011 GB        (M = B*K,K=8 时 M=64,而 T 可以到 4096)
        bi, ti = rep.nonzero(as_tuple=True)                          # (M,) 各自
        zc = tok_logits[bi, ti - 1]                                  # (M,V) 位置 t 的输入由 z1[t-1] 决定
        # ⚠️ 先 topk 再 softmax,不是先 softmax 再 topk 后重归一化 —— 两者【数学等价】
        #    (softmax 单调 -> top-k 集合相同;重归一化后分母都是 Σ_{j∈topk} exp(z_j)),
        #    但前者避免了 (M,V) 甚至 (B,T,V) 的 fp32 softmax。
        vlg, ix = torch.topk(zc, min(topk, zc.shape[-1]), dim=-1)    # (M,k)
        v = F.softmax(vlg.float() / tau, dim=-1).to(E.dtype)         # (M,k)
        e_soft = (v.unsqueeze(-1) * E[ix]).sum(1)                    # (M,H)  E[ix] 只有 (M,k,H)
        emb = emb.clone()
        emb[bi, ti] = e_soft
        # 第二趟:和 forward 里一模一样的时间构造,只是输入换成 inputs_embeds
        set_dt(self, dt_inject)
        ppos = None
        if self.rope_on_t and dt_inject is not None:
            tmin = torch.cumsum(dt_inject.float(), dim=1)
            ar = torch.arange(T, device=input_ids.device).float().unsqueeze(0).expand(B, T)
            ppos = torch.stack([ar, tmin, tmin, tmin], dim=0)
        h2 = self.backbone(inputs_embeds=emb, attention_mask=attention_mask,
                           position_ids=ppos).last_hidden_state
        return self.dx_pool_logits(h2, dx_pos, input_ids)

    def loss_dx_consistency(self, tok_logits, dx_logits, dx_pos, dx_tok, tau=1.0):
        """head 4 与 lm_head 的【一致性】:把诊断头的分布蒸馏进 lm_head 在主诊断那一格的分布。

        tok_logits : (B,T,V)  lm_head 的输出,forward 里已经算好,不需要额外前向
        dx_logits  : (B,|dx|) 池化诊断头的输出
        dx_pos     : (B,)     主诊断的位置。取 dx_pos-1 那一格 —— 它的 next-token 目标
                              【就是】主诊断,所以它的 lm 分布就是"模型打算生成什么诊断"

        为什么要有它:tied 共享的是【输出投影 W】,但两个头的【输入不同】(池化的 vs
        主诊断前一格的 h),所以它们仍然可以给出不同的分布。共享 W 只保证用同一组诊断
        向量,不保证结论一致。这条 loss 把这个缝焊死。

        ⚠️ 方向必须是【单向】的:诊断头 detach,只让 lm_head 往它靠。不 detach 的话两个
           头会各让一步在中间会合 —— 诊断头有全局池化信息,被拉着向更差的 lm_head 靠是
           倒着走。我们要的是"诊断头教生成头"。

        ⚠️ 几乎免费:两个分布在同一次 forward 里都已经算出来了,没有额外前向/显存。
        """
        B = dx_logits.shape[0]
        ok = (dx_tok >= 0) & (dx_pos >= 1)                    # dx_pos=0 时没有"前一格"
        if ok.sum() == 0:
            return dx_logits.sum() * 0.0
        idx = (dx_pos - 1).clamp(min=0)
        # (B,V) -> 取每行 dx_pos-1 那一格 -> 限制到候选诊断集
        lg = tok_logits[torch.arange(B, device=tok_logits.device), idx][:, self.dx_ids]
        # 蒸馏温度。tau=1(默认)时教师分布很尖 —— KL 几乎退化成对 argmax 的硬标签 CE,
        # 教师分布里"第二、第三可能是什么病"这部分信息(蒸馏的全部价值所在)基本没传过去。
        # 乘 tau² 是标准做法:softmax(z/tau) 的梯度按 1/tau² 缩,补回去之后 λ_cons 的量级
        # 才和 tau 无关,两个超参可以分开扫。
        log_p_lm = F.log_softmax(lg.float() / tau, dim=-1)
        p_dx = F.softmax(dx_logits.float() / tau, dim=-1).detach()  # ← 单向:诊断头不被拉
        # F.kl_div(input=log q, target=p) 算的是 KL(p‖q),正是我们要的 KL(p_dx‖p_lm)
        kl = F.kl_div(log_p_lm, p_dx, reduction="none").sum(-1)   # (B,)
        return (tau ** 2) * (kl * ok.float()).sum() / ok.float().sum()

    def loss_dx_pooled(self, dx_logits, dx_tok, seen_w=None):
        """seen_w: (B,) 每条样本的权重。用来给"主诊断已在前史出现过"的样本降权 ——
        比硬屏蔽柔和:旧诊断(糖尿病/房颤/肿瘤)本来就是新诊断的预测因素,全砍掉是浪费,
        但不降权的话 17.0% 的复读样本会主导辅助梯度。β=0 等价于只训新发诊断。
        判据应当看【新诊断那一层】的 TF 准确率,不是总体。"""
        return self._loss_dx_pooled_impl(dx_logits, dx_tok, seen_w)

    def _loss_dx_pooled_impl(self, dx_logits, dx_tok, seen_w=None):
        """head 4 的损失:每条住院【一次】CE。dx_tok 是主诊断的 token id(-1 = 这条没有)。

        一次性损失 vs 每条住院约 77 个 token 的 CE —— 信号占比是这个方案最大的失败风险
        (head 3 大概率就栽在这)。所以 λ 不能拍脑袋,要按实测量级定,见 train.py 的
        [dx_pool] 那行日志。
        """
        cls = self.dx_tok2cls[dx_tok.clamp(min=0)]
        cls = torch.where(dx_tok >= 0, cls, torch.full_like(cls, -100))
        if (cls >= 0).sum() == 0:
            return dx_logits.sum() * 0.0                             # 整个 batch 都没有主诊断
        if seen_w is None:
            return F.cross_entropy(dx_logits.float(), cls, ignore_index=-100)
        per = F.cross_entropy(dx_logits.float(), cls, ignore_index=-100, reduction="none")
        w = seen_w.to(per.dtype) * (cls >= 0).to(per.dtype)
        return (per * w).sum() / w.sum().clamp(min=1e-6)

    def forward(self, input_ids, dt_inject, attention_mask=None, age=None, dx_pos=None,
                dx_soft_k=0, dx_soft_tau=1.0, dx_soft_topk=32, valid_len=None):
        if self.delphi_time:                                   # GDN + Delphi time: token-emb + age-emb, no Δt-gate/RoPE-t
            emb = self.backbone.embed_tokens(input_ids) + self.age_enc(age)
            h = self.backbone(inputs_embeds=emb, attention_mask=attention_mask).last_hidden_state
            return self.lm_head(h), None, h, None, (None, None, None, None)  # dt logits None (time from lm logits)
        set_dt(self, dt_inject)                                # READ-side time -> GDN decay gates
        pos = None
        if self.rope_on_t and dt_inject is not None:
            # RoPE-on-time: the 8 full-attention layers rotate by wall-clock minutes (mRoPE 4-row layout).
            # row 0 = contiguous arange -> keeps causal masks / flash-packing standard (diff==1, no false
            #   sequence boundary). It is consumed as text_position_ids for the MASK ONLY and never reaches
            #   rotary_emb, so it contributes EXACTLY ZERO to attention geometry: this is pure time-RoPE,
            #   NOT a hybrid index+time encoding. (Rows 1-3 are identical, so apply_interleaved_mrope is a
            #   no-op and the result is plain 1-D RoPE evaluated at wall-clock minutes.)
            #   rows 1-3 = cumulative minutes as FLOAT (the rotary embedding casts to
            #   fp32, so no int64 truncation). Same-timestamp (cluster) tokens share a position -> the
            #   attention is agnostic to within-cluster concurrency order (pairs with the D8 shuffle).
            B, T = input_ids.shape
            tmin = torch.cumsum(dt_inject.float(), dim=1)      # (B,T) minutes since sequence start
            ar = torch.arange(T, device=input_ids.device).float().unsqueeze(0).expand(B, T)
            pos = torch.stack([ar, tmin, tmin, tmin], dim=0)   # (4,B,T)
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask, position_ids=pos)
        h = out.last_hidden_state                              # (B,T,H)
        dxl = self.dx_head(h) if self.dx_head is not None else None   # None when dx head disabled (finalized)
        # head 4 也必须【在 forward 里面】算 —— 上面 class docstring 那条 FSDP 规矩:
        # forward 返回之后再碰参数,那时 FSDP 已经把它 reshard 了,结果静默出错。
        tl = self.lm_head(h)
        dxp, dxw = (None, None)
        if self.dx_pool != "off" and dx_pos is not None:
            if dx_soft_k > 0:
                # ⚠️ 非 TF 的第二趟【必须也在 forward 里面】。放到外面调用会撞上
                #    "RuntimeError: 'weight' must be 2-D" —— FSDP FULL_SHARD 下
                #    forward 一返回,embed_tokens.weight 就被 reshard 成 1-D 分片。
                #    这正是本类 docstring 顶上那条规矩,2026-08-06 亲自踩了一遍。
                dxp, dxw = self.soft_tail_pool(tl, input_ids, dt_inject, dx_pos, dx_soft_k,
                                               tau=dx_soft_tau, topk=dx_soft_topk,
                                               attention_mask=attention_mask)
            # ⚠️ 这个分支只由 dx_soft_k(命令行参数,全 rank 一致)决定,【不是数据依赖】——
            #    soft_tail_pool 已经不会返回 None 了。改成数据依赖会立刻 NCCL 死锁,
            #    因为下面两条路一条带集合通信一条不带。
            if dxp is None:                     # dx_soft_k == 0,纯 TF
                dxp, dxw = self.dx_pool_logits(h, dx_pos, input_ids)
        # ---- mixed-prefix:诊断头在【模型自己生成的前缀】上再来一次(gold 视图仍然保留)
        # ⚠️ 同上,第二趟必须在 forward 里面(FSDP 一返回就 reshard)。
        #    分支只由 dx_roll_rho(命令行参数)决定,不是数据依赖 —— 否则 NCCL 死锁。
        # ⚠️ 判据是 dx_roll_rho >= 0(而不是 > 0):ρ=0 那个【匹配对照臂】必须走【完全相同的
        #    两趟 pipeline】,只是第二趟一个 token 都不替换。如果 ρ=0 就 shortcut 掉第二趟,
        #    对照臂就变成"一趟 forward",而实验臂是两趟 —— 两者的计算图深度、激活峰值、
        #    甚至梯度累积行为都不同,那就不是对照了。
        #    用 -1 表示"关闭",0 表示"对照(替换率为零)"。
        dxp_roll = None
        if (self.dx_pool != "off" and dx_pos is not None
                and getattr(self, "dx_roll_rho", -1.0) >= 0.0):
            dxp_roll, _ = self.mixed_prefix_pool(
                tl, input_ids, dt_inject, dx_pos,
                rho=self.dx_roll_rho, mode=self.dx_roll_mode,
                sample=self.dx_roll_sample, attention_mask=attention_mask)
        dtl = self.dt_head(h)
        # ---- 双视图第二趟(--two_view_rho >= 0)。三臂 nd_cont / gate_mp0 / gate_mp50 都走这里,
        #      所以三者的 forward 次数、激活峰值、计算图深度完全一样。
        # ⚠️ 判据是 >= 0 而不是 > 0:ρ=0 的【算力匹配对照】必须走一模一样的两趟 pipeline。
        #    ρ=0 就 shortcut 掉第二趟的话,对照臂是一趟、实验臂是两趟,比的就不只是腐蚀。
        # ⚠️ 分支只由命令行参数决定,不是数据依赖 —— 数据依赖会立刻 NCCL 死锁。
        # ⚠️ 第二趟必须在 forward 【里面】(FSDP 一返回就把参数 reshard 成 1-D 分片)。
        view2 = None
        if getattr(self, "two_view_rho", -1.0) >= 0.0:
            if valid_len is None:
                valid_len = (attention_mask.sum(1).long() if attention_mask is not None
                             else torch.full((input_ids.shape[0],), input_ids.shape[1],
                                             device=input_ids.device, dtype=torch.long))
            ids2, dt2, _ = self.build_second_view(
                tl, dtl, input_ids, dt_inject, valid_len,
                rho=self.two_view_rho, mode=self.two_view_mode,
                corrupt_dt=self.two_view_dt, clamp_bucket=self.two_view_clamp_bucket)
            set_dt(self, dt2)                  # ⚠️ GDN 的衰减门也吃时钟,不重设就只腐蚀了 RoPE
            pos2 = rope_positions(dt2) if self.rope_on_t else None
            h2 = self.backbone(input_ids=ids2, attention_mask=attention_mask,
                               position_ids=pos2).last_hidden_state
            dxp2 = None
            if self.dx_pool != "off" and dx_pos is not None:
                dxp2, _ = self.dx_pool_logits(h2, dx_pos, ids2)
            view2 = (self.lm_head(h2), self.dt_head(h2), dxp2)
            set_dt(self, dt_inject)            # 还原,别把腐蚀后的时钟泄漏给后续调用
        return tl, dtl, h, dxl, (dxp, dxw, dxp_roll, view2)

    # ---------------------------------------------------------------- losses
    def loss_ce(self, tok_logits, tgt_token, class_weight=None, ban_ids=None):
        """ban_ids:把这些 token 从【生成头的输出空间】里彻底拿掉(--lm_no_dx)。

        两件事:
          ① logit 置 -inf  —— softmax 的分母里没有它们,生成头吐不出来,
             也不用在每个观测位置把 1660 个诊断往下压
          ② 目标里凡是被禁的 token 置 -100 —— 否则那一格 loss = +inf

        ⚠️ ② 需要的场景是【不开 --dx_not_in_stream 时】:本次住院的诊断在 fg==1 区里,
           是货真价实的 CE 目标。前史【不需要】—— stay_loader 的 tgt 在 fg!=1 的位置
           一律是 -100(见文件头"CE 目标由 fg_mask 定"),前史从来不预测。
           两个开关一起用时 ② 是 no-op,但 --lm_no_dx 单独用(比如加在单头臂上做
           "纯测量生成器")时它是必需的。
        """
        if ban_ids is not None and len(ban_ids):
            tok_logits = tok_logits.clone()
            tok_logits[..., ban_ids] = float("-inf")
            _ban = torch.zeros(tok_logits.shape[-1], dtype=torch.bool, device=tgt_token.device)
            _ban[ban_ids] = True
            tgt_token = tgt_token.masked_fill(_ban[tgt_token.clamp(min=0)] & (tgt_token >= 0), -100)
        return self._loss_ce_impl(tok_logits, tgt_token, class_weight)

    def _loss_ce_impl(self, tok_logits, tgt_token, class_weight=None):
        """Next-event cross-entropy (teacher forced; ignore_index=-100 on pads/last position).

        class_weight: optional (n_vocab,) tensor, per-class multiplier passed straight to
        F.cross_entropy's `weight`. With reduction='mean' (the default) this divides by the
        SUM of the weights actually present in the batch, not by N -- so it's a real reweighted
        mean, not a naive rescale.

        Added 2026-08-04 for the single-primary-diagnosis stay frame (see
        need/scripts/build_frame_stay_v9.py DROP_NS): dropping secondary diagnoses cut the
        diagnosis-token training-supervision count from ~9.47/stay to 1.00/stay -- measured
        8.2x fewer "predict a diagnosis" gradient events across the same 12,000-step budget
        (18.9 stays/step * 9.47 dx/stay * 12000 steps = 2,147,796 old vs 21.9 * 1.00 * 12000 =
        262,800 new). class_weight up-weights the PHECODE/EXT targets to compensate WITHOUT
        extending the step budget. It's an approximation, not a reproduction of the old signal
        -- the old frame's extra targets were 8 DIFFERENT co-occurring diagnoses per stay, not
        the same primary diagnosis repeated with a bigger gradient.
        """
        v = tok_logits.reshape(-1, self.n_vocab)
        t = tgt_token.reshape(-1)
        if (t != -100).sum() == 0:                 # ALL-ignored batch (e.g. a 1-event patient at bs=1 -> no
            return v.sum() * 0.0                    # 'next' token) -> CE is 0/0 = NaN -> would nuke the grads.
        # .float() to match the dt losses (which both upcast): under FSDP MixedPrecision the lm_head output is
        # bf16, and a bf16 CE scalar is quantized to ~0.004-0.016 near CE~2 -- noise well above the 1e-4
        # early-stop threshold, which made small CE gains invisible and could trip patience early.
        # class_weight must match the .float() cast below, not v's pre-cast bf16 -- a bf16 weight
        # vector would reintroduce exactly the quantization noise the comment above guards against.
        w = class_weight.float() if class_weight is not None else None
        return F.cross_entropy(v.float(), t, weight=w, ignore_index=-100)   # guard mirrors loss_dt_censored's.

    def loss_dt_censored(self, dt_logits, tgt_bucket, cens, dt_loss_mask,
                         pos_mode="off", pos_weight=1.0):
        """Discrete-time survival NLL over the 44 gap buckets. Computed ONLY where dt_loss_mask==1.

        pos_mode 把【边界任务】和【幅度任务】拆开。时间头现在在一个 44 类 softmax 里
        同时回答两件性质不同的事:
            边界  下一个 token 还在同一时间簇吗?   (段内 84.65% 的位置,真值 = 桶 0)
            幅度  离开之后隔多久?                 (剩下 15.35%)

          "off"      基线:两件事混在一起
          "drop"     零位置不回传梯度,但【分母仍是全部位置】—— 每个正样本的权重和基线【完全一样】,
                     纯粹只删掉零监督。
                     ⚠️ 这才是干净的机制对照。直接 mask 掉再 .mean() 会把分母从 N_all 换成 N_+,
                        每个正样本的梯度权重放大 1/0.1535 ≈ 6.5 倍 —— 那是"删零"和"放大正监督"
                        两个效应混在一起。nt_posonly 那一臂就有这个混淆。
          "renorm"   【真正的幅度头】:只在 Δt>0 的位置算,而且 softmax 只在 k>0 上重归一化:
                        q_k = exp(l_k) / Σ_{j>0} exp(l_j)
                     它完全不训练 P(Δt>0) —— "drop" 仍然通过 -log(1-r_t) 在训边界。
        pos_weight   正样本的额外权重(λ_+)。用来单独测"放大正监督"这一个效应。
        """
        B, T, K = dt_logits.shape
        if pos_mode not in ("off", "drop", "renorm"):
            raise ValueError("pos_mode 只能是 off/drop/renorm,拿到 %r" % pos_mode)
        m_all = (dt_loss_mask == 1) & (tgt_bucket >= 0)
        if m_all.sum() == 0:
            return dt_logits.sum() * 0.0                       # keep the graph connected on empty batches
        M_all = int(m_all.sum())
        if pos_mode == "renorm":
            # 只在真实正位置上构造 43 类 q。绝不能先把 logp[...,0] 置 -inf、算出
            # zero-position loss=inf，再乘 0：IEEE 的 inf*0=NaN，实测训练从 step 0
            # 起 dt/loss 全 NaN。这里从张量形状上让桶 0 根本不参与计算。
            m = m_all & (tgt_bucket > 0)
            if m.sum() == 0:
                return dt_logits.sum() * 0.0
            lp = F.log_softmax(dt_logits.float()[m][:, 1:], dim=-1)  # (M+,K-1)
            tb = tgt_bucket[m].clamp(1, K - 1) - 1                # 0..K-2
            cn = cens[m]
        else:
            m = m_all
            lp = F.log_softmax(dt_logits.float(), dim=-1)[m]      # (M,K)
            tb = tgt_bucket[m].clamp(0, K - 1)
            cn = cens[m]
        M, K_loss = lp.shape
        exact = -lp[torch.arange(M, device=lp.device), tb]     # cens 0: -log p[tb]
        # cens 1/2: -log sum_{b>=tb} p = -logsumexp(logp[:, tb:]); tb clamped so the set is never empty.
        ar = torch.arange(K_loss, device=lp.device)[None, :]
        ge = ar >= tb[:, None]                                 # (M,K_loss) b>=tb mask
        surv = torch.logsumexp(lp.masked_fill(~ge, -1e9), dim=-1)
        loss = torch.where(cn == 0, exact, -surv)
        if pos_mode == "off" and pos_weight == 1.0:
            return loss.mean()
        # ⚠️ 分母【一律用 M_all】(全部有效位置),不因为只留正样本就换成 M_+。
        #    换分母 = 悄悄把每个正样本放大 6.5 倍,和"删零"混在一起。
        _pos = (tgt_bucket[m] > 0) if pos_mode != "renorm" else torch.ones_like(tb, dtype=torch.bool)
        if pos_mode == "drop":
            loss = torch.where(_pos, loss, torch.zeros_like(loss))
        if pos_weight != 1.0:
            loss = loss * torch.where(_pos, torch.full_like(loss, float(pos_weight)),
                                      torch.ones_like(loss))
        return loss.sum() / float(M_all)

    # ------------------------------------------------------------------ 三态 gate
    def set_dt_reprs(self, dt_edges=None, reprs=None):
        """填 dt_reprs_buf(桶 -> 代表分钟)。第二趟腐蚀时钟时要用它把预测桶换算成 Δt。

        ⚠️ 只覆盖【真实的时间桶】,stop logit 没有代表分钟数,永远不进这张表。
        """
        if reprs is None:
            assert dt_edges is not None, "set_dt_reprs 要么给 reprs 要么给 dt_edges"
            pe = pad_dt_edges([float(x) for x in dt_edges])
            reprs = [repr_dt(pe, b) for b in range(self.n_dt_buckets)]
        r = torch.as_tensor(list(reprs), dtype=torch.float32)
        assert r.numel() == self.n_dt_buckets, \
            "dt_reprs 应有 %d 项(只含真实时间桶,不含 stop),拿到 %d" % (self.n_dt_buckets, r.numel())
        self.dt_reprs_buf.copy_(r.to(self.dt_reprs_buf.device))

    def loss_transition(self, time_logits, tgt_bucket, dt_loss_mask):
        """三态 transition gate 的联合 NLL。**分母统一为 M_all。**

        标签(loader 侧构造,见 stay_loader 的 gate 分支)
        ----------------------------------------------
            tgt ∈ [0, n_dt)      桶号。0 = SAME(下一个 token 同刻),>0 = ADVANCE 且间隔落在该桶
            tgt == n_dt          STOP(住院在此结束)
            tgt == -100          不监督

        为什么实现成 (n_dt+1) 类 flat softmax —— 因为和分层参数化【代数等价】
        ------------------------------------------------------------------
            Z3 = e^{l_0} + Σ_{k>0} e^{l_k} + e^{l_stop}
            P(same)      = e^{l_0} / Z3
            P(adv)·q_k   = [Σ_{j>0}e^{l_j} / Z3]·[e^{l_k} / Σ_{j>0}e^{l_j}] = e^{l_k} / Z3
            P(stop)      = e^{l_stop} / Z3
        三种情形的联合 NLL 逐点等于 -log softmax_{n_dt+1}(l)[tgt]。所以不需要两个独立
        sigmoid,也就不会出现"completion 说没完、stop 说结束"这种自相矛盾的状态。

        ⚠️⚠️ 分母这条是本函数存在的理由。把 L_C / L_S / L_q 【各自】在自己的 risk set 上
           取 mean 再令 λ_C=λ_S=1,**并不是"没有重加权"**:实测标签分布
           same 83.83% / advance 15.71% / stop 0.46%,各自取 mean 等于把 stop 样本
           放大约 72 倍(0.0046 -> 1/3)。那样第一版就同时改了【参数化】和【类别权重】
           两件事,因果解释直接脏掉。
           真正不重加权的写法就是这里:分子是联合 NLL 之和,分母是同一个 M_all。
           F.cross_entropy 的 reduction='mean' 配 ignore_index 除的正好是非忽略位置数。
           STOP 的重加权留作下一轮消融,第一版【不做】。
        """
        assert self.gate, "loss_transition 只能在 --gate 臂上调"
        K = time_logits.shape[-1]
        assert K == self.n_dt_buckets + 1, \
            "gate 的时间头应有 %d 列,拿到 %d" % (self.n_dt_buckets + 1, K)
        m = (dt_loss_mask == 1) & (tgt_bucket >= 0) & (tgt_bucket <= self.n_dt_buckets)
        if int(m.sum()) == 0:
            return time_logits.sum() * 0.0            # 空 batch 也要让计算图连着
        tgt = torch.where(m, tgt_bucket, torch.full_like(tgt_bucket, -100))
        return F.cross_entropy(time_logits.float().reshape(-1, K), tgt.reshape(-1),
                               ignore_index=-100)

    @torch.no_grad()
    def gate_report(self, time_logits, tgt_bucket, dt_loss_mask):
        """训练日志用的三态读数。返回 dict,全部是 python float。不参与梯度。"""
        m = (dt_loss_mask == 1) & (tgt_bucket >= 0) & (tgt_bucket <= self.n_dt_buckets)
        if int(m.sum()) == 0:
            return {}
        pg, _ = transition_probs(time_logits[m], self.n_dt_buckets)
        t = tgt_bucket[m]
        lab = torch.where(t == self.n_dt_buckets, torch.full_like(t, GATE_STOP),
                          torch.where(t == 0, torch.full_like(t, GATE_SAME),
                                      torch.full_like(t, GATE_ADVANCE)))
        pred = pg.argmax(-1)
        out = {"gate_acc": float((pred == lab).float().mean())}
        for g, nm in enumerate(GATE_NAMES):
            sel = lab == g
            out["p_%s" % nm.lower()] = float(pg[:, g].mean())
            # 召回:真值是这一态时,模型有没有把它选出来。STOP 只占 0.46%,
            # 总准确率会被 SAME 完全主导 —— 不分态看等于没看。
            out["rec_%s" % nm.lower()] = float((pred[sel] == g).float().mean()) if int(sel.sum()) else float("nan")
        return out

    def build_second_view(self, tok_logits, time_logits, input_ids, dt_inject,
                          valid_len, rho, mode="tail", corrupt_dt=True,
                          clamp_bucket=-1, generator=None):
        """构造第二视图的 (input_ids, dt_inject)。**不做前向,只造输入。**

        和 mixed_prefix_pool 的区别(那个是老的、只服务诊断头的版本)
        --------------------------------------------------------
          老版:只换 token、时钟全用真值、第二趟只喂诊断头。
          本版:token 和【时钟】一起换,第二趟的 hidden state 要同时供
                事件 CE / transition gate / 诊断头三路损失。
                时钟不换的话,gate 在第二趟看到的仍是完美时间轴 ——
                而 rollout 里塌掉的恰恰是时钟(58->24->6 分钟那条曲线),
                只换 token 等于没练到病灶。

        ⚠️ 这仍然【不是】真 autoregressive rollout。这里是
               x̃_t = argmax p(x_t | x*_{<t})            全部基于 gold 前缀,一次并行
           真 rollout 是
               x̂_t ~ p(x_t | x*_{≤c}, x̂_{c+1:t-1})     依赖自己前面的预测,要 K 次顺序前向
           准确的名字是【parallel mixed-prefix corruption】。它保持
           **序列位置和标签对齐完全不变**,所以 gold-aligned 的 gate/CE 标签可以直接用。

        rho == 0 时返回的就是原输入(算力匹配对照:走一模一样的两趟 pipeline,零替换)。

        mode
          tail   : 腐蚀 [hi - ρ·hi, hi) 这一【连续尾段】。贴近部署 —— 自由生成里
                   越靠后的位置自己生成的成分越多。
          random : 在 [1, hi) 里均匀随机挑 ρ 比例。
        """
        B, T = input_ids.shape
        dev = input_ids.device
        pos = torch.arange(T, device=dev).unsqueeze(0)                   # (1,T)
        hi = valid_len.clamp(min=0).unsqueeze(1)                         # (B,1) 严格小于
        lo_all = torch.ones_like(hi)          # 位置 t 的输入由 z[t-1] 决定,所以 t>=1
        if mode == "tail":
            span = (hi - lo_all).clamp(min=0).float()
            lo = (hi.float() - float(rho) * span).ceil().long().clamp(min=1)
            cand = (pos >= lo) & (pos < hi)
        else:
            cand = (pos >= lo_all) & (pos < hi)
            cand = cand & (torch.rand(B, T, device=dev, generator=generator) < float(rho))
        if float(rho) <= 0.0:
            cand = torch.zeros_like(cand)     # ρ=0:严格零替换,但下面的两趟前向照走

        # ---- token:模型自己的预测(位置 t 用 z[t-1]),detach 掉不回传到 z_t。
        #      ⚠️ 禁 token 必须在 argmax 【之前】置 -inf。gate 臂的事件空间里没有
        #         主诊断和 EOS,腐蚀出来的前缀要是含它们,第二趟看到的就是一个
        #         部署时永远不会出现的分布。
        zl = tok_logits
        if self.ban_ids_buf.numel():
            zl = zl.clone()
            zl[..., self.ban_ids_buf] = float("-inf")
        z_prev = torch.cat([zl[:, :1], zl[:, :-1]], dim=1)               # (B,T,V)
        own = z_prev.argmax(dim=-1).detach()
        mixed_ids = torch.where(cand, own, input_ids)

        # ---- 时钟:同样"位置 t 用 t-1 的预测"。
        #      ⚠️ stop 那一列必须先切掉再 argmax —— 它不是时间桶,没有代表分钟数,
        #         解出来会是垃圾(而且恰恰在最该稳的末尾位置最容易被选中)。
        mixed_dt = dt_inject
        if corrupt_dt and time_logits is not None:
            # ⚠️ 没调 set_dt_reprs 的话这张表全是 0,腐蚀出来的时钟就【静默地变成"尾段 Δt 全 0"】——
            #    那不是"带误差的部署分布",而是"把后半段压成同一时刻",方向完全相反,
            #    而且训练日志上一点异常都看不出来。桶 0 的代表值本来就是 0,所以只查 [1:]。
            assert float(self.dt_reprs_buf[1:].abs().sum()) > 0, \
                "要腐蚀时钟但 dt_reprs_buf 还是全 0 —— 先调 set_dt_reprs(dt_edges=...)"
            bucket_logits = time_logits[..., :self.n_dt_buckets]
            bprev = torch.cat([bucket_logits[:, :1], bucket_logits[:, :-1]], dim=1)
            b = bprev.argmax(dim=-1)                                     # (B,T)
            if clamp_bucket is not None and int(clamp_bucket) >= 0:
                # 和 generate() 的支撑集限制同一套:不限的话 14 年的尾桶会把
                # 累计时钟(-> mRoPE 位置)直接打飞,第二趟就不是"带误差的部署分布"了。
                b = b.clamp(max=int(clamp_bucket))
            dtp = self.dt_reprs_buf[b].detach().to(dt_inject.dtype)
            mixed_dt = torch.where(cand, dtp, dt_inject)
        return mixed_ids, mixed_dt, cand

    def loss_dx(self, dx_logits, dx_target, at_discharge_mask):
        """Multi-label BCE at discharge/depart anchors. dx_logits MUST come from forward() -- do NOT call
        self.dx_head here (it is resharded under FSDP -> corrupt)."""
        idx = at_discharge_mask.bool()
        if idx.sum() == 0:
            return dx_logits.sum() * 0.0
        return F.binary_cross_entropy_with_logits(dx_logits[idx].float(), dx_target[idx].float())

    def loss_dt_exponential(self, tok_logits, age, targets_age, loss_mask, t_min=0.1):
        """Delphi's continuous exponential competing-risks time loss (ported from Delphi/model.py), for the
        GDN+Delphi-time ablation. Rate = logsumexp of the lm logits (NO separate head); Δt = gap in DAYS to the
        next token. Scored only where loss_mask==1 (the ICD foreground -> effectively 'time to next diagnosis')."""
        lse = torch.logsumexp(tok_logits.float(), dim=-1)          # (B,T) log total-rate proxy
        lse = -torch.log(torch.exp(-lse) + t_min)
        dt = torch.clamp(targets_age - age, min=1.0).float()       # (B,T) day gap to next token
        ldt = -torch.log(dt + t_min)
        loss = -(lse - torch.exp(lse - ldt))                       # exponential NLL (per Delphi)
        m = loss_mask.bool()
        if m.sum() == 0:
            return tok_logits.sum() * 0.0
        return loss[m].mean()

    @torch.no_grad()
    @torch.no_grad()
    def generate_gate(self, seed_ids, seed_dt, dt_edges, max_new=1024, temp=1.0,
                      gate_decode="sample", dt_reprs=None, dt_max_bucket=None,
                      trace=None, top_k=0, top_p=0.0, generator=None,
                      end_sentinel=None, horizon_min=None):
        """三态 gate 的自由生成。**和老的 generate() 完全分开,老臂那条路一行都不动。**

        生成顺序变了 —— 这是本方法存在的理由
        -----------------------------------
        老:   forward -> 采事件 token -> if token == EOS: break -> 再采 Δt
        新:   forward -> **先定 transition** -> STOP 就直接结束;否则再采事件和 Δt

              ┌── SAME    ── Δt = 0                    ── 采事件
        gate ─┼── ADVANCE ── 从 q(正间隔) 采 Δt        ── 采事件
              └── STOP    ── 什么都不采,终止

        三条硬约束
        ----------
        ① **停止只由 gate 决定。** 事件词表里已经没有 EOS 了,`if tok == eos: break`
           这种判据在这一臂不存在。END 只作为 bookkeeping sentinel 写进 toks 供日志/
           格式使用,它【不是】事件头预测出来的 token。
        ② **事件采样必须禁掉主诊断候选和 EOS。** 训练时它们不在事件 CE 里,生成时
           就必须一致地不在支撑集里 —— 只在训练侧 mask、生成侧不 mask,是典型的
           train/inference 不一致。禁在 argmax/采样【之前】置 -inf,不是采完拒收重采
           (重采会改变有效分布且没有上界)。
        ③ **ADVANCE 之下绝不会解出 Δt = 0。** q_pos 由 transition_probs 返回,
           它是在 l_{k>0} 上归一化的,压根不含桶 0。gate 说了推进、时间头又给 0
           这种自相矛盾的状态在结构上不可能出现。

        返回 (toks, t, gen_t, gen_b, gates, stopped)
            gates   每步的 gate 选择(GATE_SAME/ADVANCE/STOP)
            stopped 是不是由 gate 主动停下来的(False = 撞到 max_new)
        """
        assert self.gate, "generate_gate 只能在 --gate 臂上调"
        self.eval()
        dev = seed_ids.device
        toks = seed_ids.tolist()
        t = float(seed_dt.sum().item())
        t0 = t
        edges = pad_dt_edges(dt_edges)
        reprs = ([float(x) for x in dt_reprs] if dt_reprs is not None
                 else [repr_dt(edges, b) for b in range(self.n_dt_buckets)])
        assert len(reprs) == self.n_dt_buckets, \
            "dt_reprs 只能含真实时间桶(%d 个),stop 没有代表分钟数" % self.n_dt_buckets
        cur_ids, cur_dt = seed_ids.clone()[None], seed_dt.clone()[None]
        gen_t, gen_b, gates = [], [], []
        greedy = (temp is None) or (temp <= 0)
        stopped = False
        for _ in range(max_new):
            set_dt(self, cur_dt.to(torch.bfloat16))
            pos = rope_positions(cur_dt) if self.rope_on_t else None
            h = self.backbone(input_ids=cur_ids, position_ids=pos).last_hidden_state[:, -1]
            time_logits = self.dt_head(h)[0]                    # (n_dt+1,)
            p_gate, q_pos = transition_probs(time_logits, self.n_dt_buckets)
            # ⚠️ 采样一律搬到 CPU 上做,和老 generate() 的约定一致(它的 decode_dt 也是
            #    先 .cpu() 再解码)。两个理由:
            #    ① 调用方传进来的是 torch.Generator(device="cpu")(eval 里那个 _time_rng),
            #       拿它去 multinomial 一个 CUDA 张量会直接
            #       RuntimeError: Expected a 'cuda' device type for generator but found 'cpu'。
            #       —— 单元测试用的是 CPU 模型,测不出这个;是端到端烟测抓到的。
            #    ② 同一个种子在 CPU 和 GPU 上的随机流不同,搬到 CPU 才能跨设备复现。
            #    张量只有 3 和 n_dt-1 个元素,搬运代价可以忽略。
            p_gate, q_pos = p_gate.cpu(), q_pos.cpu()

            # ---- ① transition。⚠️ gate 【不吃 temperature】:temp 是内容解码的旋钮,
            #      拿它去缩放 gate 等于直接调停止率,那测出来的"会不会停"就不是模型性质了。
            #      temp<=0(贪心)时 gate 也取 argmax,保持"整条路都确定"的语义。
            if greedy or gate_decode == "argmax":
                g = int(p_gate.argmax().item())
            else:
                g = int(torch.multinomial(p_gate, 1, generator=generator).item())
            if trace is not None:
                trace.append({"step": len(gen_t), "t": t,
                              "p_same": float(p_gate[GATE_SAME]),
                              "p_advance": float(p_gate[GATE_ADVANCE]),
                              "p_stop": float(p_gate[GATE_STOP]),
                              "gate": GATE_NAMES[g]})
            if g == GATE_STOP:
                stopped = True
                if end_sentinel is not None:
                    # 只是记账用的哨兵,【不是】模型吐的事件 —— 事件空间里根本没有它。
                    # 写它的唯一理由:下游 summarize_rollout / BLEU 那套是按"找到 EOS"
                    # 判停止和切 body 的,给个哨兵它们就能原样复用。
                    # ⚠️ 三条数组必须【一起】加,不然 len(gen)==len(gen_t) 那条断言会炸。
                    #    时刻用当前 t(STOP 按设计不带 Δt,时钟不推进);
                    #    桶用 -1 = "没有预测桶",和 true_dt 那条支路的既有约定一致。
                    toks.append(int(end_sentinel))
                    gen_t.append(t)
                    gen_b.append(-1)
                    gates.append(GATE_STOP)
                break

            # ---- ② 事件。禁 token 在采样之前置 -inf。
            tok_logits = self.lm_head(h)[0]
            if self.ban_ids_buf.numel():
                tok_logits = tok_logits.clone()
                tok_logits[self.ban_ids_buf] = float("-inf")
            if not greedy:
                tok_logits = tok_logits / temp
            nxt = (int(torch.argmax(tok_logits).item()) if greedy else
                   sample_tok(tok_logits, top_k=top_k, top_p=top_p))

            # ---- ③ 时间,条件在 gate 上。
            if g == GATE_SAME:
                b, dt_val = 0, 0.0
            else:
                if greedy:
                    j = int(q_pos.argmax().item())
                else:
                    j = int(torch.multinomial(q_pos, 1, generator=generator).item())
                b = j + 1                                    # q_pos[j] 对应桶 j+1
                if dt_max_bucket is not None and int(dt_max_bucket) >= 1:
                    b = min(b, int(dt_max_bucket))
                dt_val = float(reprs[b])
            t += dt_val
            toks.append(nxt); gen_t.append(t); gen_b.append(b); gates.append(g)
            if trace is not None:
                trace[-1].update({"tok": int(nxt), "bucket": b, "dt": dt_val})
            if horizon_min is not None and t - t0 > horizon_min:
                break
            cur_ids = torch.cat([cur_ids, torch.tensor([[nxt]], device=dev)], 1)
            cur_dt = torch.cat([cur_dt, torch.tensor([[dt_val]], device=dev)], 1)
            if cur_ids.shape[1] > 4096:
                cur_ids, cur_dt = cur_ids[:, -4096:], cur_dt[:, -4096:]
        return toks, t, gen_t, gen_b, gates, stopped

    def generate(self, seed_ids, seed_dt, dt_edges, max_new=256, horizon_min=None, temp=1.0,
                 time_decode="median", stop_tok=None, return_times=False,
                 dt_feedback="pred", dt_clamp=1440.0, trace=None, tail_from=32,
                 dt_max_bucket=None, dt_audit_bucket=None, dt_reprs=None, clip_stat=None,
                 stay_end_tok=None, ban_ids=None,
                 top_k=0, top_p=0.0, true_dt=None, time_generator=None):
        """Free-run rollout from a seed. Each step: forward -> sample the event token, DECODE the Δt
        (see below) -> advance the clock -> feed back. No KV cache (simple, O(T^2)). Returns
        (tokens list, final t_minutes). rope_on_t rollout matches training exactly.

        time_decode -- how the Δt is read off the dt-head distribution. **Default is "median".**
          median   : first bucket whose CDF >= 0.5. ROBUST -- the year-scale tail cannot move it.
          expected : Σ p(b)·repr(b). Inflated by the same tail.
          sample   : draw a bucket. THE OLD DEFAULT, and it is broken (see below).

        ⚠️ Why the default changed (2026-08-01). 44 dt buckets, and 7 of them are YEAR-scale
           (bucket 37 = 447 days … bucket 43 = 5162 days ≈ 14 years). Sampling means that if the model
           puts even 0.5% on a year bucket, a few-hundred-step rollout hits it several times, each worth
           several YEARS -- cumulative time explodes. That is exactly the artifact that pushed the
           death-time MAE to ~56 years and pushed genuine 7d/30d events out of the horizon.
           `eval/fulltraj.py` and `eval/eval_icd.py` had already worked around this by writing their own
           rollout with the median rule; `eval/metrics.py` and `eval/bleu.py` still called THIS method and
           so were silently using the broken decode. Fixed at the source instead of in four places.
           Content (the token) is still sampled -- only the clock uses a robust point estimate.

        stop_tok -- stop as soon as this token is generated (e.g. EOS_STAY for a stay-level rollout).
           "Does it know when to stop" is a metric in its own right, so the caller needs the rollout to
           actually end rather than run to max_new.

        return_times -- also return the per-generated-token absolute minute. Default False so the three
           existing 2-tuple call sites (eval/metrics.py, eval/bleu.py) keep working unchanged.
           住院级评测要量"生成的住院有多长",只有最终的 t 是不够的 —— 少了这个就只能用
           占位值凑,那一项指标就是假的。
        """
        self.eval()
        dev = seed_ids.device
        toks = seed_ids.tolist()
        t = float(seed_dt.sum().item())
        edges = pad_dt_edges(dt_edges)
        # ⚠️ dt_reprs(经验中位数)优先。没传就退回几何中点,并且【行为和从前逐位相同】。
        reprs = torch.tensor(list(dt_reprs), dtype=torch.float64) if dt_reprs is not None else \
            torch.tensor([repr_dt(edges, b) for b in range(len(edges) - 1)],
                             dtype=torch.float64)   # decode_dt(expected) 要求 float64
        cur_ids = seed_ids.clone()[None]                       # (1,L)
        cur_dt = seed_dt.clone()[None]
        gen_t = []                     # 每个【生成】token 的绝对时刻(分钟)
        _seen_stop = False             # 吐过 EOS_STAY 没有(吐过就不再限制支撑集)
        # 长间隔质量的审计累加器。⚠️ 这些量【和 mask 开不开无关】,是模型本身的健康度读数。
        aud = {"k": -1, "n": 0, "sum_mass": 0.0, "max_mass": 0.0, "n_mass_gt_01": 0,
               "n_mass_gt_10": 0, "n_argmax_gt": 0, "n_median_gt": 0}
        gen_b = []                     # 每个【生成】token 解出的 dt 桶(median 解码),查尾桶塌陷用
        for _ in range(max_new):
            set_dt(self, cur_dt.to(torch.bfloat16))
            pos = None
            if self.rope_on_t:
                Tc = cur_ids.shape[1]
                tmin = torch.cumsum(cur_dt.float(), dim=1)
                ar = torch.arange(Tc, device=cur_ids.device).float().unsqueeze(0)
                pos = torch.stack([ar, tmin, tmin, tmin], dim=0)   # (4,1,Tc)
            out = self.backbone(input_ids=cur_ids, position_ids=pos)
            h = out.last_hidden_state[:, -1]                   # (1,H)
            # temp <= 0 = 贪心(argmax)。不是把 temp 设成 1e-6 —— 那会在 fp32 里溢出成
            # inf/nan。BLEU 这类"照抄型"指标下,采样天生吃亏(分布再准,抽出的具体序列
            # 也对不上),所以要能单独把解码这一项择出去看。
            greedy = (temp is None) or (temp <= 0)
            tok_logits = self.lm_head(h)[0] if greedy else self.lm_head(h)[0] / temp
            # ⚠️ 禁 token 必须在【采样之前】置 -inf,不能采完再拒收重采。
            #    重采会改变有效分布(变成截断后的条件分布再乘一个接受率),而且没有上界。
            #    置 -inf 之后 softmax 直接在剩下的 token 上归一化 —— 这才是"输出空间分开"。
            if ban_ids is not None and len(ban_ids):
                tok_logits = tok_logits.clone()
                tok_logits[ban_ids] = float("-inf")
            dt_logits = self.dt_head(h)[0]
            nxt = (int(torch.argmax(tok_logits).item()) if greedy else
                   sample_tok(tok_logits, top_k=top_k, top_p=top_p))
            if true_dt is not None:
                # ⚠️ 时间【教师强制】、token 自由生成。
                #   加这个是因为时间头的簇语义是错的:同一时刻的多个 token 各自带着"到下一簇"
                #   的间隔,生成时每个都推进一次时钟,跨度膨胀约 6 倍。而生成的 Δt 会喂回
                #   set_dt 和时间 RoPE,所以【token 序列本身】也被污染 —— 测出来的就不是
                #   "模型想象的病程好不好",而是"模型在错误时钟下会乱成什么样"。
                #   用真值 Δt 推进时钟,模型每一步看到的时间/位置就和训练分布一致,
                #   时间头的 bug 被完全绕开,而 token 仍是模型自己采的。
                #   代价:这不是完全自由的 rollout(时间被喂了)。但它正好把两件事解耦 ——
                #   token 生成质量 vs 时间头正确性,后者已知是坏的。
                # ⚠️ 用 len(gen_t) 不是 len(toks):toks 里【含种子前缀】,gen_t 只累加生成的。
                _k = len(gen_t)                     # 这是生成的第几个 token
                dt_val = float(true_dt[_k]) if _k < len(true_dt) else 0.0
            else:
                # ⚠️⚠️ 原始分布和 mask 后的分布【必须分开】。这一段两次踩坑:
                #   ① 审计的 K 被 mask 的 K 覆盖 -> 同一个模型换个干预开关,"健康度"差 11 倍
                #   ② gen_b 取自 mask 后的分布 -> 尾桶命中率结构性恒为 0,三条硬线里两条
                #      永远不会响。一个把 98% 质量压在 14 年桶上的模型配 K=25 会解出
                #      gen_b=0 / Δt=0,然后打印"✅ 时间闭环通过三条硬线"。
                # 规矩:【所有诊断量取自 _pb_raw,只有 decode_dt 吃 _pb】。
                _pb_raw = F.softmax(dt_logits.float(), -1).cpu()
                _NB = _pb_raw.numel()
                _bk_raw = int((torch.cumsum(_pb_raw, 0) >= 0.5).nonzero()[0].item())

                # ---- 审计:mask【之前】的长间隔质量 M_{>K} = Σ_{k>K} p(k)。
                #      K 只看 dt_audit_bucket,和干预无关。负数 = 关闭。
                _ka = dt_audit_bucket
                if _ka is not None and int(_ka) >= 0 and int(_ka) + 1 < _NB:
                    _ka = int(_ka)
                    _mgt = float(_pb_raw[_ka + 1:].sum())
                    aud["k"] = _ka
                    aud["n"] += 1
                    aud["sum_mass"] += _mgt
                    aud["max_mass"] = max(aud["max_mass"], _mgt)
                    aud["n_mass_gt_01"] += int(_mgt > 0.01)
                    aud["n_mass_gt_10"] += int(_mgt > 0.10)
                    aud["n_argmax_gt"] += int(int(_pb_raw.argmax()) > _ka)
                    aud["n_median_gt"] += int(_bk_raw > _ka)   # mask 会【真的改变】解码结果的步

                # ---- 干预:限制解码支撑集。顺序必须是【先 mask 再取 argmax/中位】,
                #      不能"先解到桶 43 再把 Δt clamp 成 K 对应的时间" —— 后者把不同的
                #      极端桶全映射到同一个时间值,却保留了错误的类别选择语义。
                #      概率置零后重归一化,和"把 logits 置 -inf 再 softmax"逐位等价。
                #      ⚠️ 只在【还没吐住院结束 token】时生效:之后就跨住院了,长间隔合法。
                _pb = _pb_raw
                if dt_max_bucket is not None and int(dt_max_bucket) >= 0 and not _seen_stop \
                        and int(dt_max_bucket) + 1 < _NB:
                    _kk = int(dt_max_bucket)
                    _pb = _pb_raw.clone()
                    _pb[_kk + 1:] = 0.0
                    _tot = float(_pb.sum())
                    if _tot < 1e-9:
                        _pb.zero_()          # 全部质量都在 K 以上,归一化会得到垃圾
                        _pb[_kk] = 1.0
                    else:
                        _pb = _pb / _tot
                dt_val, _decoded_b = decode_dt(_pb, edges, time_decode, reprs,
                                                generator=time_generator, return_bucket=True)

                # ---- 逐步轨迹。⚠️ 全部取自【原始】分布 —— 这里问的是"模型想干什么",
                #      不是"我们让它干了什么"。取 mask 后的话 p_tail 对任何 K<tail_from
                #      恒等于 0,_trace_align 会拿一个恒零的信号打印出因果结论。
                if trace is not None:
                    _pt = float(_pb_raw[tail_from:].sum()) if tail_from < _NB else 0.0
                    _e = float(-(torch.clamp(_pb_raw, min=1e-12).log() * _pb_raw).sum())
                    _pplus = float(_pb_raw[1:].sum())
                    _qpos = _pb_raw[1:] / max(_pplus, 1e-30)
                    _qe = float(-(torch.clamp(_qpos, min=1e-12).log() * _qpos).sum())
                    _qmb = int((torch.cumsum(_qpos, 0) >= 0.5).nonzero()[0].item()) + 1
                    _peos = (float(F.softmax(tok_logits.float(), -1)[int(stop_tok)])
                              if stop_tok is not None else float("nan"))
                    trace.append({"b": _bk_raw, "dt": float(dt_val),
                                  "p_tail": _pt, "p_max": float(_pb_raw.max()), "ent": _e,
                                  "p_boundary": _pplus, "q_ent": _qe,
                                  "q_median_b": _qmb, "q_median_min": float(reprs[_qmb]),
                                  "p_eos": _peos, "tok": int(nxt),
                                  "masked": bool(_pb is not _pb_raw)})
                # ---- 时间反馈隔离(调试用,不是最终方法)。
                #      时钟是闭环的:Δt̂ -> t̂ -> 位置编码 -> h -> 下一个 token 和 Δt̂。
                #      想知道"是不是时间闭环拖死了 event 生成",就要在【不喂真值】的前提下
                #      切断异常时间对下一步位置表示的影响。
                #      ⚠️ dt_feedback 只改【喂回去的】值,记录用的 dt_val_raw 仍是模型原始输出,
                #         所以尾桶命中率这类诊断量不受影响 —— 隔离的是反馈,不是测量。
                if dt_feedback == "clamp":
                    dt_val = min(dt_val, float(dt_clamp))
                elif dt_feedback == "zero":
                    dt_val = 0.0
                # 记下【解出来的是哪个桶】。只有它能回答"是不是塌在尾桶上"——
                # 光看累计时间分不清"命中 3 次 10 年桶"和"每步都多走一点"。
                # median 保留历史契约:记录 raw median 桶,用于不受 mask 影响的健康度审计。
                # 其它离散 decoder 记录实际解码桶,让 decoder 对照能计算实际的 TVD/零间隔；
                # 原始长尾质量另由 aud_* 始终在 mask 前统计。expected 没有唯一桶,记 -1。
                gen_b.append(_bk_raw if time_decode == "median" else
                             (int(_decoded_b) if _decoded_b is not None else -1))
            if not gen_b or len(gen_b) < len(gen_t) + 1:
                gen_b.append(-1)                    # true_dt 那条支路:没有预测桶
            t += dt_val
            toks.append(nxt)
            gen_t.append(t)
            # ⚠️ 住院结束标志要【独立于 stop_tok】判。原来写在 `if nxt == stop_tok` 里,
            #    而那一支后面立刻 break —— 于是这个标志永远是死代码,注释还写反了。
            #    真正需要它的场景恰恰是【不传 stop_tok、一路生成到下一次住院】:
            #    那时跨住院间隔是合法的长间隔,不该被支撑集限制掐掉
            #    (一个 6 个月的再入院间隔会被压成不到 6 天)。
            _et = stay_end_tok if stay_end_tok is not None else stop_tok
            if _et is not None and nxt == _et:
                _seen_stop = True
            if stop_tok is not None and nxt == stop_tok:
                # 这里【不能】提前到 dt 解码之前:gen_t[k] 是 token k 自己的时刻
                # (t += dt 之后才 append),所以 EOS 那一步解出的 Δt 是"上一个 token -> EOS"
                # 的段内间隔,支撑集限制该管它。跨住院间隔要到 EOS 之后那一步才出现。
                break
            if horizon_min is not None and t - float(seed_dt.sum().item()) > horizon_min:
                break
            cur_ids = torch.cat([cur_ids, torch.tensor([[nxt]], device=dev)], 1)
            cur_dt = torch.cat([cur_dt, torch.tensor([[dt_val]], device=dev)], 1)
            if cur_ids.shape[1] > 4096:                        # cap context (finalized block >= 4096)
                cur_ids = cur_ids[:, -4096:]; cur_dt = cur_dt[:, -4096:]
        # ⚠️ 第 4 个返回值是每步解出的 dt 桶(median 解码下)。-1 = 没有预测桶(喂了真值时间)。
        #    尾桶塌陷的判据是【桶号】,不是累计时间。
        if clip_stat is not None:
            clip_stat.update(aud)
        return (toks, t, gen_t, gen_b) if return_times else (toks, t)


# ============================================================ builders
def _load_pretrained_body(text_model, model_dir):
    """Load Qwen3.5 language_model.* weights by name, skipping embed_tokens/lm_head (vocab changed) and
    the vision tower. Asserts a real body loaded -- else a 'pretrained' run would silently equal random."""
    from safetensors import safe_open
    sd = text_model.state_dict()
    new, skipped = {}, 0
    for f in sorted(glob.glob(model_dir + "/*.safetensors")):
        with safe_open(f, "pt") as w:
            for k in w.keys():
                if "vision" in k or "visual" in k:
                    skipped += 1; continue
                kk = k.replace("model.language_model.", "").replace("language_model.", "").replace("model.", "")
                if "embed_tokens" in kk or "lm_head" in kk:
                    skipped += 1; continue                     # vocab changed (248k -> n_vocab)
                if kk in sd and tuple(sd[kk].shape) == tuple(w.get_slice(k).get_shape()):
                    new[kk] = w.get_tensor(k)
    missing, _ = text_model.load_state_dict(new, strict=False)
    body_missing = [x for x in missing if "embed_tokens" not in x]
    print("  pretrained body: loaded %d tensors | %d body params still random | skipped %d (vocab/vision)"
          % (len(new), len(body_missing), skipped))
    assert len(new) > 100, "FATAL: pretrained body did not load -- would silently equal random init!"


def sample_tok(logits, top_k=0, top_p=0.0):
    """从 logits 采一个 token。top_k / top_p 是【贪心退化】的解药。

    2026-08-06 实测(stay4Bv3 训满,内科 3000 条,前30% 读点):
        temp=1.0 纯采样 : 主诊断 6.47%,100% 走到 EOS
        temp=0   贪心   : 主诊断 12.87%(翻倍),但【22.7% 停不下来】跑满 max_new,
                          BLEU-1 从 0.185 跌到 0.106
    两种解码各修一半各坏一半 —— 温度调低让内容变准、同时让停止变差。top-k/top-p 把
    候选限制在高概率集合里但保留随机性,正是为这种情况设计的:既不陷在重复循环里,
    又不会像全词表采样那样抽到长尾。

    两个都给时先 top_k 后 top_p(标准顺序)。都不给 = 全词表采样(原行为)。
    """
    lg = logits.float()
    if top_k and top_k < lg.numel():
        kth = torch.topk(lg, top_k).values[-1]
        lg = lg.masked_fill(lg < kth, float("-inf"))
    if top_p and 0.0 < top_p < 1.0:
        sl, si = torch.sort(lg, descending=True)
        cum = torch.softmax(sl, -1).cumsum(-1)
        # 保留累计概率首次 >= top_p 的那个 token(移位一格),否则 top_p 很小时会一个不剩
        drop = cum - torch.softmax(sl, -1) >= top_p
        sl = sl.masked_fill(drop, float("-inf"))
        lg = torch.full_like(lg, float("-inf")).scatter_(0, si, sl)
    return int(torch.multinomial(torch.softmax(lg, -1), 1).item())


def build_ehr_qwen(dev, n_vocab=N_VOCAB_PILOT, n_dt_buckets=N_DT_BUCKETS, model_size="4B",
                   model_name_or_path=None, semantic_embedding_path=None,
                   dt_form=DT_FORM, alog_init=ALOG_INIT, rope_on_t=ROPE_ON_T, rope_theta_t=ROPE_THETA_T,
                   random_init=False, semantic_emb=True, dt_unit=DT_UNIT, use_dx=USE_DX, delphi_time=False,
                   emb_tag="", dx_pool="off", dx_ids=None, dx_residual=False, dx_mask_hist=False, dx_pproj=False,
                 dx_agg="attn", dx_alpha_fix=-1.0, dx_alpha_init=0.0,
                 dx_roll_rho=-1.0, dx_roll_mode="tail", dx_roll_sample=False,
                 dx_cand_query="tied", gate=False,
                 two_view_rho=-1.0, two_view_dt=True, two_view_clamp_bucket=-1,
                 two_view_mode="tail", ban_ids=None):
    """Build the finalized EHR world model.

      dev          : device string ("cuda:0" etc). causal_conv1d kernels are CUDA/HIP-only.
      n_vocab      : 2065 pilot / 3395 full-cohort / 3434 stay-native (adds the 39 header tokens).
      model_size   : display/configuration label (4B is the validated setting).
      model_name_or_path: local compatible Qwen3.5 text-backbone directory. If
                    omitted, uses <MODELS_DIR>/Qwen3.5-<model_size>-Base.
      semantic_embedding_path: optional explicit semantic-initialization file;
                    otherwise uses <EMB_DIR>/embed_init<tag>_<model_size>.pt.
      random_init  : True -> random backbone (ablation: "does pretraining transfer?").
      semantic_emb : True -> load the v9 semantic embedding init (independent of body transfer).
      emb_tag      : "" -> embed_init_<size>.pt (3395, patient-level frame)
                     "_stay" -> embed_init_stay_<size>.pt (3434, stay-native frame w/ header tokens)
                     The two files are kept SEPARATE on purpose: existing checkpoints were trained
                     against the 3395 one and must stay reproducible.

    The rope_theta MUST be set on the config BEFORE constructing the model -- it is baked into inv_freq
    at construction; rebuilding a trained ckpt with a different theta rotates every position wrong.
    """
    from transformers import AutoConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel
    md = os.path.abspath(os.path.expanduser(model_name_or_path)) \
        if model_name_or_path else os.path.join(MODELS_DIR, "Qwen3.5-%s-Base" % model_size)
    if not os.path.isdir(md):
        raise FileNotFoundError(
            "Qwen backbone directory not found: %s. Set model_name_or_path in "
            "the model YAML or EHR_WORLD_MODELS." % md)
    emb_path = (os.path.abspath(os.path.expanduser(semantic_embedding_path))
                if semantic_embedding_path else
                os.path.join(EMB_DIR, "embed_init%s_%s.pt" % (emb_tag, model_size)))
    if not os.path.exists(emb_path) and model_size == "4B" and not emb_tag:
        emb_path = os.path.join(EMB_DIR, "embed_init.pt")      # legacy 4B filename

    cfg = AutoConfig.from_pretrained(md).text_config
    cfg.vocab_size = n_vocab
    if rope_on_t and not delphi_time:
        cfg.rope_parameters["rope_theta"] = float(rope_theta_t)   # BEFORE construction (baked into inv_freq)
    # Build the model in bf16 (not the default fp32). All 8 FSDP ranks materialize the FULL model on CPU
    # before FSDP shards it; a fp32 9B x 8 ranks overruns even a 480G node -> the "first-step hang" was a
    # CPU-OOM deadlock. bf16 halves that footprint.
    # NOTE: this is a CPU-FOOTPRINT measure ONLY -- it must not leak into the optimizer. train.py upcasts the
    # model to fp32 on-GPU immediately before the FSDP wrap so the sharded MASTER weights and the AdamW moments
    # are fp32; if you ever wrap this module in bf16 directly, every ~5e-5 update rounds to zero and it stalls.
    _prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        text = Qwen3_5TextModel(cfg)
    finally:
        torch.set_default_dtype(_prev_dtype)
    if not random_init:
        _load_pretrained_body(text, md)                       # body only; embed/lm_head stay fresh

    m = EHRWorldModel(text, n_vocab, n_dt_buckets, N_DX, dt_form=dt_form, alog_init=alog_init,
                      rope_on_t=rope_on_t, dt_unit=dt_unit, use_dx=use_dx,
                      dx_pool=dx_pool, dx_ids=dx_ids, dx_residual=dx_residual, dx_mask_hist=dx_mask_hist,
                      dx_pproj=dx_pproj, dx_agg=dx_agg, dx_alpha_fix=dx_alpha_fix,
                      dx_alpha_init=dx_alpha_init,
                      dx_roll_rho=dx_roll_rho, dx_roll_mode=dx_roll_mode,
                      dx_roll_sample=dx_roll_sample, dx_cand_query=dx_cand_query,
                      gate=gate, two_view_rho=two_view_rho, two_view_dt=two_view_dt,
                      two_view_clamp_bucket=two_view_clamp_bucket,
                      two_view_mode=two_view_mode, ban_ids=ban_ids,
                      delphi_time=delphi_time).to(torch.bfloat16).to(dev)

    if semantic_emb and os.path.exists(emb_path):
        with torch.no_grad():
            e = torch.load(emb_path).to(torch.bfloat16)
            assert e.shape[0] == n_vocab and e.shape[1] == m.backbone.embed_tokens.weight.shape[1], \
                "embed_init %s shape %s != model (%d,%d)" % (emb_path, tuple(e.shape),
                                                             n_vocab, m.backbone.embed_tokens.weight.shape[1])
            m.backbone.embed_tokens.weight.copy_(e.to(dev))
            m.lm_head.weight.copy_(e.to(dev))                 # tie head 1 to the embedding
    elif semantic_emb:
        raise FileNotFoundError(
            "semantic initialization requested but missing: %s. Build it with "
            "`python -m ehr_world.data.semantic_init`, or pass --no_semantic_emb "
            "for an explicit random-embedding ablation." % emb_path)
    return m


def build_smoke(dev, n_vocab=N_VOCAB_PILOT, n_dt_buckets=N_DT_BUCKETS, dt_form=DT_FORM,
                rope_on_t=ROPE_ON_T, rope_theta_t=ROPE_THETA_T, use_dx=True, delphi_time=False,
                **kw):
    """Tiny random 4-layer model for wiring tests (no pretrained weights, no FSDP).
    use_dx=True by default so the smoke exercises ALL heads incl. the optional dx path."""
    from transformers import AutoConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel
    cfg = AutoConfig.from_pretrained("%s/Qwen3.5-4B-Base" % MODELS_DIR).text_config
    cfg.num_hidden_layers = 4; cfg.hidden_size = 256; cfg.vocab_size = n_vocab
    cfg.linear_num_value_heads = 4; cfg.linear_num_key_heads = 2
    cfg.num_attention_heads = 4; cfg.num_key_value_heads = 2
    if rope_on_t:
        cfg.rope_parameters["rope_theta"] = float(rope_theta_t)
    text = Qwen3_5TextModel(cfg)
    return EHRWorldModel(text, n_vocab, n_dt_buckets, N_DX, dt_form=dt_form,
                         alog_init="none", rope_on_t=rope_on_t, use_dx=use_dx,
                         delphi_time=delphi_time, **kw).to(torch.bfloat16).to(dev)


if __name__ == "__main__":
    # smoke: wire up lm/dt/dx heads (use_dx=True here) + Δt injection + censored loss + RoPE-on-time on a tiny model
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = build_smoke(dev)
    B, T = 2, 32
    ii = torch.randint(0, N_VOCAB_PILOT, (B, T), device=dev)
    dti = (torch.rand(B, T, device=dev) * 100)                # minutes
    tl, dl, h, dxl, _ = m(ii, dti)
    print("event logits", tuple(tl.shape), "| dt logits", tuple(dl.shape),
          "| h", tuple(h.shape), "| dx logits", tuple(dxl.shape))
    lce = m.loss_ce(tl, torch.randint(0, N_VOCAB_PILOT, (B, T), device=dev))
    ldt = m.loss_dt_censored(dl, torch.randint(0, N_DT_BUCKETS, (B, T), device=dev),
                             torch.randint(0, 3, (B, T), device=dev), torch.randint(0, 2, (B, T), device=dev))
    ldx = m.loss_dx(dxl, torch.randint(0, 2, (B, T, N_DX), device=dev).float(),
                    torch.randint(0, 2, (B, T), device=dev))
    print("loss_ce %.3f | loss_dt %.3f | loss_dx %.3f" % (lce.item(), ldt.item(), ldx.item()))
    (lce + 0.25 * ldt + 0.5 * ldx).backward()                 # lambda_dt=0.25, lambda_dx=0.5
    print("backward OK -- lm+dt+dx heads + Δt injection + RoPE-on-time + censored survival loss all wired")
    # finalized path: dx head OFF -> forward returns None for dx logits (no 4.2M dx head allocated)
    m2 = build_smoke(dev, use_dx=False)
    _, _, _, dxl2, _ = m2(ii, dti)
    assert dxl2 is None and m2.dx_head is None, "finalized use_dx=False must yield dx_head=None / dxl=None"
    print("finalized OK -- use_dx=False -> dx head absent, forward dx logits = None")
