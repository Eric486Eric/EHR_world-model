#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""train.py -- FSDP trainer for the EHR world model (ehr_qwen_model.EHRWorldModel).

Launched by scripts/train.sbatch (srun starts one process per GCD). Each rank shards the model with
FSDP FULL_SHARD, bf16, and runs the three-head loss (CE + λ_dt·censored_dt + λ_dx·dx_BCE). Argparse
defaults ARE the finalized structure (config.py); every ablation flag is still exposed so the
full-data phase can re-confirm size/block. Periodic held-out VAL eval -> best-val checkpoint + early
stop (P6). FSDP note: val_eval and state_dict are COLLECTIVE -- every rank must enter them together.
"""
import argparse, functools, math, os, time
import torch, torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, ShardingStrategy, MixedPrecision
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy

from ehr_world import config
from ehr_world.data.stay_loader import StayLoader
from ehr_world.model import architecture as EM
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer

FRAME = config.FRAME


def main(argv=None):
    ap = argparse.ArgumentParser()
    # defaults = the FINALIZED structure (config.py). The ablation flags are kept so the full-data phase
    # can still re-confirm size/block, but out-of-the-box this trains the determined model.
    ap.add_argument("--dt_form", default=config.DT_FORM, choices=["log1p", "clamped_linear", "native", "zero"])
    ap.add_argument("--alog_init", default=config.ALOG_INIT, choices=["coherent", "wide", "none"])
    ap.add_argument("--random_init", action="store_true")        # random backbone (B1 body-transfer ablation)
    ap.add_argument("--no_semantic_emb", action="store_true")    # random embeddings (B1 emb ablation)
    ap.add_argument("--rope_on_t", dest="rope_on_t", action="store_true", default=config.ROPE_ON_T)  # ON by default
    ap.add_argument("--no_rope_on_t", dest="rope_on_t", action="store_false")   # index-RoPE ablation
    ap.add_argument("--no_cluster_shuffle", action="store_true") # ablate D8 within-timestamp shuffle
    ap.add_argument("--model_size", default=config.MODEL_SIZE,
                    help="backbone label used for semantic-init naming; 4B is validated")
    ap.add_argument("--model_name_or_path", default="",
                    help="local compatible Qwen3.5 text-backbone directory; overrides the size-derived path")
    ap.add_argument("--semantic_embedding_path", default="",
                    help="explicit embed_init_stay_<size>.pt path; overrides the size-derived path")
    ap.add_argument("--rope_theta_t", type=float, default=config.ROPE_THETA_T)   # rotary base (flat axis)
    ap.add_argument("--dt_unit", type=float, default=config.DT_UNIT)  # log1p knee, MINUTES per Δt unit:
                                                                     # 1=minute 60=hour 1440=day
                                                                     # (<=0 -> log1p(inf/NaN) -> NaN gate,
                                                                     #  which only shows up as a NaN loss
                                                                     #  hundreds of steps later. Guarded.)
    ap.add_argument("--frame", default=FRAME)                     # frame variant (e.g. frame_v9_64 for 64 buckets)
    ap.add_argument("--dt_loss_all", action="store_true")         # dt loss on ALL tokens vs cluster-first (D2 default)
    ap.add_argument("--canonical_order", action="store_true",
                    help="同一时刻的事件永远按 (t, ord_key, token_id) 确定性排序,不再随机打乱。"
                         "实测簇内不同 ord_key 数【中位 1】-> 96.32%% 的 token 处在随机并列组里,"
                         "生成头 96%% 的时间在学一个没有正确答案的顺序(serialization artifact)。"
                         "⚠️ 真实时间完全不动:同簇仍然 Δt=0。改的只是 serialization coordinate。"
                         "⚠️ token_id 天然是模态序 —— 词表命名空间在 token_id 上连续成块(35 块)。")
    ap.add_argument("--lm_no_dx", action="store_true",
                    help="把【所有】诊断 token 从生成头的输出空间里拿掉:CE 的 logit 置 -inf、"
                         "对应目标置 -100、生成时也禁。生成头于是只吐测量 + END_ADM,诊断全交给 head4。"
                         "⚠️ 目标也要置 -100,否则 loss = +inf。需要它的是【不开 --dx_not_in_stream 时】"
                         "本次住院自己的诊断(在 fg==1 区里,是真目标);前史不需要 —— tgt 在 fg!=1 一律 -100。"
                         "⚠️ 禁的是整个 PHECODE/EXT 命名空间,不只是 1660 个候选 ——"
                         "词表里还有 PHECODE:*H,只禁候选的话生成头照样吐得出来。"
                         "⚠️ EOS_STAY 不在禁用集里(生成头要靠它停),代码里有断言守着。"
                         "配合 --dx_not_in_stream 用:一个管'不生成',一个管'生成不了'。")
    ap.add_argument("--dt_pos_mode", default="off", choices=["off", "drop", "renorm"],
                    help="把时间头的【边界】和【幅度】两个任务拆开。"
                         "off=基线(混在一个 44 类 softmax 里);"
                         "drop=零位置不回传梯度但【分母仍是全部位置】(每个正样本权重和基线相同,"
                         "纯粹只删零监督 —— ⚠️ 直接 mask 再 .mean() 会把分母换成 N_+,"
                         "等于把正监督放大 6.5 倍,那是两个效应混在一起);"
                         "renorm=【真正的幅度头】,softmax 只在 k>0 上重归一化,完全不训 P(Δt>0)。")
    ap.add_argument("--dt_pos_weight", type=float, default=1.0,
                    help="正样本的额外权重 λ_+。单独测'放大正监督'这一个效应用。"
                         "6.5 ≈ 1/0.1535,正好抵消 --dt_positive_only 那种换分母的隐式放大。")
    ap.add_argument("--dt_positive_only", action="store_true",
                    help="只在【真值 Δt > 0】的位置算时间损失,把簇内(Δt=0)那 84.65%% 屏蔽掉。"
                         "用来测'零/非零的不平衡是不是拖累了正间隔预测'——"
                         "实测总准确率 91.54%% 但非零间隔只有 50.2%%。"
                         "抬起来 -> hurdle 值得做;没抬 -> 85/15 不是瓶颈,hurdle 可以砍。"
                         "⚠️ 这个臂【不能】做自由生成:屏蔽后模型不知道何时该停在同一簇。")
    ap.add_argument("--dx_not_in_stream", action="store_true",
                    help="把【本次住院的主诊断】整个从生成流里删掉。生成头只负责'病程怎么走 + "
                         "什么时候 END',诊断完全交给诊断头。"
                         "比'生成完再屏蔽自己吐的诊断'干净 —— 后者是补丁,这个从构造上就没有泄漏。"
                         "⚠️ 前史里的诊断【留着】(那是合法输入,不是模型要生成的东西)。"
                         "⚠️ 副作用:诊断 token 不再是 LM 的目标,tied 的 lm_head 诊断行只剩诊断头的梯度。"
                         "  之前'共享权重 > 独立投影'那条结论建立在'这些行同时吃 LM 梯度'上,可能翻。")
    # ------------------------------------------------------------------ 三态 transition gate
    ap.add_argument("--gate", action="store_true",
                    help="三态 transition gate:时间头多一个 stop logit,停止不再是词表里的 EOS token。"
                         "SAME(下一个 token 同刻)/ ADVANCE(簇完了但住院继续)/ STOP(住院结束)。"
                         "⚠️ 蕴含 --dx_not_in_stream + --dt_next_token,而且【本次段的 EOS 也从流里删掉】——"
                         "  旧结构 622/624 个 EOS 的前驱就是主诊断,诊断被拿走后这条捷径就断了,"
                         "  自由生成时 P(EOS) 塌到 2e-6。留着 EOS CE 又加 stop 头 = 两套竞争的停止机制。"
                         "⚠️ 代价:'最后一个临床事件 -> 出院'那段间隔没有监督了(实测中位 586 分/P90 3196),"
                         "  评测的跨度比分母必须换成'最后一个临床事件时刻'。"
                         "⚠️ 事件 CE 的支撑集又变了,val 和非 gate 臂【不可比】。")
    ap.add_argument("--two_view_rho", type=float, default=-1.0,
                    help="双视图训练:每步做两趟前向,损失取【平均】(不是相加)。"
                         "<0 关闭(单趟);=0 两趟但第二趟零替换(算力匹配对照);>0 按比例腐蚀。"
                         "⚠️ 这条轴和 --gate 正交,就是为了让 nd_cont 也能两趟 —— 否则它只有一半 "
                         "forward 算力,只能叫 step-matched continuation,不能叫算力匹配基线。")
    ap.add_argument("--two_view_mode", choices=["tail", "random"], default="tail",
                    help="腐蚀哪些位置。tail = 连续尾段(贴近部署:自由生成里越靠后自生成成分越多)。")
    ap.add_argument("--no_two_view_dt", action="store_true",
                    help="第二趟【只】腐蚀 token,时钟仍用真值。默认时钟一起腐蚀 —— rollout 里塌掉的"
                         "恰恰是时钟(58->24->6 分钟),只换 token 等于没练到病灶。")
    ap.add_argument("--two_view_clamp_bucket", type=int, default=-1,
                    help="第二趟腐蚀时钟时,预测桶的上限(和 generate 的支撑集限制同一套)。"
                         "不限的话 14 年的尾桶会把累计时钟/mRoPE 位置直接打飞。-1 = 不限。")
    ap.add_argument("--dt_next_token", action="store_true",
                    help="Δt 目标改成'到【下一个 token】的间隔'(簇内 0、簇末为正间隔)。"
                         "⚠️ 帧里存的是'到下一个不同时间戳',同一簇每行都带着它;而生成时"
                         "【每个 token】都用 dt 推进一次时钟 —— 实测 79.2%% 的簇是多 token,"
                         "簇内 dt 桶 100%% 相同且 99%% 非零,于是跨度膨胀约 6 倍;生成的 Δt "
                         "还会喂回 set_dt 和时间 RoPE,连 token 序列都被污染。"
                         "loader 里用 t_minute 现算,不重建帧,但【时间头必须重训】"
                         "(84.4%% 的位置目标会变)。要做自由生成/LOS/时间主张就必须开。")
    ap.add_argument("--icd_only", action="store_true")            # FOREGROUND=PHECODE discharge dx only: CE scores
    #   only a PHECODE next-token; measurements/EDDX/etc stay as input-context BACKGROUND (target -100). Clean
    #   confirmed-disease-trajectory objective (EDDX is an early signal -> kept as context, not a target).
    ap.add_argument("--delphi_time", action="store_true")         # ABLATION: GDN backbone + DELPHI's time construction
    ap.add_argument("--phecode_input", action="store_true")       # ABLATION: input = ONLY {sex,DEATH,PHECODE} (no
    #   measurements/EDDX background); tests whether the measurement context helps predict the diagnosis trajectory
    #   (age-embedding added to token emb; continuous exponential competing-risks loss from the lm logits) INSTEAD
    #   of our Δt-gate/RoPE-on-time + discrete-bucket dt head. Isolates backbone(GDN vs GPT-2) from time-method.
    # ---- 住院级数据(frame_stay.npy)。开了这个就走 StayLoader,一个样本 = 一次住院。
    #      不新建 train_stay.py 是有意的:FSDP / fp32 主权重 / 参数分组 / val / checkpoint
    #      这些都得共用,复制一份必漂 —— 这个项目已经吃过 train/eval 漂移的亏。
    ap.add_argument("--stay", action="store_true", help="用住院级帧 frame_stay.npy(8 列 int32)")
    _SD = os.path.dirname(config.FRAME)
    # ⚠️ 这个默认值指向 config.FRAME 的目录 = frame_v9_fullpop(每次住院 9 个诊断),
    #    而 stay2 系列的实验用的是 frame_v9_stay2(1 个主诊断)。【三次】被这个默认值咬过:
    #    评测跑错帧、临时统计脚本跑错帧。所以开局 banner 里必须把路径打出来。
    ap.add_argument("--stay_frame", default=os.path.join(_SD, "frame_stay.npy"))
    ap.add_argument("--stay_index", default=os.path.join(_SD, "stay_index.npz"))
    ap.add_argument("--stay_vocab", default="",
                    help="vocabulary CSV; default is labels_v9_stay.csv beside the frame")
    ap.add_argument("--sample_by", default="stay", choices=["stay", "patient"],
                    help="stay=每条住院等概率(反复入院的重病人权重大);patient=每个病人等概率")
    ap.add_argument("--token_budget", type=int, default=8192,
                    help="每步 token 预算,bs 按桶的 T 自动算(bs=clip(budget//T, 1, max_bs))")
    ap.add_argument("--max_bs", type=int, default=64)
    ap.add_argument("--block", type=int, default=config.BLOCK)
    ap.add_argument("--bs", type=int, default=1)
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--lambda_dt", type=float, default=config.LAMBDA_DT)   # 0.25 (finalized; lower beats 0.5)
    ap.add_argument("--dx_loss_weight", type=float, default=1.0,
                    help="PHECODE/EXT 目标在 CE 里的权重倍数,1.0=不开。"
                         "2026-08-04:单主诊断帧把诊断类监督砍到旧帧的 1/8.2(旧帧 9.47 个/条,"
                         "新帧 1.00 个/条,同样 12000 步总监督次数 2,147,796 -> 262,800),"
                         "主诊断预测退到接近频率先验。这个开关用 F.cross_entropy(weight=...) "
                         "把诊断类的梯度权重加回来,不用拉长训练步数。是弥补,不是复现旧帧信号"
                         "(旧帧多出来的是 8 个不同的并发诊断,不是同一个主诊断被算了 8 次)。")
    ap.add_argument("--lambda_dx", type=float, default=config.LAMBDA_DX)   # 0.5 (only if --use_dx)
    # ---- head 4:池化主诊断头(2026-08-06)。和 --dx_loss_weight 是【互斥的两条路】:
    #      前者把诊断 CE 乘 8(治标,破坏 lm_head 校准,实测生成长度塌 33%),
    #      后者把诊断信号搬到第二个头上、lm_head 的 CE 保持无权重。
    ap.add_argument("--dx_pool", default="off", choices=["off", "new", "tied"],
                    help="池化主诊断头:off 关 | new 新投影(对照组) | tied 复用 lm_head 的诊断行(主推,零新增参数)")
    # ---- 非 TF:两趟软替换(把主诊断前 K 格的输入换成模型自己的期望嵌入)
    #      买到的是"第 t 步该生成哪个 token"的 credit assignment —— TF 下唯一断掉的那条路径。
    #      成本 2 趟前向(真 rollout 要 K+1 趟),所以 token_budget 要减半,否则 OOM。
    ap.add_argument("--dx_residual", action="store_true",
                    help="诊断头输入用 h[dx_pos-1] + α·pooled(α 可学、初始 0)而不是纯 pooled。"
                         "α=0 时输出精确等于 lm_head 在那一格的读出 = TF 评测量的那个数,"
                         "所以诊断 loss 一开始就在直接优化天花板")
    ap.add_argument("--dx_agg", default="attn", choices=["attn", "mean", "cand"],
                    help="池化方式:attn 单头注意力 | mean 均匀平均(对照)。实测注意力权重接近均匀 —— "
                         "如果 mean 打平 attn,多出来的 W_q 就是白加的,该降级成 mean 而不是加多头。"
                         "cand=候选条件注意力:每个候选诊断用自己的 lm_head 行当 query,"
                         "零新增参数(除一个温度标量),mean 是它 τ→∞ 的端点")
    ap.add_argument("--dx_cand_query", default="tied", choices=["tied", "free"],
                    help="候选条件注意力的 query 从哪来。tied=复用 lm_head 的诊断行 w_k"
                         "(零新增参数,而且 τ→∞ 时精确退化成均匀池化);"
                         "free=独立学一组 q_k(K×H 新参数,表达力更强但丢掉那条退化性质)。"
                         "化简 logit_k = Σ_t α_{k,t}·(w_k·h_t) 对两者都成立,所以都不用"
                         "materialize 1660 个 pooled 向量。")
    ap.add_argument("--dx_alpha_fix", type=float, default=-1.0,
                    help=">=0 时把残差系数 α【冻结】在这个值。--dx_alpha_fix 0 = 诊断头恒等于 "
                         "lm_head 在 dx_pos-1 的读出,即【不加任何新结构,纯粹给 TF 天花板那个量加"
                         "一份监督】。这是判断'池化分支到底有没有用'的干净对照组")
    ap.add_argument("--dx_alpha_init", type=float, default=0.0,
                    help="残差系数 α 的初值。0(默认)= 开局精确等于 lm_head 单点读出,但 ∂L/∂W_q "
                         "此时精确为 0,池化分支冷启动很慢(实测 1000 步 ‖W_q‖ 只有无残差臂的 1/10)。"
                         "给 0.1 可绕开这段,代价是丢掉那条精确相等的性质")
    ap.add_argument("--dx_pproj", action="store_true",
                    help="残差分支先过一个 H×H 投影再相加(h_last + α·W_p·p)。α=0 初始化,"
                         "所以开局仍精确等于 lm_head 单点读出;W_p 只是多给一个自由度")
    ap.add_argument("--dx_seen_w", type=float, default=-1.0,
                    help=">=0 时启用【已见诊断降权】:主诊断在前史里出现过的样本权重设为这个值"
                         "(新发诊断恒为 1)。0 = 只训新发。比 --dx_mask_hist 柔和 —— 旧病是"
                         "新病的预测因素,硬屏蔽把这部分上下文也砍了。判据看【新诊断】那层")
    ap.add_argument("--dx_mask_hist", action="store_true",
                    help="池化时屏蔽前史的诊断 token。实测 17.0%% 的样本真主诊断已在池化范围里,"
                         "不屏蔽的话诊断头学'复读前史'就能答对(捷径,不转化成预测新发诊断的能力)")
    # ---- mixed-prefix diagnosis training(诊断头在【模型自己生成的前缀】上再学一遍)
    #   L = L_LM^TF + λ_g·CE(p_gold, d) + λ_r·CE(p_roll, d) + λ_c·KL(p_gold ‖ p_roll)
    #   ⚠️ 和软替换的根本区别:硬 token + detach,梯度【不】回到 z_t。
    #      它解决的是【generated-prefix robustness】,而不是强迫生成器去产生更容易诊断的
    #      轨迹 —— 后者已知有害(软替换 val CE 2.646 vs 纯 TF 2.587)。
    #   ⚠️ 名字不能说过头,两条限制:
    #      ① 不是真 autoregressive rollout。替换 token 是 argmax p(x_t | x*_{<t}),
    #         全部基于 gold 前缀,不依赖自己前面的预测 -> parallel mixed-prefix corruption。
    #      ② 不回答"何时该说诊断"。替换到【真实 ICD 位置】为止,是 T*(真实长度)决定
    #         何时读诊断,不是模型自己的 T̂。"何时停"由 generation head 经 END_ADM 学。
    ap.add_argument("--dx_roll_rho", type=float, default=-1.0,
                    help="替换率 ρ:前缀里有多大比例换成模型自己的硬预测。"
                         "⚠️ -1 = 【关闭】(不走第二趟);0 = 【匹配对照】(走完全相同的两趟,"
                         "只是一个 token 都不替换)。两者不是一回事 —— ρ=0 的对照臂必须和"
                         "实验臂有相同的计算图深度和激活峰值,否则比较里就混进了 pipeline 差异。")
    ap.add_argument("--dx_roll_mode", default="tail", choices=["tail", "random"],
                    help="tail=替换连续尾段(越靠近诊断误差累积越重,最该练);random=均匀随机")
    ap.add_argument("--dx_roll_sample", action="store_true",
                    help="用采样而不是 argmax 取模型自己的 token")
    ap.add_argument("--dx_roll_weight", type=float, default=1.0,
                    help="λ_r / β:rollout 视图诊断 CE 的权重(相对 gold 视图)")
    ap.add_argument("--dx_roll_kl", type=float, default=0.0,
                    help="λ_c:KL(p_gold ‖ p_roll)。要求同一病人在真实轨迹和自生成轨迹上"
                         "的诊断分布一致 —— gold 和 self-generated 可以看成同一 patient "
                         "state 的两个 view。0=关")
    ap.add_argument("--dx_soft_k", type=int, default=0,
                    help="非 TF:替换主诊断【前 K 格】的输入为软嵌入。0=关(纯 TF)")
    ap.add_argument("--dx_soft_tau", type=float, default=1.0, help="软嵌入的温度")
    ap.add_argument("--dx_soft_topk", type=int, default=32,
                    help="期望嵌入只对 top-k 个 token 算(3434 个全算太贵),截断后重归一化")
    ap.add_argument("--dx_cons_weight", type=float, default=0.0,
                    help="一致性 loss 的 λ:把诊断头的分布【单向蒸馏】进 lm_head 在主诊断那一格的"
                         "分布(KL(stopgrad(p_dx)‖p_lm))。0=关。tied 共享的是输出投影 W,"
                         "两个头的输入不同所以分布仍可能不一致,这条把缝焊死。同一次 forward "
                         "里两个分布都有,几乎免费")
    ap.add_argument("--dx_cons_tau", type=float, default=1.0,
                    help="一致性蒸馏的温度。1=原样(教师分布很尖,KL 近似硬标签 CE,"
                         "'第二第三可能是什么病'那部分信息传不过去)。loss 里乘了 tau²,"
                         "所以 λ_cons 的量级与 tau 无关,两个超参可以分开扫")
    ap.add_argument("--dx_pool_weight", type=float, default=1.0,
                    help="head 4 的 λ。⚠️ 别拍脑袋:一次性 CE vs 每条住院约 77 个 token CE,"
                         "信号占比是这个方案最大的失败风险。开局日志会打出两者的实测量级,按它定")
    ap.add_argument("--use_dx", action="store_true", default=config.USE_DX)  # 3rd head (dx). FINALIZED OFF.
    ap.add_argument("--no_use_dx", dest="use_dx", action="store_false")      # explicit off (overrides config)
    ap.add_argument("--eval_interval", type=int, default=500)    # P6: val eval + best-val ckpt cadence
    ap.add_argument("--patience", type=int, default=6)           # P6: early-stop after N evals w/o val gain
    ap.add_argument("--save_every", type=int, default=0,
                    help="每 N 个【全局步】额外存一个 <tag>_s<step>.pt。0=关。"
                         "⚠️ 热启动臂必须开:从收敛点续训时 val 不会再降,improved 永不为真,"
                         "  于是一个 ckpt 都不写,产物停在第一个评测点。"
                         "⚠️ 而且这类臂的目标(自由生成会不会停)对 vtot 完全不可见,"
                         "  应当固定步数 + 定期存盘,选点交给下游评测,不要用 val 早停。"
                         "  取权重时三臂按【同一步数】才是 step-matched 对照。")
    ap.add_argument("--val_nb", type=int, default=24)            # P6: val batches per eval
    ap.add_argument("--seed", type=int, default=0)               # P6: multi-seed (rng offset)
    ap.add_argument("--tag", default="run")
    ap.add_argument("--out", default=config.RUNS_DIR)
    ap.add_argument("--wandb", dest="wandb", action="store_true", default=True)   # OFFLINE W&B loss logging
    ap.add_argument("--no_wandb", dest="wandb", action="store_false")
    # ---- resume / continue-training (warm restart; ckpts store weights only, no optim state) ----
    ap.add_argument("--init_from", default="", help="load model weights from this ckpt before FSDP (warm restart)")
    ap.add_argument("--warmup", type=int, default=0, help="LR warmup steps; 0 -> auto max(50, steps//20). Resume: use short.")
    ap.add_argument("--step_offset", type=int, default=0, help="global-step base for print/W&B (continue a prior curve)")
    ap.add_argument("--init_best", type=float, default=float("inf"), help="seed best_val (default inf -> track own best)")
    ap.add_argument("--wandb_backfill", default="", help="replay this prior .out's full curve into W&B before continuing")
    ap.add_argument("--grad_ckpt", action="store_true",
                    help="激活检查点:反向时重算激活而不是全存着。住院级最大的桶是 T=4096/bs=2,"
                         "注意力开销 33.6M 项 —— 是病人级旧 run(bs=1/block=4096, 16.8M)的两倍,"
                         "三次 OOM 全死在这个桶上。开了之后数据和有效 batch 都不用改,只是慢 ~25%%。")
    ap.add_argument("--cosine", action="store_true", help="after warmup, cosine-decay LR from lr to lr_min (anneal to converge)")
    ap.add_argument("--lr_min", type=float, default=0.0, help="cosine floor LR (only with --cosine)")
    args = ap.parse_args(argv)
    if args.icd_only:
        # ⚠️ 这个开关的前景定义是【错的】,而且已经废弃。
        #    它按写死的 token 编号区间 [_PHE_LO, _PHE_HI] 判"这是不是诊断",不读词表:
        #      · 区间内有 407 个 token 词表标了 ignore_loss=1(全是 PHECODE:*H 既往史码),
        #        占区间的 23.5% —— 模型被训练成把"以前得过 X"当这次新发的诊断
        #      · DEATH(token 12)落在区间【外】,所以 --icd_only 的模型从来没被教过死亡,
        #        而 eval/eval_icd.py 照样报 "DEATH predicted x/y" 和死亡时刻误差
        #    住院原生帧(--stay)已经把前景改成读 fg_mask + 词表的 ignore_loss,那才是修法。
        #    留着这个开关只会让人误按,所以直接拦住,而不是"修好它"。
        #    已经训出来的 run4B_icd / run9B_icd 权重不受影响 —— 它们本来就是用错的定义训的,
        #    这是既成事实,见 memory project-fg-definition-bug。
        raise SystemExit(
            "--icd_only 已废弃:它的前景定义按写死的 token 区间判,漏掉 DEATH、把 407 个既往史码"
            "当成前景(区间的 23.5%)。用 --stay(前景由 fg_mask + 词表 ignore_loss 定义)。")
    if args.dt_unit <= 0:                                        # fail HERE, not as a NaN loss at step 900
        raise SystemExit("--dt_unit must be > 0 (minutes per Δt unit); got %r" % args.dt_unit)
    # A-DXP-1 两条路互斥。同开的话 lm_head 既被加权又被第二个头拉,分不清谁的功劳,
    # 而且"lm_head 的 CE 保持干净"这个卖点直接不成立。
    if args.dx_alpha_fix >= 0.0 and not args.dx_residual:
        raise SystemExit("--dx_alpha_fix 是残差系数,必须配 --dx_residual")
    if args.dx_pproj and not args.dx_residual:
        raise SystemExit("--dx_pproj 是残差分支上的投影,必须配 --dx_residual")
    if args.dx_seen_w >= 0.0 and args.dx_mask_hist:
        raise SystemExit("--dx_seen_w(软降权)和 --dx_mask_hist(硬屏蔽)是同一件事的两种做法,别叠")
    if args.dx_soft_k > 0 and args.dx_pool == "off":
        raise SystemExit("--dx_soft_k 要配 --dx_pool(软替换是给诊断头池化用的)")
    if args.dt_positive_only and (args.dt_pos_mode != "off" or args.dt_pos_weight != 1.0):
        raise SystemExit("--dt_positive_only 已经改变 mask/分母，不能再叠 --dt_pos_mode/--dt_pos_weight；"
                         "否则删零与正类放大会重复、实验不可解释")
    if args.dx_pool != "off":
        if args.dx_loss_weight != 1.0:
            raise SystemExit("--dx_pool 和 --dx_loss_weight 互斥:双头的前提就是 lm_head 的 CE 不加权")
        if not args.stay:
            raise SystemExit("--dx_pool 只在 --stay 模式有意义(主诊断的位置由 ord_key 定)")
        if args.use_dx:
            raise SystemExit("--dx_pool(head 4,池化CE)和 --use_dx(head 3,单点BCE)互斥")
    if args.dx_loss_weight != 1.0 and not args.stay:
        raise SystemExit("--dx_loss_weight 目前只在 --stay 模式接了(词表命名空间 PHECODE/EXT "
                         "只在住院原生帧词表里核对过);病人级帧要用就先照着 --stay 分支的做法接一份。")
    dx_class_weight = None                                       # 非 --stay 时保持关闭(旧行为不变)

    dist.init_process_group("nccl")
    rank = dist.get_rank(); world = dist.get_world_size()
    local = int(os.environ.get("LOCAL_RANK", rank % torch.cuda.device_count()))
    torch.cuda.set_device(local); dev = f"cuda:{local}"
    is_main = rank == 0
    os.makedirs(args.out, exist_ok=True)

    if args.stay:
        # 住院级帧里没有 dx_target / at_dx / age 这几个张量 —— 那些是病人级设计的遗留:
        #   dx 头:(B,T,1672) float32,bs>1 时它自己就是显存瓶颈,而且 USE_DX 早就定成 False
        #   delphi_time:已经决定不和 Delphi 做头对头
        # 静默跑通比报错危险,所以在这里挡住。
        for _bad, _why in (("use_dx", "住院级帧不产 dx_target,而且 dx 头已定为关闭"),
                           ("delphi_time", "已不做 Delphi 头对头,住院级帧不产 age"),
                           ("icd_only", "前景现在由 fg_mask 定义,不再用写死区间"),
                           ("phecode_input", "这是病人级的消融,住院级不适用")):
            if getattr(args, _bad):
                raise SystemExit("--stay 不能和 --%s 一起用:%s" % (_bad, _why))
        # seed 带 rank(各卡抽不同的住院),bucket_seed 不带 rank(全卡每步同桶 —— 见
        # StayLoader 的 docstring:不同桶会让每步耗时被最慢的 rank 拖到最贵那档)
        _mk = lambda sp, sd, bsd: StayLoader(
            args.stay_frame, args.stay_index, split=sp, block_max=args.block,
            token_budget=args.token_budget, sample_by=args.sample_by,
            seed=sd, bucket_seed=bsd, device=dev,
            shuffle_clusters=(not args.no_cluster_shuffle), dt_loss_all=args.dt_loss_all, dt_next_token=args.dt_next_token, dx_not_in_stream=args.dx_not_in_stream, dt_positive_only=args.dt_positive_only, canonical_order=args.canonical_order,
            gate=args.gate, max_bs=args.max_bs,
            vocab_path=(args.stay_vocab or None))
        dl = _mk("train", 42 + args.seed * 1000 + rank, 7 + args.seed * 1000)
        dlv = _mk("val", 999 + rank, 31337)
        unit, _bs = "stays", None                      # bs 由桶决定,不用 args.bs
        # ⚠️ 词表大小从 labels_v9_stay.csv 读,不用 config.N_VOCAB 那个写死的 3395。
        #    住院原生帧加了 39 个表头 token(AGE/RACE/MARITAL/BMI/ERA/HOUR),现在 3434;
        #    还用 3395 的话 embedding / lm_head 少 39 行,表头 token 一进来就越界。
        n_vocab = dl.n_vocab
        # 诊断类(PHECODE/EXT)的 CE 权重向量。从词表【读】命名空间,不写死 token id ——
        # 这份词表本来就有 3434 个 id,写死会漂(见 stay_header_v9.py / dx_route_v9.py
        # 反复踩过的教训)。1.0 = 关掉(不传 --dx_loss_weight 时行为和以前一模一样)。
        dx_class_weight = None
        if args.dx_loss_weight != 1.0:
            import csv as _csv
            with open(dl.vocab_path) as _f:
                _rows = list(_csv.DictReader(_f))
            dx_class_weight = torch.ones(n_vocab, dtype=torch.float32)
            _dx_ns = {"PHECODE", "EXT"}
            _n_dx = 0
            for _r in _rows:
                if _r["event_name"].split(":")[0] in _dx_ns:
                    dx_class_weight[int(_r["token_id"])] = args.dx_loss_weight
                    _n_dx += 1
            dx_class_weight = dx_class_weight.to(dev)
            if is_main:
                print(f"[{args.tag}] dx_loss_weight={args.dx_loss_weight} -> {_n_dx} 个 PHECODE/EXT token 加权",
                      flush=True)
    else:
        # The historical patient-level loader reads its vocabulary at import
        # time. Keep it lazy so stay-mode help/config validation does not
        # require any protected data to be present.
        from ehr_world.data.patient_loader_legacy import FrameLoader
        dl = FrameLoader(args.frame, block_size=args.block, seed=42 + args.seed * 1000 + rank, device=dev, split="train",
                         shuffle_clusters=(not args.no_cluster_shuffle), dt_loss_all=args.dt_loss_all, dt_next_token=args.dt_next_token, dx_not_in_stream=args.dx_not_in_stream, dt_positive_only=args.dt_positive_only, canonical_order=args.canonical_order,
                         icd_only=args.icd_only, delphi_time=args.delphi_time, phecode_input=args.phecode_input)
        dlv = FrameLoader(args.frame, block_size=args.block, seed=999 + rank, device=dev, split="val",
                          icd_only=args.icd_only, delphi_time=args.delphi_time, phecode_input=args.phecode_input)   # P6: val
        unit, _bs = "patients", args.bs
        n_vocab = config.N_VOCAB
    n_dt = dl.n_dt_buckets
    if is_main:
        print(f"[{args.tag}] world={world} | {len(dl)} {unit} | vocab {n_vocab} | {n_dt} dt buckets | block {args.block}"
              f" | dt_form={args.dt_form} alog_init={args.alog_init} random_init={args.random_init}"
              f" semantic_emb={not args.no_semantic_emb} rope_on_t={args.rope_on_t}"
              f" model_size={args.model_size}", flush=True)
        if args.stay:
            _r = dl.bucket_report()
            _ns = sum(x["p_step"] * x["bs"] for x in _r)
            print(f"[{args.tag}] 帧 {args.stay_frame}", flush=True)
            print(f"[{args.tag}] STAY 模式 | 采样 {args.sample_by} | token 预算 {args.token_budget}"
                  f" | 期望每步 {_ns:.1f} 条 / {sum(x['p_step']*x['bs']*x['mean_len'] for x in _r):.0f} 有效 token"
                  f" | 一个 epoch 约 {int(len(dl)/max(_ns,1e-9))} 步", flush=True)
            for x in _r:
                print(f"[{args.tag}]   桶 T={x['T']:<5d} {x['n']:7d} 条 选中 {100*x['p_step']:5.2f}%"
                      f" bs={x['bs']:<3d} 平均长 {x['mean_len']:7.1f} pad {100*x['pad']:5.1f}%", flush=True)

    _wb = None                                                   # OFFLINE Weights & Biases (LUMI compute nodes
    if args.wandb and is_main:                                   # have no internet -> log locally to scratch,
        try:                                                     # then `wandb sync <run-dir>` from a login node)
            os.environ.setdefault("WANDB_MODE", "offline")
            os.environ.setdefault("WANDB_SILENT", "true")
            import wandb
            _wb = wandb.init(project="ehr-world-model", name=args.tag, dir=args.out,
                             mode="offline", config=vars(args))
            print(f"[{args.tag}] wandb OFFLINE -> {args.out}/wandb  (sync later: `wandb sync {args.out}/wandb/latest-run`)", flush=True)
            if args.wandb_backfill and os.path.exists(args.wandb_backfill):   # replay a prior run's curve, in step order
                import re
                _ev = {}
                for _ln in open(args.wandb_backfill):
                    # [\d.-] 不是 [\d.]:loss_dt_exponential(Delphi 时间那一支)是指数 NLL,会变成负数。
                    # 只认正数的话那种 run 回填出来的图只有 val 曲线、没有 train 曲线(静默丢点)。
                    _m = re.search(r"step +(\d+)/\d+ \| loss ([\d.-]+) \(ce ([\d.-]+) dt ([\d.-]+) dx ([\d.-]+)\)", _ln)
                    if _m:
                        _s = int(_m.group(1)); _ev.setdefault(_s, {}).update(
                            {"train/loss": float(_m.group(2)), "train/ce": float(_m.group(3)),
                             "train/dt": float(_m.group(4)), "train/dx": float(_m.group(5))})
                    _v = re.search(r"step (\d+) \| VAL ce ([\d.-]+) dt ([\d.-]+) dx ([\d.-]+)(?: dxpool [\d.-]+)? tot ([\d.-]+) \| best ([\d.-]+)", _ln)
                    if _v:
                        _s = int(_v.group(1)); _ev.setdefault(_s, {}).update(
                            {"val/ce": float(_v.group(2)), "val/dt": float(_v.group(3)), "val/dx": float(_v.group(4)),
                             "val/total": float(_v.group(5)), "val/best": float(_v.group(6))})
                for _s in sorted(_ev):
                    _wb.log(_ev[_s], step=_s)
                print(f"[{args.tag}] wandb backfilled {len(_ev)} prior points from {args.wandb_backfill}", flush=True)
        except Exception as _e:
            print(f"[{args.tag}] wandb init FAILED ({_e}) -> training continues, losses still in the .out log", flush=True)
            _wb = None

    torch.manual_seed(args.seed)                                 # per-seed head init, SAME across ranks
    # head 4 的候选诊断集:和 eval_stay_primary.candidate_tokens 同一条规则
    # (PHECODE 非 H + EXT)。⚠️ 从【词表文件】读,不写死 —— 训练和评测的候选集一漂,
    # top-k 的分母就不是同一个东西了。
    dx_ids = None
    if args.dx_pool != "off":
        import csv as _c
        _vr = list(_c.DictReader(open(dl.vocab_path)))
        dx_ids = [int(r["token_id"]) for r in _vr
                  if (r["event_name"].startswith("PHECODE:") and not r["event_name"].endswith("H"))
                  or r["event_name"].startswith("EXT:")]
        assert dx_ids, "候选诊断集是空的,词表路径对吗:%s" % dl.vocab_path
        # 分模态校准审计用:诊断 token 集合 + EOS_STAY 的 id
        _eos_t = next(int(r["token_id"]) for r in _vr if r["event_name"].startswith("EOS_STAY"))
        _dx_t = torch.tensor(dx_ids, device=dev)
        if is_main:
            print("[%s] dx_pool=%s | 候选诊断 %d 个 | λ=%g | 残差=%s | 屏蔽前史诊断=%s | soft_k=%d"
                  % (args.tag, args.dx_pool, len(dx_ids), args.dx_pool_weight,
                     args.dx_residual, args.dx_mask_hist, args.dx_soft_k), flush=True)
            print("[%s]   聚合=%s | W_p=%s | α固定=%s | α初值=%g | 已见降权=%s"
                  % (args.tag, args.dx_agg, args.dx_pproj,
                     "否" if args.dx_alpha_fix < 0 else args.dx_alpha_fix,
                     args.dx_alpha_init,
                     "关" if args.dx_seen_w < 0 else args.dx_seen_w), flush=True)
    # --lm_no_dx 的禁用集:【所有】诊断命名空间的 token,不只是 1660 个候选。
    # ⚠️ 词表里还有 PHECODE:*H(候选集之外),只禁候选的话生成头照样吐得出来。
    # ⚠️ 这个开关和 dx_pool 独立 —— 单头臂也能开(那就是"纯测量生成器")。
    _lm_ban = None
    if args.lm_no_dx or args.gate:
        import csv as _c2
        _vr2 = list(_c2.DictReader(open(dl.vocab_path)))
        _lm_ban = sorted(int(r["token_id"]) for r in _vr2
                         if r["event_name"].startswith("PHECODE:")
                         or r["event_name"].startswith("EXT:"))
        assert _lm_ban, "禁用集是空的:词表里找不到 PHECODE/EXT"
        _eos2 = [int(r["token_id"]) for r in _vr2 if r["event_name"].startswith("EOS_STAY")]
        assert _eos2, "词表里没有 EOS_STAY"
        if args.gate:
            # gate 臂:EOS 也退出事件空间 —— 停止由 stop logit 负责,不再是一个要生成的 token。
            # ⚠️ 这条和下面 --lm_no_dx 的断言【方向相反】。那条断言的前提是"生成头要靠 EOS 停",
            #    而 gate 臂根本不靠它停。所以断言必须按臂分,不能一条通吃 ——
            #    照抄那条断言的话,gate 臂会在启动时就炸,而且报的是完全误导的原因。
            _lm_ban = sorted(set(_lm_ban) | set(_eos2))
            if is_main:
                print("[%s] --gate:事件空间去掉 %d 个 token(%d 个诊断 + %d 个 EOS_STAY);"
                      "停止改由 stop logit 负责" % (args.tag, len(_lm_ban),
                                                len(_lm_ban) - len(_eos2), len(_eos2)), flush=True)
        else:
            assert not (set(_lm_ban) & set(_eos2)), "EOS_STAY 被误禁了 —— 生成头要靠它停"
            if is_main:
                print("[%s] --lm_no_dx:生成头的输出空间去掉 %d 个诊断 token(候选集 %s 个)"
                      % (args.tag, len(_lm_ban), len(dx_ids) if dx_ids else "n/a"), flush=True)
    _lm_ban_t = torch.tensor(_lm_ban, device=dev) if _lm_ban else None

    m = EM.build_ehr_qwen(dev, n_vocab, n_dt, dt_form=args.dt_form, alog_init=args.alog_init,
                          random_init=args.random_init, semantic_emb=(not args.no_semantic_emb),
                          rope_on_t=args.rope_on_t, rope_theta_t=args.rope_theta_t,
                          dt_unit=args.dt_unit, use_dx=args.use_dx,
                          model_size=args.model_size,
                          model_name_or_path=(args.model_name_or_path or None),
                          semantic_embedding_path=(args.semantic_embedding_path or None),
                          delphi_time=args.delphi_time,
                          dx_pool=args.dx_pool, dx_ids=dx_ids,
                          dx_residual=args.dx_residual, dx_mask_hist=args.dx_mask_hist,
                          dx_pproj=args.dx_pproj, dx_agg=args.dx_agg,
                          dx_alpha_fix=args.dx_alpha_fix,
                          dx_alpha_init=args.dx_alpha_init,
                          dx_roll_rho=args.dx_roll_rho, dx_roll_mode=args.dx_roll_mode,
                          dx_roll_sample=args.dx_roll_sample,
                          dx_cand_query=args.dx_cand_query,
                          gate=args.gate, two_view_rho=args.two_view_rho,
                          two_view_dt=(not args.no_two_view_dt),
                          two_view_clamp_bucket=args.two_view_clamp_bucket,
                          two_view_mode=args.two_view_mode, ban_ids=_lm_ban,
                          emb_tag="_stay" if args.stay else "")   # (FSDP: identical init/rank)
    # 桶 -> 代表分钟。第二趟腐蚀时钟要用。⚠️ 必须在 FSDP 包装【之前】填,而且只含真实时间桶。
    if args.two_view_rho >= 0.0 and not args.no_two_view_dt:
        assert getattr(dl, "_dt_edges", None) is not None, \
            "两趟要腐蚀时钟,但 loader 没有 dt_edges(需要 frame_meta.json 里的 dt_edges_min)"
        m.set_dt_reprs(dt_edges=dl._dt_edges)
    # ⚠️ 先升 fp32 再灌权重,顺序不能反。build_ehr_qwen 返回的是 bf16 模块,而落盘的 ckpt 是
    #    fp32(state_dict 是在下面 m.float() 之后存的)。往 bf16 模块里 load_state_dict 会把每个
    #    权重截成 bf16(O(1) 处 ULP≈8e-3,相对误差 ~0.4%),再 .float() 也捞不回来 ——
    #    正是下面那段 fp32 主权重注释要防的同一件事。热重启会因此在第 0 步就比 ckpt 自己的
    #    val 差一截,"续上的曲线"出现断点。
    m = m.float()
    if args.init_from:                                           # warm restart: every rank loads the same weights
        _ck = torch.load(args.init_from, map_location="cpu", mmap=True)   # mmap: don't resident-load 13GB x 8 ranks
        _sd = {k.replace("_fsdp_wrapped_module.", "").replace("_checkpoint_wrapped_module.", "")
                .replace("module.", ""): v for k, v in _ck["model"].items()}
        # ---- gate 臂从非 gate ckpt 热启动:时间头 n_dt -> n_dt+1,直接 load 会 shape 不匹配。
        # 前 n_dt 行【原样搬过来】(桶的语义一个字都没变,只是多了一个新类),
        # 第 n_dt 行(stop logit)是新的,保持本次随机初始化。
        # ⚠️ 不能靠 strict=False 混过去 —— 那样整个 dt_head 会被判成 missing,
        #    于是【时间头整个从随机初始化开始】,而日志上只表现为 missing 多了 1 个。
        #    这一臂的全部意义就在时间头上,那样等于白跑。
        _dk = "dt_head.weight"
        if _dk in _sd and _sd[_dk].shape != m.dt_head.weight.shape:
            _old, _new = _sd[_dk], m.dt_head.weight.data
            assert _new.shape[0] == _old.shape[0] + 1 and _new.shape[1] == _old.shape[1], \
                ("时间头只支持【多一个 stop 类】这一种形变:ckpt %s -> 模型 %s"
                 % (tuple(_old.shape), tuple(_new.shape)))
            _w = _new.clone()
            _w[:_old.shape[0]] = _old.to(_w.dtype)
            _sd[_dk] = _w
            if is_main:
                print("[%s] 热启动:时间头 %d -> %d 行,前 %d 行照搬,第 %d 行(stop logit)新初始化"
                      % (args.tag, _old.shape[0], _new.shape[0], _old.shape[0], _old.shape[0]),
                      flush=True)
        _miss, _unexp = m.load_state_dict(_sd, strict=False)
        assert _dk not in _miss, "时间头没载进去 —— 那等于从随机初始化训时间,这一臂就白跑了"
        if is_main:
            print(f"[{args.tag}] init_from {args.init_from} | missing {len(_miss)} unexpected {len(_unexp)}", flush=True)
        # strict=False 是为了容忍 dx 头这类可选模块,但【主干一个都不许缺】——
        # 前缀没剥干净的话会静默地从随机初始化"热重启",只在上面那行打印里露一个数字。
        assert not [k for k in _miss if k.startswith("backbone.")], \
            "init_from 有主干参数没载进去(前缀没剥干净?): %s" % _miss[:5]
        del _ck, _sd
    if args.grad_ckpt:
        # ⚠️ 用 HF 自己的,不要用 FSDP 的 apply_activation_checkpointing。
        #    试过后者,32 层全包上了但一反向就炸:
        #       CheckpointError: A different number of tensors was saved during
        #       the original forward and recomputation.
        #    根因在我们 patch 过的 GDN forward(_patched_gdn_forward):它按
        #    `cache_params.has_previous_state(layer_idx)` 分支,而【同一次前向又把 cache 写了】。
        #    第一次前向走 False 分支,反向重算时 cache 已经有值 -> 走 True 分支 -> 存的张量数不同。
        #    HF 的 gradient_checkpointing_enable 会把 use_cache 关掉,从根上绕开这个分支。
        #    use_reentrant=False 是 FSDP 下的必需项(reentrant 版反向时参数已被 reshard)。
        m.backbone.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
        assert getattr(m.backbone, "gradient_checkpointing", False), "HF 的梯度检查点没开上"
        if is_main:
            print(f"[{args.tag}] 激活检查点已开(HF, use_reentrant=False, use_cache 关闭)", flush=True)

    wrap = functools.partial(transformer_auto_wrap_policy, transformer_layer_cls={Qwen3_5DecoderLayer})
    # fp32 MASTER weights. build_ehr_qwen materializes in bf16 to keep the 8-rank CPU footprint down (see its
    # comment), but FSDP's sharded master parameter inherits the MODULE dtype -- leaving it bf16 means AdamW's
    # ~5e-5 update sits far below the bf16 ULP of an O(1) weight (~8e-3) and rounds to EXACTLY zero, so most
    # weights never move: the same defect that stalled the Delphi trainer. Upcast on-GPU right before wrapping
    # (transient 2x on one GCD, then sharded) so FSDP keeps an fp32 master + fp32 AdamW moments, while
    # MixedPrecision(param_dtype=bf16) still casts only the transient COMPUTE copy.
    torch.cuda.empty_cache()                                     # the freed bf16 blocks would otherwise fragment
    # Decide decay/no-decay from the UNSHARDED shapes, BEFORE wrapping. After FSDP shards with
    # use_orig_params=True the per-param views are 1-D slices of the flat shard, so testing p.dim()>=2 on the
    # WRAPPED model puts every tensor in no-decay and silently disables weight decay altogether.
    _decay_names = {n for n, p in m.named_parameters() if p.requires_grad and p.dim() >= 2}
    m = FSDP(m, auto_wrap_policy=wrap, sharding_strategy=ShardingStrategy.FULL_SHARD,
             # ⚠️ buffer_dtype 【必须保持默认 None】。加上它会让 FSDP 去转 buffer,
             #    而 architecture 里有两个不能被转的:ban_ids_buf(token id,int64)
             #    和 dt_reprs_buf(含 3196/123456 量级,bf16 只有 ~3 位有效数字)。
             #    依据在 architecture.__init__ 那段注释里,连 torch 源码行都记着。
             mixed_precision=MixedPrecision(param_dtype=torch.bfloat16, reduce_dtype=torch.float32),
             device_id=local, use_orig_params=True)
    # AdamW param groups -- SAME convention as Delphi's nanoGPT configure_optimizers, so the head-to-head stays
    # fair: >=2D tensors decay, everything 1-D does NOT (RMSNorm gains, biases, and the GDN Δt-gate params
    # A_log/dt_bias, which are per-head vectors). Decoupled decay shrinks a param toward 0 independent of its
    # gradient, so the previous single weight_decay=0.1 over m.parameters() was silently drifting the learned
    # decay-gate half-lives and rescaling every block's norm gain.
    _strip = lambda n: n.replace("_fsdp_wrapped_module.", "").replace("_checkpoint_wrapped_module.", "")
    _named = [(_strip(n), p) for n, p in m.named_parameters() if p.requires_grad]
    _dp = [p for n, p in _named if n in _decay_names]
    _nd = [p for n, p in _named if n not in _decay_names]
    assert _dp, "no parameter landed in the decay group -- the post-FSDP name mapping is broken"
    opt = torch.optim.AdamW([{"params": _dp, "weight_decay": 0.1}, {"params": _nd, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.95))
    warmup = args.warmup if args.warmup > 0 else max(50, args.steps // 20)   # --warmup was parsed but never read
    if is_main:
        _p0 = next(p for p in m.parameters() if p.requires_grad)      # the SHARDED master the optimizer steps on
        print(f"[{args.tag}] master-param dtype {_p0.dtype} (must be float32) | AdamW decay {len(_dp)} / "
              f"no-decay {len(_nd)} | warmup {warmup}", flush=True)
        assert _p0.dtype == torch.float32, "FSDP master weights are %s, not fp32 -- updates will round to zero" % _p0.dtype

    def _val_eval():                                             # P6: FSDP-collective val loss (ALL ranks)
        m.eval()
        # ⚠️ 每次评测都把 val loader 的随机数复位,让【所有评测点看同一批住院】。
        #    不复位的话随机流一直往前走,实测跨 10 个评测点平均序列长在 823~1488 之间摆
        #    (变异 19%),val 曲线的起伏主要来自"抽到了哪些桶"而不是模型变好没有 ——
        #    best_val / improved / early-stop 的 patience 全建立在这个噪声上。
        if hasattr(dlv, "reset_rng"):
            dlv.reset_rng()
        # [0]ce [1]dt [2]dx(head3,已定稿关) [3]dxpool 全体 [4]dxpool 只新发 [5]新发计数
        tot = torch.zeros(6, device=dev)
        _aud, _gaud = {}, {}
        with torch.no_grad():
            for _ in range(args.val_nb):
                vb = dlv.get_batch(_bs)
                vdt = vb["dt_inject"].float()                     # fp32 clock (see the train-loop note below)
                c = m.module if hasattr(m, "module") else m
                if args.delphi_time:                             # GDN + Delphi time: age-emb + exponential loss
                    vtl, _, _, _, _ = m(vb["input_ids"], vdt, age=vb["age"])
                    tot[0] += c.loss_ce(vtl, vb["tgt_token"]).detach()
                    tot[1] += c.loss_dt_exponential(vtl, vb["age"], vb["targets_age"], vb["tgt_token"] != -100).detach()
                else:
                    EM.set_dt(m, vdt)
                    # dx_pos 挂在【这一次】forward 上,不要为 head 4 再跑一趟 —— 那是 val 成本翻倍
                    vtl, vdtl, _, vdxl, vdxp = m(vb["input_ids"], vdt,
                                                 dx_pos=(vb["dx_pos"] if args.dx_pool != "off" else None))
                    tot[0] += c.loss_ce(vtl, vb["tgt_token"], class_weight=dx_class_weight,
                                        ban_ids=_lm_ban_t).detach()
                    # ⚠️ gate 臂的 val 时间项必须也走三态联合 NLL —— 用 44 类删失 NLL 去读
                    #    45 列 logits 会静默错位(stop 那一列被当成时间桶),val 曲线看着"正常"
                    #    但选点准则是错的。
                    tot[1] += (c.loss_transition(vdtl, vb["tgt_dtbkt"], vb["dt_loss_m"]) if args.gate
                               else c.loss_dt_censored(vdtl, vb["tgt_dtbkt"], vb["cens"],
                                                       vb["dt_loss_m"])).detach()
                    if args.gate and len(_gaud) == 0:
                        _gaud.update(c.gate_report(vdtl, vb["tgt_dtbkt"], vb["dt_loss_m"]))
                    if vdxl is not None:                         # dx head optional (FINALIZED off)
                        tot[2] += c.loss_dx(vdxl, vb["dx_target"], vb["at_dx"]).detach()
                    # head 4 的 val 损失。⚠️ 【只报,不进 vtot】:vtot 是 best-val 的选择准则,
                    #    各臂 λ 不同,把它加进去会让不同臂用【不同的准则】选点,横比就不干净了。
                    #    诊断头的权威判据是 eval_stay_primary,这里只是监控它有没有过拟合
                    #    (train L_dx 降而 val L_dx 升)。
                    # ⚠️ 分模态校准审计:整体 CE 平不代表诊断/EOS 那几个稀疏 token 的
                    #    概率没被 tied head4 / 一致性蒸馏改动。只在第一个 val batch 上算
                    #    (够代表,又不拖慢 val)。
                    if _dx_t is not None and len(_aud) == 0:
                        _aud.update(EM.tf_calibration_audit(
                            vtl, vb["tgt_token"], _dx_t, _eos_t))
                    if vdxp is not None and vdxp[0] is not None:
                        tot[3] += c.loss_dx_pooled(vdxp[0], vb["dx_tok"]).detach()
                        # ⚠️ 再拆一层【只算新发诊断】的。主张的核心是"没照抄前史也能猜对",
                        #    所以选 checkpoint 该按这一层,不是按混了 16% 复读样本的全体。
                        #    用 dx_seen 屏蔽掉"主诊断已在前缀出现过"的样本。
                        _new = (vb["dx_seen"] == 0) & (vb["dx_tok"] >= 0)
                        if _new.any():
                            _t = torch.where(_new, vb["dx_tok"],
                                             torch.full_like(vb["dx_tok"], -1))
                            tot[4] += c.loss_dx_pooled(vdxp[0], _t).detach() * _new.sum()
                            tot[5] += _new.sum()
        dist.all_reduce(tot)
        m.train()
        _AUD.clear(); _AUD.update(_aud)
        _GAUD.clear(); _GAUD.update(_gaud)
        r = (tot / (args.val_nb * world)).tolist()
        # 新发那一层要按【样本数】加权平均,不是按 batch 数
        _n_new = tot[5].item()
        r[4] = (tot[4] / _n_new).item() if _n_new > 0 else float("nan")
        return r[:5]                        # [ce, dt, dx(head3), dxpool_all, dxpool_new]

    _AUD = {}                       # 分模态校准审计的结果(每次 val 覆盖)
    # 三态 gate 的读数(每次 val 覆盖)。⚠️ 必须【分态看召回】:STOP 只占 0.46%,
    # 总准确率会被 SAME 完全主导 —— 一个"永远说 SAME"的退化模型也能拿到 ~84%。
    _GAUD = {}
    if args.dx_pool == 'off':
        _dx_t = _eos_t = None
    best_val = args.init_best; no_improve = 0
    best_dx = float("inf")          # 新发诊断的 val 池化损失,给 best_dx.pt 用
    # step 0 里发生的事很多(第一次取 batch = 首次触碰 5.6GB 的 mmap;第一次前向 = FSDP
    # all-gather + kernel autotune)。全挤在一条 print 之前的话,一旦卡住分不清卡在哪 ——
    # 踩过一次:25 分钟一步没出,不知道是 loader 还是 FSDP。三行 flush 打印就能定位。
    if is_main:
        print(f"[{args.tag}] 进训练循环,准备取第一个 batch…", flush=True)
    # ⚠️ 把【今天之后加的开关】的默认值显式写进 args,让新老 ckpt 的键集一致。
    #    否则:早训的臂 args 里根本没有这个键(读出来是 None),晚训的臂有且为默认值 ——
    #    语义相同但字面不等,任何"严格比较两个 ckpt 配置"的工具都会判它们不可配对。
    #    实测已经咬过一次:dt_positive_paired.py 拿 nt_pmean(None) vs nt_posonly(False) 直接断言失败。
    for _k, _v in (("dx_not_in_stream", False), ("lm_no_dx", False),
                   ("dt_positive_only", False), ("canonical_order", False),
                   ("dt_pos_mode", "off"), ("dt_pos_weight", 1.0),
                   ("gate", False), ("save_every", 0),
                   ("two_view_rho", -1.0), ("two_view_mode", "tail"),
                   ("no_two_view_dt", False), ("two_view_clamp_bucket", -1)):
        if not hasattr(args, _k):
            setattr(args, _k, _v)

    # ---- gate 的删失审计。gate 把删失机制整个拿掉了,前提是 transition 目标全是观测到的。
    #      这里【实测】跑一批,把还剩多少个带非零 cens 的受监督位置打出来 ——
    #      不能因为"删掉 dx/EOS 之后基本清空"就默认全部安全。
    if args.gate and is_main:
        _probe = _mk("train", 12345, 999)
        _probe.gate_cens_hit = _probe.gate_cens_bad = _probe.gate_cens_sup = 0
        for _i in range(min(400, len(_probe))):
            _probe.one_stay(_i, args.block)
        _hit, _bad, _sup = (_probe.gate_cens_hit, _probe.gate_cens_bad, _probe.gate_cens_sup)
        print("[%s] --gate 删失审计:受监督 transition %d 个 | 带非零 cens 的 %d 个 (%.4f%%) "
              "| 其中是 ADVANCE 的 %d 个"
              % (args.tag, _sup, _hit, 100.0 * _hit / max(_sup, 1), _bad), flush=True)
        # ⚠️ 判据【不是】"非零 cens 够少",而是"带非零 cens 的位置里没有 ADVANCE"。
        #    SAME 的下一个 token 同刻就在眼前、STOP 本身就是观测事件,两者都不会被删失;
        #    只有 ADVANCE("隔多久")才是会被删失的量。实测 3000 条住院 / 100 万个位置里
        #    带非零 cens 的 35 个【100% 是簇内 SAME】,ADVANCE 一个都没有。
        assert _bad == 0, \
            ("有 %d 个受监督的 ADVANCE 位置带着非零 cens —— gate 拿掉删失机制的前提被破坏了。"
             "必须显式处理(mask 掉,或查清帧里 cens 的语义是不是变了),不能默认安全。" % _bad)
        del _probe

    m.train(); t0 = time.time()
    for step in range(args.steps):
        if step < warmup:
            lr = args.lr * (step + 1) / warmup                   # linear warmup
        elif args.cosine:                                        # anneal: cosine lr -> lr_min across post-warmup
            _prog = (step - warmup) / max(1, args.steps - warmup)   # 0..1
            lr = args.lr_min + 0.5 * (args.lr - args.lr_min) * (1.0 + math.cos(math.pi * _prog))
        else:
            lr = args.lr                                         # constant (original behaviour)
        for pg in opt.param_groups:
            pg["lr"] = lr
        b = dl.get_batch(_bs)
        if step == 0 and is_main:
            print(f"[{args.tag}] 第一个 batch 取到了 {tuple(b['input_ids'].shape)},进前向…", flush=True)
        # Keep the clock in fp32. forward() builds the RoPE-on-time positions as cumsum(dt_inject.float()), so a
        # bf16 cast HERE rounds each gap BEFORE the cumsum and .float() cannot recover it: bf16's 8-bit mantissa
        # quantizes a 1-year gap (~525600 min) to the nearest ~4096 min (~2.8 days), shifting the rotary angle of
        # that event and every one after it. generate() already cumsums an fp32 source, so this also removes a
        # train/inference mismatch. dt is only consumed via .float() (RoPE cumsum + the Δt gate), never as a
        # backbone activation, so fp32 here costs nothing.
        dt_in = b["dt_inject"].float()                           # ALWAYS the real clock; dt_form (baked into
        core = m.module if hasattr(m, "module") else m
        # cand 的机制诊断按步开关(和下面日志块同一个条件)。⚠️ 所有 rank 一起开:
        # 判据只依赖 step,各 rank 相同,不会造成分支分歧;计算本身在 no_grad 里且无 collective。
        core._dx_diag_on = (args.dx_agg == "cand" and (step < 3 or step % 200 == 0))
        # ⚠️ head 4 的日志变量【无条件初始化】。下面的监控块条件是 args.dx_pool != "off",
        #    而赋值在 `elif dxp[0] is not None` 那一支 —— 两者不等价(delphi_time 走另一
        #    分支、dxp[0] 为 None 时走 else),不初始化就是 UnboundLocalError。
        #    今天已经栽过一次同型的(守卫里引用了还没加载的 ck)。
        ldxp, _dxw, _lcons = None, None, 0.0
        if args.delphi_time:                                     # GDN backbone + DELPHI time construction
            tl, dtl, h, dxl, _ = m(b["input_ids"], dt_in, age=b["age"])  # age-emb inside; no Δt-gate / RoPE-on-t
            lce = core.loss_ce(tl, b["tgt_token"])
            ldt = core.loss_dt_exponential(tl, b["age"], b["targets_age"], b["tgt_token"] != -100)  # exp NLL from lm logits
            ldx = torch.zeros((), device=dev)
            loss = lce + args.lambda_dt * ldt
        else:
            EM.set_dt(m, dt_in)                                  # the model at build) decides how to use it
            # ⚠️ 软替换参数【传进 forward】,不在外面调 —— FSDP 一返回就 reshard,
            #    外面碰 embed_tokens 会 "RuntimeError: 'weight' must be 2-D"。
            _vlen = (b["pad_mask"].sum(1).long() if "pad_mask" in b else None)
            tl, dtl, h, dxl, dxp = m(b["input_ids"], dt_in, dx_pos=b.get("dx_pos"),
                                     dx_soft_k=args.dx_soft_k, dx_soft_tau=args.dx_soft_tau,
                                     dx_soft_topk=args.dx_soft_topk, valid_len=_vlen)
            lce = core.loss_ce(tl, b["tgt_token"], class_weight=dx_class_weight, ban_ids=_lm_ban_t)
            # gate 臂用三态联合 NLL(分母统一 M_all);非 gate 臂照旧走删失 NLL。
            _ldt_of = (lambda _d: core.loss_transition(_d, b["tgt_dtbkt"], b["dt_loss_m"])) if args.gate \
                else (lambda _d: core.loss_dt_censored(_d, b["tgt_dtbkt"], b["cens"], b["dt_loss_m"],
                                                       pos_mode=args.dt_pos_mode,
                                                       pos_weight=args.dt_pos_weight))
            ldt = _ldt_of(dtl)
            _sw = None                                          # seen 降权,两个视图共用(下面 hoist 上来的)
            if args.dx_seen_w >= 0.0 and "dx_seen" in b and dxp is not None and dxp[0] is not None:
                _sw = torch.where(b["dx_seen"].bool(),
                                  torch.full_like(dxp[0][:, 0], args.dx_seen_w),
                                  torch.ones_like(dxp[0][:, 0]))
            if dxl is not None:                                 # P1: diagnosis aux head -- OPTIONAL (finalized off)
                ldx = core.loss_dx(dxl, b["dx_target"], b["at_dx"])
                loss = lce + args.lambda_dt * ldt + args.lambda_dx * ldx
            elif dxp[0] is not None:                            # head 4:池化主诊断头(一次性 CE)
                # ⚠️ lce 这里【不加权】(dx_class_weight 只在 --dx_loss_weight 时非 None,
                #    而下面 A-DXP-1 禁止两者同开)。整个双头方案的卖点就是 lm_head 的 CE
                #    保持干净:x8 加权破坏它的校准,生成时提前吐诊断然后 EOS,长度塌 33%。
                # ⚠️ _sw(17.0% 的样本主诊断已在前史出现过,"照抄"就能答对 —— 判据要看
                #    【新诊断】那一层)已经 hoist 到上面算好了,两个视图必须共用同一个权重。
                ldxp = core.loss_dx_pooled(dxp[0], b["dx_tok"], seen_w=_sw)
                # ---- rollout 视图:同一个真实主诊断,监督在【模型自己生成的前缀】上
                if len(dxp) > 2 and dxp[2] is not None:
                    lroll = core.loss_dx_pooled(dxp[2], b["dx_tok"], seen_w=_sw)
                    ldxp = ldxp + args.dx_roll_weight * lroll
                    if args.dx_roll_kl > 0:
                        # 双视图一致性:同一病人,真实轨迹和自生成轨迹上的诊断分布该一样。
                        # ⚠️ 方向是 KL(p_gold ‖ p_roll) —— gold 视图当教师且 detach,
                        #    别让 rollout 那边把 gold 拉过去(gold 是干净的那个)。
                        _pg = torch.softmax(dxp[0].float(), -1).detach()
                        _lr = torch.log_softmax(dxp[2].float(), -1)
                        _okk = (b["dx_tok"] >= 0).float()
                        _kl = (F.kl_div(_lr, _pg, reduction="none").sum(-1) * _okk).sum() \
                            / _okk.sum().clamp(min=1e-6)
                        ldxp = ldxp + args.dx_roll_kl * _kl
                ldx = ldxp.detach()                             # 复用现成的日志位
                loss = lce + args.lambda_dt * ldt + args.dx_pool_weight * ldxp
                _lcons = 0.0
                if args.dx_cons_weight > 0:
                    lcons = core.loss_dx_consistency(tl, dxp[0], b["dx_pos"], b["dx_tok"], tau=args.dx_cons_tau)
                    loss = loss + args.dx_cons_weight * lcons
                    _lcons = float(lcons.item())
                _dxw = dxp[1]                                   # (B,T) 注意力权重,给下面的日志
            else:
                ldx = torch.zeros((), device=dev)              # keep the log line + graph valid when dx off
                loss = lce + args.lambda_dt * ldt
            # ---- 双视图:第二趟的损失【结构和第一趟完全一样】,最后取【平均】。
            # ⚠️ 一定是 (L1+L2)/2 而不是 L1+L2。相加会让梯度尺度比单趟基线大一倍 ——
            #    那样 nd_cont / mp0 / mp50 三臂比的就不只是"腐蚀"这一件事,还混进了有效学习率。
            # ⚠️ ρ=0 时第二趟和第一趟输入逐位相同,但仍然【真的算一遍】:
            #    这才是算力匹配对照的定义(同样两趟 forward、同样的计算图深度和激活峰值)。
            _v2 = dxp[3] if (not args.delphi_time and dxp is not None and len(dxp) > 3) else None
            if _v2 is not None:
                _tl2, _dtl2, _dxp2 = _v2
                loss2 = core.loss_ce(_tl2, b["tgt_token"], class_weight=dx_class_weight,
                                     ban_ids=_lm_ban_t) + args.lambda_dt * _ldt_of(_dtl2)
                if _dxp2 is not None and dxp[0] is not None:
                    loss2 = loss2 + args.dx_pool_weight * core.loss_dx_pooled(
                        _dxp2, b["dx_tok"], seen_w=_sw)
                loss = 0.5 * (loss + loss2)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        m.clip_grad_norm_(1.0)
        opt.step()
        # ---- head 4 的两条监控。没有它们这个方案是死是活【看不出来】。
        if ldxp is not None and _dxw is not None and is_main and (step < 3 or step % 200 == 0):
            with torch.no_grad():
                # ① λ 定得对不对:一次性 CE 和"每条住院约 77 个 token 的 CE"的实测量级比。
                #    目标是让 λ·L_dx ≈ 8 个 token 的 CE(对齐旧帧每条 9.47 个诊断 token
                #    的监督密度)。开局把这个比值打出来,按它定 λ,不拍脑袋。
                _ntok = int((b["tgt_token"] != -100).sum().item())
                _nstay = int((b["dx_tok"] >= 0).sum().item())
                _per_tok = float(lce.item())
                _ratio = (args.dx_pool_weight * float(ldxp.item())) / max(_per_tok, 1e-9)
                # ② 注意力塌没塌。⚠️ 这条是【方案成立与否的判据】:如果注意力全落在
                #    最后一格,tied 模式就退化成和 x8 加权【一模一样】的东西(同一个位置、
                #    同一组 lm_head 行向量),而加权已知没用。要的是它均匀铺开 ->
                #    梯度打到范围内每个位置,这才是普通 next-token CE 给不了的信号。
                _w = _dxw.float()
                _n_eff = (_w > 0).sum(dim=1).clamp(min=1).float()      # 每行有效位置数
                _ent = -(_w.clamp(min=1e-9).log() * _w).sum(dim=1)     # 熵
                _unif = _n_eff.log()                                   # 均匀分布的熵
                _last = _w.gather(1, b["dx_pos"].clamp(min=1).unsqueeze(1) - 1).squeeze(1)
                # ③ 光看"熵接近均匀"【不足以】判死注意力:随机初始化的 W_q 本来就给近均匀
                #    的分布,分不清"学过但学成均匀"和"根本没在学"。所以再打三个量:
                #      ‖∇W_q‖  —— 有没有梯度流进去。恒 ~0 才是真没在学
                #      样本间方差 —— 不同住院的注意力模式一不一样。全一样 = 没在条件化
                #      α       —— 残差系数从 0 走到哪了。它是"池化分支到底有没有用"的
                #                 直接读数:一直贴着 0 说明模型自己选择不用池化
                _gq = 0.0
                _q = getattr(core, "dx_query", None)
                if _q is not None and _q.grad is not None:
                    _gq = float(_q.grad.norm().item())
                # cand 模式没有 dx_query,‖∇W_q‖ 恒 0 是【空读数】不是"没在学"。
                # 它的可学参数是 τ(和 free 模式下的 q_k),要看的是这两个的梯度。
                if args.dx_agg == "cand":
                    for _nm in ("dx_cand_q", "dx_tau"):
                        _pp = getattr(core, _nm, None)
                        if _pp is not None and _pp.grad is not None:
                            _gq = max(_gq, float(_pp.grad.norm().item()))
                # 按位置比较各样本的权重差异(只在共同有效的前缀上)
                _m = (_w > 0).float()
                # ⚠️ bs=1 时 std(dim=0) 是 nan(无偏估计除以 n-1=0)。实测每几步就撞一次
                #    (T=4096 桶的 bs 就是 1),打出来一片 nan 等于没这个诊断。
                _var = float("nan") if _w.shape[0] < 2 else \
                    float(((_w * _m).std(dim=0, unbiased=False) * _m.prod(dim=0)).sum().item())
                _al = float(core.dx_alpha.item()) if getattr(core, "dx_alpha", None) is not None else float("nan")
                print("[%s] step %d [dx_pool] L_dx %.4f (x%g) / L_ce %.4f = %.2f | "
                      "有主诊断 %d/%d | 注意力 熵/均匀 %.3f | 落在最后一格 %.1f%% | "
                      "‖∇W_q‖ %.2e | 样本间方差 %.2e | α %.4f"
                      % (args.tag, step + args.step_offset, float(ldxp.item()),
                         args.dx_pool_weight, _per_tok, _ratio, _nstay, b["dx_tok"].numel(),
                         float((_ent / _unif.clamp(min=1e-9)).mean().item()),
                         100 * float(_last.mean().item()), _gq, _var, _al), flush=True)
                if args.dx_agg == "cand":
                    _dg = getattr(core, "_dx_diag", None) or {}
                    # ⚠️ 同一行那个"熵/均匀"在 cand 模式下是对候选平均【之后】才算的熵,
                    #    每个候选各自很尖但指向不同位置时它也是 1.000 —— 别用它下结论。
                    print("[%s] step %d [cand] 单候选熵/均匀 %.4f | 候选间 TV(到共识) %.4f | τ %.3f"
                          "   ← 机制成立 = 前者降 且 后者升"
                          % (args.tag, step + args.step_offset,
                             _dg.get("ent_k", float("nan")), _dg.get("div_k", float("nan")),
                             _dg.get("tau", float("nan"))), flush=True)
                if args.dx_cons_weight > 0:
                    print("[%s] step %d [dx_cons] L_cons %.4f (x%g)"
                          % (args.tag, step + args.step_offset, _lcons, args.dx_cons_weight), flush=True)
        if is_main and (step % 50 == 0 or step == args.steps - 1):
            dtper = (time.time() - t0) / (step + 1)
            gstep = args.step_offset + step                      # global step (continue a prior curve)
            _pk = torch.cuda.max_memory_allocated() / 2**30       # 峰值显存(GiB),OOM 前的预警
            print(f"[{args.tag}] step {gstep:5d}/{args.step_offset + args.steps} | loss {loss.item():.3f} "
                  f"(ce {lce.item():.3f} dt {ldt.item():.3f} dx {ldx.item():.3f}) | {dtper:.2f}s/step"
                  f" | peak {_pk:.1f}G", flush=True)
            if _wb is not None:
                _wb.log({"train/loss": loss.item(), "train/ce": lce.item(), "train/dt": ldt.item(),
                         "train/dx": ldx.item(), "lr": lr, "s_per_step": dtper}, step=gstep)
        # P6: periodic VAL eval + BEST-VAL checkpoint + early stop. Collective (val_eval all-reduces,
        # state_dict is collective) -> ALL ranks enter and take the SAME break decision (vtot is reduced).
        if (step + 1) % args.eval_interval == 0:
            vce, vdt, vdx, vdxp_l, vdxp_new = _val_eval()
            vtot = vce + args.lambda_dt * vdt + args.lambda_dx * vdx
            improved = vtot < best_val - 1e-4
            best_val = min(best_val, vtot)
            no_improve = 0 if improved else no_improve + 1
            # ---- 双 checkpoint。
            # ⚠️ vtot = ce + λ_dt·dt 【对诊断头完全是盲的】。如果诊断能力比 next-token CE
            #    晚见顶,单存 best.pt 就是在用次优点做全部比较 —— 规则统一所以不破坏臂间
            #    可比性,但会整体低估。
            #    best.pt      按 vtot 选(和历史一致,不要改语义)
            #    best_dx.pt   按【新发诊断】的 val 池化损失选 —— 主张的核心是"没照抄前史
            #                 也能猜对",所以不用混了 16% 复读样本的全体口径。
            # ⚠️ 配置选择只许在 val 上做,test 最后只评一次。
            _dx_improved = (args.dx_pool != "off" and vdxp_new == vdxp_new  # 非 nan
                            and vdxp_new < best_dx - 1e-4)
            if _dx_improved:
                best_dx = vdxp_new
            # ---- 定期存盘(--save_every)。
            # ⚠️ 为什么需要它:热启动臂【从一个已经收敛的点出发】,同 LR 继续训 val 不可能再降,
            #    于是 improved / _dx_improved 双双永不为真 —— 一个 ckpt 都不会写,
            #    最终产物停在第一个评测点。gate 三臂实测就是这样:best.pt 卡在 step 11500
            #    (gate 只训了 500 步)、best_dx.pt 卡在 12000,而训练已经跑到 13700。
            # ⚠️ 更根本的一条:这三臂要测的是【自由生成时会不会停】,而 vtot = ce + λ_dt·dt
            #    是纯 TF 的量,对那件事完全是盲的。拿它选 checkpoint 只会把点选回热启动处。
            #    所以这类臂应当【固定步数 + 定期存盘】,选点交给下游的自由生成评测。
            _periodic = (args.save_every > 0
                         and (args.step_offset + step + 1) % args.save_every == 0)
            from torch.distributed.fsdp import StateDictType as _SDT, FullStateDictConfig as _FSC
            if improved or _dx_improved or _periodic:              # collective state_dict:全 rank 必须一起进
                with FSDP.state_dict_type(m, _SDT.FULL_STATE_DICT, _FSC(offload_to_cpu=True, rank0_only=True)):
                    _sd = m.state_dict()
                if is_main:
                    _pl = {"model": _sd, "args": vars(args),
                           "step": args.step_offset + step + 1, "val": vtot,
                           "val_dxpool_new": vdxp_new, "val_dxpool_all": vdxp_l}
                    if improved:
                        torch.save(_pl, os.path.join(args.out, f"{args.tag}_best.pt"))
                    if _dx_improved:
                        torch.save(_pl, os.path.join(args.out, f"{args.tag}_best_dx.pt"))
                    if _periodic:
                        # 带 step 的独立文件名:三臂按【同一步数】取权重才是 step-matched 对照,
                        # 而"各自的 best"是被一个对目标盲的判据选出来的,不可比。
                        torch.save(_pl, os.path.join(
                            args.out, f"{args.tag}_s{args.step_offset + step + 1}.pt"))
                        print("[%s] 定期存盘 step %d" % (args.tag, args.step_offset + step + 1),
                              flush=True)
            gstep1 = args.step_offset + step + 1                  # global step for this eval point
            if is_main:
                _dxs = (f" dxpool {vdxp_l:.3f}/新发 {vdxp_new:.3f}"
                        if args.dx_pool != "off" else "")
                print(f"[{args.tag}] step {gstep1} | VAL ce {vce:.3f} dt {vdt:.3f} dx {vdx:.3f}{_dxs} "
                      f"tot {vtot:.3f} | best {best_val:.3f} no_improve {no_improve}/{args.patience}",
                      flush=True)
                if _GAUD:
                    # ⚠️ 【必须分态看召回】。STOP 只占 0.46%,gate_acc 完全被 SAME 主导 ——
                    #    一个"永远说 SAME"的退化模型也能拿 ~84%,而它一步都不会停。
                    #    rec_stop 才是这一臂死活的判据。
                    print("[%s] step %d [gate] acc %.4f | P(same/adv/stop) %.3f/%.3f/%.3f "
                          "| 召回 same %.3f adv %.3f stop %.3f"
                          % (args.tag, gstep1, _GAUD.get("gate_acc", float("nan")),
                             _GAUD.get("p_same", float("nan")), _GAUD.get("p_advance", float("nan")),
                             _GAUD.get("p_stop", float("nan")), _GAUD.get("rec_same", float("nan")),
                             _GAUD.get("rec_advance", float("nan")), _GAUD.get("rec_stop", float("nan"))),
                          flush=True)
                if _AUD:
                    # ⚠️ 整体 CE 平【不代表】诊断/EOS 这些稀疏 token 没被改动 ——
                    #    它们在本次住院段里各占 0.36%/0.37%,概率膨胀会被平均掉。
                    #    tied head4 和一致性蒸馏直接改 lm_head 的诊断行,所以必须分开量。
                    print("[%s]   [TF校准] NLL 测量 %.3f / 诊断 %.3f / EOS %.3f | "
                          "全词表 P(诊断) %.4f  P(EOS) %.4f | Brier 诊断 %.4f EOS %.4f"
                          % (args.tag, _AUD.get("nll_obs", float("nan")),
                             _AUD.get("nll_dx", float("nan")), _AUD.get("nll_eos", float("nan")),
                             _AUD.get("p_dx_mass", float("nan")), _AUD.get("p_eos", float("nan")),
                             _AUD.get("brier_dx", float("nan")), _AUD.get("brier_eos", float("nan"))),
                          flush=True)
                if _wb is not None:
                    _wb.log({"val/ce": vce, "val/dt": vdt, "val/dx": vdx, "val/dxpool": vdxp_l, "val/dxpool_new": vdxp_new, "val/total": vtot,
                             "val/best_dx": best_dx,
                             "val/best": best_val}, step=gstep1)
            dist.barrier()
            if no_improve >= args.patience:                      # early stop -- all ranks break together
                if is_main:
                    print(f"[{args.tag}] EARLY STOP at step {step+1} (val plateaued {args.patience} evals)", flush=True)
                break
    # FSDP state_dict() is a COLLECTIVE -- every rank must call it or the allgather hangs (this is
    # exactly the NCCL timeout that killed the first M1/M2/Mr runs AFTER they trained to completion).
    from torch.distributed.fsdp import StateDictType, FullStateDictConfig
    cfg_sd = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
    with FSDP.state_dict_type(m, StateDictType.FULL_STATE_DICT, cfg_sd):
        sd = m.state_dict()                                  # all ranks participate; only rank0 gets tensors
    if is_main:
        ck = os.path.join(args.out, f"{args.tag}.pt")
        torch.save({"model": sd, "args": vars(args)}, ck)
        print(f"[{args.tag}] DONE -> {ck}", flush=True)
    if is_main and _wb is not None:
        _wb.finish()
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
