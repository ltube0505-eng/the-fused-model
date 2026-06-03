"""
推理阶段的 Attention Kernel (稀疏 softmax: sliding-window intra + stride-BLOCK inter)
==================================================================================

与训练 kernel 的对齐说明
------------------------
训练 kernel 用了"内部分块 + 窗口倍数"的 trick 来省显存:
    BLOCK       = 16 (或 32)   内部 KV 子块大小 (shared-mem 友好)
    WIN_BLOCKS  = 2  (或 1)    窗口倍数
    SUPER       = 32           语义 super-block = BLOCK * WIN_BLOCKS

它产生的**稀疏 mask 是按 SUPER=32 来的**:
    Intra 窗口长度        = SUPER = 32
    Inter stride          = SUPER = 32
    Inter lane 偏移        = q_abs % SUPER

所以推理 kernel 必须用 TRAIN_BLOCK = 32 (= SUPER)。
=========================================================================
稀疏 mask 表达 (用绝对位置 q_abs, k_abs):
  Intra:  q_abs - k_abs ∈ [0, TRAIN_BLOCK - 1]
  Inter:  k_abs < (q_abs // TRAIN_BLOCK) * TRAIN_BLOCK
          AND (k_abs % TRAIN_BLOCK) == (q_abs % TRAIN_BLOCK)
两部分边界相接、不重叠, 并集恰为 causal 子集。
=========================================================================

数值规范
--------
和训练 kernel 一致, 用"减 global_max"的两遍扫描:
  第一遍: 扫所有命中稀疏 mask 的 key, 求 global_max
  第二遍: 用 global_max 计算 expsum 与 o_numer
  最后归一: o = o_numer / expsum
fp32 累加, 输出 cast 回 q.dtype。
"""

import math
import torch
import triton
import triton.language as tl


# 训练 kernel 的语义 super-block 大小 = BLOCK * WIN_BLOCKS = 32
# 如果训练时改了 WIN_BLOCKS 或 BLOCK, 务必同步这里
TRAIN_BLOCK = 32


# =====================================================================
# Triton kernel
# =====================================================================
@triton.jit
def _infer_fwd_kernel(
    Q, K, V, Out,
    n_q: tl.constexpr,
    n_kv: tl.constexpr,
    past_len: tl.constexpr,
    d: tl.constexpr,
    dv: tl.constexpr,
    TRAIN_BLOCK: tl.constexpr,    # 训练 kernel 的语义 super-block 大小 (=32)
    BLOCK_Q: tl.constexpr,        # 本 program 处理多少个 q
    BLOCK_KV: tl.constexpr,       # KV 扫描块大小
    BLOCK_DV: tl.constexpr,
    NUM_KV_BLOCK: tl.constexpr,
):
    D_PAD: tl.constexpr = triton.next_power_of_2(d)
    d_mask_1d = tl.arange(0, D_PAD) < d

    off_bh = tl.program_id(0)
    off_qb = tl.program_id(1)
    off_dv = tl.program_id(2)

    qk_offset = off_bh * n_q  * d
    k_offset  = off_bh * n_kv * d
    v_offset  = off_bh * n_kv * dv
    o_offset  = off_bh * n_q  * dv

    # ── 本 program 负责的 q token (相对 + 绝对位置) ─────────
    q_local = off_qb * BLOCK_Q + tl.arange(0, BLOCK_Q)
    q_valid = q_local < n_q
    q_abs   = q_local + past_len                           # [BLOCK_Q]

    # 每个 q 在其所在 super-block 内的 lane, 以及它属于哪个 super-block
    t_abs      = q_abs % TRAIN_BLOCK                       # [BLOCK_Q]
    off_i_abs  = q_abs // TRAIN_BLOCK                      # [BLOCK_Q]

    # ── load q ─────────────────────────────────────────────
    q_ptrs = (
        Q + qk_offset
        + q_local[:, None] * d
        + tl.arange(0, D_PAD)[None, :]
    )
    q = tl.load(
        q_ptrs,
        mask=q_valid[:, None] & d_mask_1d[None, :],
        other=0.0,
    ).to(tl.float32)

    scale_d = 1.0 / tl.sqrt(float(d))

    dv_local = off_dv * BLOCK_DV + tl.arange(0, BLOCK_DV)
    dv_valid = dv_local < dv

    # ══════════════════════════════════════════════════════════
    # Pass 1: global_max
    # ══════════════════════════════════════════════════════════
    global_max = tl.full([BLOCK_Q], float("-inf"), dtype=tl.float32)

    for kv_start in tl.range(0, NUM_KV_BLOCK * BLOCK_KV, BLOCK_KV):
        kv_local = kv_start + tl.arange(0, BLOCK_KV)
        k_abs    = kv_local
        kv_valid = kv_local < n_kv

        # 稀疏 mask: intra ∪ inter
        diff      = q_abs[:, None] - k_abs[None, :]
        in_intra  = (diff >= 0) & (diff < TRAIN_BLOCK)
        in_inter  = (k_abs[None, :] < off_i_abs[:, None] * TRAIN_BLOCK) & \
                    ((k_abs[None, :] % TRAIN_BLOCK) == t_abs[:, None])
        sparse    = in_intra | in_inter
        keep      = sparse & kv_valid[None, :] & q_valid[:, None]

        k_trans_ptrs = (
            K + k_offset
            + kv_local[None, :] * d
            + tl.arange(0, D_PAD)[:, None]
        )
        k_trans = tl.load(
            k_trans_ptrs,
            mask=kv_valid[None, :] & d_mask_1d[:, None],
            other=0.0,
        ).to(tl.float32)

        qk = tl.dot(q, k_trans) * scale_d
        qk = tl.where(keep, qk, float("-inf"))

        block_max = tl.max(qk, axis=1)
        global_max = tl.maximum(global_max, block_max)

    # ══════════════════════════════════════════════════════════
    # Pass 2: expsum + o_numer
    # ══════════════════════════════════════════════════════════
    expsum  = tl.zeros([BLOCK_Q], dtype=tl.float32)
    o_numer = tl.zeros([BLOCK_Q, BLOCK_DV], dtype=tl.float32)

    for kv_start in tl.range(0, NUM_KV_BLOCK * BLOCK_KV, BLOCK_KV):
        kv_local = kv_start + tl.arange(0, BLOCK_KV)
        k_abs    = kv_local
        kv_valid = kv_local < n_kv

        diff      = q_abs[:, None] - k_abs[None, :]
        in_intra  = (diff >= 0) & (diff < TRAIN_BLOCK)
        in_inter  = (k_abs[None, :] < off_i_abs[:, None] * TRAIN_BLOCK) & \
                    ((k_abs[None, :] % TRAIN_BLOCK) == t_abs[:, None])
        sparse    = in_intra | in_inter
        keep      = sparse & kv_valid[None, :] & q_valid[:, None]

        k_trans_ptrs = (
            K + k_offset
            + kv_local[None, :] * d
            + tl.arange(0, D_PAD)[:, None]
        )
        k_trans = tl.load(
            k_trans_ptrs,
            mask=kv_valid[None, :] & d_mask_1d[:, None],
            other=0.0,
        ).to(tl.float32)

        qk = tl.dot(q, k_trans) * scale_d
        qk = tl.where(keep, qk, float("-inf"))

        qk_exp = tl.where(
            global_max[:, None] == float("-inf"),
            0.0,
            tl.exp(qk - global_max[:, None]),
        )

        expsum += tl.sum(qk_exp, axis=1)

        v_ptrs = (
            V + v_offset
            + kv_local[:, None] * dv
            + dv_local[None, :]
        )
        v = tl.load(
            v_ptrs,
            mask=kv_valid[:, None] & dv_valid[None, :],
            other=0.0,
        ).to(tl.float32)

        o_numer += tl.dot(qk_exp.to(v.dtype), v)

    safe_expsum = tl.where(expsum > 0, expsum, 1.0)
    o = o_numer / safe_expsum[:, None]
    o = tl.where(expsum[:, None] > 0, o, 0.0)

    o_ptrs = (
        Out + o_offset
        + q_local[:, None] * dv
        + dv_local[None, :]
    )
    tl.store(
        o_ptrs,
        o.to(Out.dtype.element_ty),
        mask=q_valid[:, None] & dv_valid[None, :],
    )


# =====================================================================
# Python 入口
# =====================================================================
def lightning_attn2_infer(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    past_len: int,
    train_block: int = TRAIN_BLOCK,
) -> torch.Tensor:
    """
    稀疏 attention (sliding-window intra + stride-BLOCK inter) 的推理实现。
    与训练 kernel lightning_attn2 (SUPER=32) 的稀疏 mask 完全一致, prefill + decode 通用。

    约定:
      - q/k/v 已完成 RoPE、GQA 的 repeat_kv (H 指 q_heads 数)
      - past_len = N_kv - N_q
      - train_block 必须等于训练 kernel 里的语义 super-block (= BLOCK * WIN_BLOCKS = 32)
      - 内部 fp32 累加, 输出 cast 回 q.dtype

    Returns:
      o : [B, H, N_q, Dv]
    """
    assert q.dim() == 4 and k.dim() == 4 and v.dim() == 4
    B, H, N_q, D = q.shape
    B2, H2, N_kv, D2 = k.shape
    B3, H3, N_kv2, Dv = v.shape
    assert B == B2 == B3, f"batch mismatch: {B}, {B2}, {B3}"
    assert H == H2 == H3, f"heads mismatch: {H}, {H2}, {H3} (记得 GQA repeat_kv)"
    assert D == D2,       f"head_dim mismatch: q D={D}, k D={D2}"
    assert N_kv == N_kv2, f"N_kv mismatch: k={N_kv}, v={N_kv2}"
    assert N_kv == past_len + N_q, (
        f"N_kv={N_kv} 不等于 past_len({past_len}) + N_q({N_q})"
    )
    assert past_len >= 0, f"past_len={past_len} 不能为负"

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()

    q_ = q.reshape(B * H, N_q,  D)
    k_ = k.reshape(B * H, N_kv, D)
    v_ = v.reshape(B * H, N_kv, Dv)
    o  = torch.empty((B * H, N_q, Dv), dtype=q.dtype, device=q.device)

    if N_q == 1:
        BLOCK_Q = 1
    elif N_q < 16:
        BLOCK_Q = triton.next_power_of_2(N_q)
    else:
        BLOCK_Q = 64
    BLOCK_KV = 64
    BLOCK_DV = triton.next_power_of_2(Dv)
    NUM_KV_BLOCK = triton.cdiv(N_kv, BLOCK_KV)

    grid = (B * H, triton.cdiv(N_q, BLOCK_Q), triton.cdiv(Dv, BLOCK_DV))

    _infer_fwd_kernel[grid](
        q_, k_, v_, o,
        n_q=N_q,
        n_kv=N_kv,
        past_len=past_len,
        d=D,
        dv=Dv,
        TRAIN_BLOCK=train_block,
        BLOCK_Q=BLOCK_Q,
        BLOCK_KV=BLOCK_KV,
        BLOCK_DV=BLOCK_DV,
        NUM_KV_BLOCK=NUM_KV_BLOCK,
    )

    return o.reshape(B, H, N_q, Dv)


# =====================================================================
# 参考实现
# =====================================================================
@torch.no_grad()
def _reference(q, k, v, past_len, train_block=TRAIN_BLOCK):
    B, H, N_q, D = q.shape
    _, _, N_kv, Dv = v.shape
    assert N_kv == past_len + N_q

    device = q.device
    q_abs = (torch.arange(N_q, device=device) + past_len).view(1, 1, N_q, 1)
    k_abs = torch.arange(N_kv, device=device).view(1, 1, 1, N_kv)

    t_abs     = q_abs % train_block
    off_i_abs = q_abs // train_block

    diff     = q_abs - k_abs
    in_intra = (diff >= 0) & (diff < train_block)
    in_inter = (k_abs < off_i_abs * train_block) & ((k_abs % train_block) == t_abs)
    sparse   = in_intra | in_inter

    scale = 1.0 / math.sqrt(D)
    qf, kf, vf = q.float(), k.float(), v.float()
    scores = torch.einsum("bhqd,bhkd->bhqk", qf, kf) * scale
    scores = scores.masked_fill(~sparse, float("-inf"))

    all_masked = torch.isinf(scores).all(dim=-1, keepdim=True)
    scores_safe = torch.where(all_masked, torch.zeros_like(scores), scores)
    probs = torch.softmax(scores_safe, dim=-1)
    probs = torch.where(all_masked, torch.zeros_like(probs), probs)

    out = torch.einsum("bhqk,bhkd->bhqd", probs, vf)
    return out.to(q.dtype)


# =====================================================================
# 自测
# =====================================================================
if __name__ == "__main__":
    if not torch.cuda.is_available():
        print("需要 CUDA。")
        raise SystemExit(0)

    torch.manual_seed(0)
    device = "cuda"
    dtype = torch.float32

    def run(N_q, past_len, B=2, H=4, D=64, Dv=64, tag=""):
        N_kv = past_len + N_q
        q = torch.randn(B, H, N_q,  D,  device=device, dtype=dtype)
        k = torch.randn(B, H, N_kv, D,  device=device, dtype=dtype)
        v = torch.randn(B, H, N_kv, Dv, device=device, dtype=dtype)
        o_ref = _reference(q, k, v, past_len)
        o_tri = lightning_attn2_infer(q, k, v, past_len)
        diff = (o_ref - o_tri).abs()
        print(f"[{tag:<28}] N_q={N_q:<4d} past={past_len:<5d} N_kv={N_kv:<5d} "
              f"max_err={diff.max().item():.2e}  mean_err={diff.mean().item():.2e}")

    print("=== decode 场景 (验证稀疏 mask 在 N_q=1 时正确) ===")
    run(1,   0,    tag="decode step 0")
    run(1,   1,    tag="decode step 1")
    run(1,   31,   tag="decode at 31 (super-block boundary)")
    run(1,   32,   tag="decode at 32 (new super-block)")
    run(1,   63,   tag="decode at 63")
    run(1,   64,   tag="decode at 64")
    run(1,   95,   tag="decode at 95")
    run(1,   96,   tag="decode at 96")
    run(1,   200,  tag="decode mid-seq")
    run(1,   1023, tag="decode long-seq")

    print("=== prefill 场景 (应与训练 forward 一致) ===")
    run(8,   0,    tag="prefill small")
    run(32,  0,    tag="prefill one-super-block")
    run(64,  0,    tag="prefill two-super-blocks")
    run(128, 0,    tag="prefill four-super-blocks")
    run(256, 0,    tag="prefill eight-super-blocks")
    run(200, 0,    tag="prefill odd-len")

    print("=== chunked prefill (跨 super-block 边界) ===")
    run(32,  32,   tag="chunk after 1 sblk")
    run(64,  64,   tag="chunk after 2 sblk")
    run(128, 128,  tag="chunk after 4 sblk")
    run(32,  200,  tag="chunk mid-seq")
    run(40,  16,   tag="chunk crossing sblk")
    run(80,  16,   tag="chunk crossing multi sblk")

    print("=== 非标准 head_dim (MLA-like) ===")
    run(1,   128,  D=192, Dv=128, tag="decode MLA-like")
    run(32,  0,    D=192, Dv=128, tag="prefill MLA-like")

    print("\n所有 max_err 应在 fp32 下 < 1e-5")