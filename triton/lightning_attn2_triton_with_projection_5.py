import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Forward kernel — query block 维度并行
#
# Attention 模式:
#   Intra (sliding window): 对 query q_global, 关注 k_pos ∈ [q_global-BLOCK+1, q_global]
#                           固定窗口长度 BLOCK, 跨越当前 block 和上一 block。
#   Inter (stride=BLOCK):    对 query lane t, 关注 k_pos = j*BLOCK + t,
#                           j = 0 .. off_i - 1。
#
# 两部分边界相接、不重叠:
#   inter 最近一个 key  = (off_i-1)*BLOCK + t = q_global - BLOCK
#   intra 最早一个 key  = q_global - BLOCK + 1
# ---------------------------------------------------------------------------

@triton.jit
def _fwd_kernel(
        Q,
        K,
        V,
        Out,
        Lse,                 # [b*h, n] float32, log-sum-exp per token
        b: tl.constexpr,
        h: tl.constexpr,
        n: tl.constexpr,
        d: tl.constexpr,
        e: tl.constexpr,
        BLOCK: tl.constexpr,
        NUM_BLOCK: tl.constexpr,
        BLOCK_MODEL: tl.constexpr,
):
    # program_id(0): batch * head
    # program_id(1): query block index  off_i
    # program_id(2): output feature block (沿 e 维度切分)
    off_bh = tl.program_id(0)
    off_i  = tl.program_id(1)
    off_e  = tl.program_id(2)

    qk_offset = off_bh * n * d
    v_offset  = off_bh * n * e
    o_offset  = off_bh * n * e
    e_offset  = off_e * BLOCK_MODEL
    e_idx     = e_offset + tl.arange(0, BLOCK_MODEL)
    valid_e   = e_idx < e

    off_block = tl.arange(0, BLOCK)                    # local idx t
    q_global  = off_i * BLOCK + off_block              # [BLOCK]
    valid_q   = q_global < n

    # ------ Load Q for current block ------
    q = tl.load(
        Q + qk_offset + q_global[:, None] * d + tl.arange(0, d)[None, :],
        mask=valid_q[:, None], other=0.0,
    ).to(tl.float32)

    # =====================================================================
    # Intra-block: sliding window of length BLOCK, ending at q_global
    # 加载 [上一 block, 当前 block] 共 2*BLOCK 个 K/V, 用 mask 选窗口
    # =====================================================================
    win_off  = tl.arange(0, 2 * BLOCK)                 # 0 .. 2*BLOCK-1
    # 全局 key 位置:从 (off_i - 1)*BLOCK 开始, 长度 2*BLOCK
    k_win_pos = (off_i - 1) * BLOCK + win_off          # [2*BLOCK]
    valid_kw  = (k_win_pos >= 0) & (k_win_pos < n)

    # 安全索引 (避免负数索引产生 UB; 用 mask 屏蔽即可)
    k_win_safe = tl.where(valid_kw, k_win_pos, 0)

    K_win = tl.load(
        K + qk_offset + k_win_safe[:, None] * d + tl.arange(0, d)[None, :],
        mask=valid_kw[:, None], other=0.0,
    ).to(tl.float32)
    V_win = tl.load(
        V + v_offset + k_win_safe[:, None] * e + e_idx[None, :],
        mask=valid_kw[:, None] & valid_e[None, :], other=0.0,
    ).to(tl.float32)

    # 窗口 mask: q_global - k_pos ∈ [0, BLOCK-1]
    idx_win   = q_global[:, None] - k_win_pos[None, :]                    # [BLOCK_q, 2*BLOCK]
    in_window = (idx_win >= 0) & (idx_win < BLOCK) & valid_kw[None, :]

    qk = tl.dot(q, tl.trans(K_win)) / tl.sqrt(float(d))                    # [BLOCK_q, 2*BLOCK]
    qk = tl.where(in_window, qk, float("-inf"))

    running_max    = tl.max(qk, axis=1)                                    # [BLOCK_q]
    qk_exp         = tl.exp(qk - running_max[:, None])
    running_expsum = tl.sum(qk_exp, axis=1)                                # [BLOCK_q]
    o = tl.dot(qk_exp, V_win)                                              # [BLOCK_q, BLOCK_MODEL]

    # =====================================================================
    # Inter-block: stride=BLOCK, lane-wise
    # =====================================================================
    for j in range(0, off_i):
        k_pos    = j * BLOCK + off_block                                   # [BLOCK]
        valid_kj = k_pos < n

        K_j = tl.load(
            K + qk_offset + k_pos[:, None] * d + tl.arange(0, d)[None, :],
            mask=valid_kj[:, None], other=0.0,
        ).to(tl.float32)
        V_j = tl.load(
            V + v_offset + k_pos[:, None] * e + e_idx[None, :],
            mask=valid_kj[:, None] & valid_e[None, :], other=0.0,
        ).to(tl.float32)

        qk_j  = tl.sum(q * K_j, axis=1) / tl.sqrt(float(d))                # [BLOCK]
        qk_j  = tl.where(valid_kj, qk_j, float("-inf"))

        new_max     = tl.maximum(running_max, qk_j)
        rescale     = tl.exp(running_max - new_max)
        exp_j       = tl.exp(qk_j - new_max)                               # [BLOCK]
        new_expsum  = running_expsum * rescale + exp_j

        o = o * rescale[:, None] + exp_j[:, None] * V_j

        running_max    = new_max
        running_expsum = new_expsum

    # ------ Finalize ------
    # 越界 query lane 的 running_expsum 可能为 0/NaN, 用 where 防止 0 除产生 NaN
    safe_expsum = tl.where(running_expsum > 0, running_expsum, 1.0)
    o = o / safe_expsum[:, None]

    tl.store(
        Out + o_offset + q_global[:, None] * e + e_idx[None, :],
        o.to(Out.dtype.element_ty),
        mask=valid_q[:, None] & valid_e[None, :],
    )

    if off_e == 0:
        lse = running_max + tl.log(safe_expsum)
        tl.store(
            Lse + off_bh * n + q_global,
            lse.to(tl.float32),
            mask=valid_q,
        )

# ---------------------------------------------------------------------------
# Backward kernel — 与 fwd 对齐:
#   Intra: 滑动窗口 (跨 prev + curr block, 长度 2*BLOCK, 用 mask 选窗口)
#   Inter: stride=BLOCK lane-wise
# ---------------------------------------------------------------------------

@triton.jit
def _bwd_kernel(
        Q, K, V,
        DO,
        DQ, DK, DV,
        Lse,                 # [b*h, n] float32
        b: tl.constexpr,
        h: tl.constexpr,
        n: tl.constexpr,
        d: tl.constexpr,
        e: tl.constexpr,
        BLOCK: tl.constexpr,
        NUM_BLOCK: tl.constexpr,
):
    """
    softmax 概率 P_j = exp(qk_j - lse[q_global])
    反传:
      dP_j     = do · v_j
      ds       = sum_j P_j * dP_j           (per query lane)
      d_attn_j = P_j * (dP_j - ds)
      dq      += sum_j d_attn_j * k_j / sqrt(d)
      dk_j    += d_attn_j * q / sqrt(d)
      dv_j    += P_j * do
    """
    off_bh = tl.program_id(0)
    off_qb = tl.program_id(1)

    qk_offset = off_bh * n * d
    v_offset  = off_bh * n * e

    off_block = tl.arange(0, BLOCK)
    q_global  = off_qb * BLOCK + off_block             # [BLOCK]
    valid_q   = q_global < n

    q = tl.load(
        Q + qk_offset + q_global[:, None] * d + tl.arange(0, d)[None, :],
        mask=valid_q[:, None], other=0.0,
    ).to(tl.float32)
    do = tl.load(
        DO + v_offset + q_global[:, None] * e + tl.arange(0, e)[None, :],
        mask=valid_q[:, None], other=0.0,
    ).to(tl.float32)
    lse = tl.load(Lse + off_bh * n + q_global, mask=valid_q, other=0.0)    # [BLOCK]

    # =====================================================================
    # Pass 1: 计算 ds_global per query lane
    # =====================================================================

    # ---- (a) intra (sliding window across prev + curr block) ----
    win_off    = tl.arange(0, 2 * BLOCK)
    k_win_pos  = (off_qb - 1) * BLOCK + win_off
    valid_kw   = (k_win_pos >= 0) & (k_win_pos < n)
    k_win_safe = tl.where(valid_kw, k_win_pos, 0)

    K_win = tl.load(
        K + qk_offset + k_win_safe[:, None] * d + tl.arange(0, d)[None, :],
        mask=valid_kw[:, None], other=0.0,
    ).to(tl.float32)
    V_win = tl.load(
        V + v_offset + k_win_safe[:, None] * e + tl.arange(0, e)[None, :],
        mask=valid_kw[:, None], other=0.0,
    ).to(tl.float32)

    idx_win   = q_global[:, None] - k_win_pos[None, :]
    in_window = (idx_win >= 0) & (idx_win < BLOCK) & valid_kw[None, :]

    qk_win = tl.dot(q, tl.trans(K_win)) / tl.sqrt(float(d))                # [BLOCK_q, 2*BLOCK]
    qk_win = tl.where(in_window, qk_win, float("-inf"))
    P_win  = tl.where(in_window, tl.exp(qk_win - lse[:, None]), 0.0)       # [BLOCK_q, 2*BLOCK]

    dP_win    = tl.dot(do, tl.trans(V_win))                                # [BLOCK_q, 2*BLOCK]
    ds_global = tl.sum(P_win * dP_win, axis=1)                             # [BLOCK_q]

    # ---- (b) inter (stride=BLOCK) ----
    for jb in range(0, off_qb):
        k_pos    = jb * BLOCK + off_block
        valid_kj = k_pos < n

        K_j = tl.load(
            K + qk_offset + k_pos[:, None] * d + tl.arange(0, d)[None, :],
            mask=valid_kj[:, None], other=0.0,
        ).to(tl.float32)
        V_j = tl.load(
            V + v_offset + k_pos[:, None] * e + tl.arange(0, e)[None, :],
            mask=valid_kj[:, None], other=0.0,
        ).to(tl.float32)

        qk_j  = tl.sum(q * K_j, axis=1) / tl.sqrt(float(d))
        qk_j  = tl.where(valid_kj, qk_j, float("-inf"))
        P_j   = tl.where(valid_kj, tl.exp(qk_j - lse), 0.0)                # [BLOCK]

        dPj   = tl.sum(do * V_j, axis=1)
        ds_global += P_j * dPj

    # =====================================================================
    # Pass 2: 用 ds_global 计算 dq, dk, dv
    # =====================================================================

    # ---- (a) intra ----
    d_attn_win = P_win * (dP_win - ds_global[:, None])                     # [BLOCK_q, 2*BLOCK]
    dq_accum   = tl.dot(d_attn_win, K_win) / tl.sqrt(float(d))             # [BLOCK_q, d]

    # dk_win[k,:] += sum_t d_attn_win[t,k] * q[t,:] / sqrt(d)
    dk_win_contrib = tl.dot(tl.trans(d_attn_win), q) / tl.sqrt(float(d))   # [2*BLOCK, d]
    tl.atomic_add(
        DK + qk_offset + k_win_safe[:, None] * d + tl.arange(0, d)[None, :],
        dk_win_contrib.to(DK.dtype.element_ty),
        mask=valid_kw[:, None],
    )
    # dv_win[k,:] += sum_t P_win[t,k] * do[t,:]
    dv_win_contrib = tl.dot(tl.trans(P_win), do)                           # [2*BLOCK, e]
    tl.atomic_add(
        DV + v_offset + k_win_safe[:, None] * e + tl.arange(0, e)[None, :],
        dv_win_contrib.to(DV.dtype.element_ty),
        mask=valid_kw[:, None],
    )

    # ---- (b) inter (lane-wise) ----
    for jb in range(0, off_qb):
        k_pos    = jb * BLOCK + off_block
        valid_kj = k_pos < n

        K_j = tl.load(
            K + qk_offset + k_pos[:, None] * d + tl.arange(0, d)[None, :],
            mask=valid_kj[:, None], other=0.0,
        ).to(tl.float32)
        V_j = tl.load(
            V + v_offset + k_pos[:, None] * e + tl.arange(0, e)[None, :],
            mask=valid_kj[:, None], other=0.0,
        ).to(tl.float32)

        qk_j  = tl.sum(q * K_j, axis=1) / tl.sqrt(float(d))
        qk_j  = tl.where(valid_kj, qk_j, float("-inf"))
        P_j   = tl.where(valid_kj, tl.exp(qk_j - lse), 0.0)                # [BLOCK]

        dPj      = tl.sum(do * V_j, axis=1)
        d_attn_j = P_j * (dPj - ds_global)                                 # [BLOCK]

        dq_accum += d_attn_j[:, None] * K_j / tl.sqrt(float(d))

        tl.atomic_add(
            DK + qk_offset + k_pos[:, None] * d + tl.arange(0, d)[None, :],
            (d_attn_j[:, None] * q / tl.sqrt(float(d))).to(DK.dtype.element_ty),
            mask=valid_kj[:, None],
        )
        tl.atomic_add(
            DV + v_offset + k_pos[:, None] * e + tl.arange(0, e)[None, :],
            (P_j[:, None] * do).to(DV.dtype.element_ty),
            mask=valid_kj[:, None],
        )

    # 写回 dq
    tl.store(
        DQ + qk_offset + q_global[:, None] * d + tl.arange(0, d)[None, :],
        dq_accum.to(DQ.dtype.element_ty),
        mask=valid_q[:, None],
    )


# ---------------------------------------------------------------------------
# Autograd Function
# ---------------------------------------------------------------------------

class LightningAttention2(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v):
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()

        b, h, n, d = q.shape
        e = v.shape[-1]

        # Triton tl.dot 要求 reduction 维 >= 16; 这里 fwd 用到 d (intra qk),
        # bwd 还要用到 e (dP = do · V^T)
        assert d >= 16, f"head dim d={d} must be >= 16 for tl.dot"
        assert e >= 16, f"value dim e={e} must be >= 16 for tl.dot"
        o   = torch.empty((b, h, n, e), dtype=q.dtype, device=q.device)
        lse = torch.empty((b * h, n),   dtype=torch.float32, device=q.device)

        BLOCK       = 32
        NUM_BLOCK   = triton.cdiv(n, BLOCK)
        BLOCK_MODEL = min(triton.next_power_of_2(e), 32)
        NUM_E_BLOCK = triton.cdiv(e, BLOCK_MODEL)

        _fwd_kernel[(b * h, NUM_BLOCK, NUM_E_BLOCK)](
            q, k, v, o, lse,
            b, h, n, d, e,
            BLOCK=BLOCK, NUM_BLOCK=NUM_BLOCK, BLOCK_MODEL=BLOCK_MODEL,
        )

        ctx.save_for_backward(q, k, v, lse)
        ctx.BLOCK = BLOCK

        return o


    @staticmethod
    def backward(ctx, do):
        q, k, v, lse = ctx.saved_tensors
        BLOCK = ctx.BLOCK

        q  = q.contiguous()
        k  = k.contiguous()
        v  = v.contiguous()
        do = do.contiguous()

        b, h, n, d = q.shape
        e          = v.shape[-1]
        NUM_BLOCK  = triton.cdiv(n, BLOCK)

        dq = torch.zeros_like(q)
        dk = torch.zeros_like(k)
        dv = torch.zeros_like(v)

        _bwd_kernel[(b * h, NUM_BLOCK)](
            q, k, v, do, dq, dk, dv,
            lse,
            b, h, n, d, e,
            BLOCK=BLOCK, NUM_BLOCK=NUM_BLOCK,
        )

        return dq, dk, dv


def lightning_attn2(q, k, v):
    """
    Lightning Attention 2: sliding-window intra + stride-BLOCK inter.

    Intra-block:  sliding window of length BLOCK, ending at each query position.
    Inter-block:  sparse stride=BLOCK — query at lane t attends to keys at
                  positions j*BLOCK + t for all prior blocks j.

    q, k: [b, h, n, d]
    v   : [b, h, n, e]
    """
    return LightningAttention2.apply(q, k, v)