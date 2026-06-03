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
        Lse,                       # [b*h, n] float32
        b: tl.constexpr,
        h: tl.constexpr,
        n: tl.constexpr,
        d: tl.constexpr,
        e: tl.constexpr,
        BLOCK: tl.constexpr,        # 内部分块, 例如 32
        WIN_BLOCKS: tl.constexpr,   # 语义窗口 = WIN_BLOCKS * BLOCK
        NUM_BLOCK: tl.constexpr,
        BLOCK_MODEL: tl.constexpr,
):
    """
    Intra: 滑动窗口,语义长度 = WIN_BLOCKS*BLOCK,
           拆成 (WIN_BLOCKS+1) 个 sub-block, 每次只加载 BLOCK 个 K/V (online softmax 累加)
    Inter: 等价于原版 BLOCK=WIN_BLOCKS*BLOCK 的 stride 跳步,
           按 super-block 走, lane_offset 取决于 off_i % WIN_BLOCKS
    """
    off_bh = tl.program_id(0)
    off_i  = tl.program_id(1)
    off_e  = tl.program_id(2)

    qk_offset = off_bh * n * d
    v_offset  = off_bh * n * e
    o_offset  = off_bh * n * e
    e_offset  = off_e * BLOCK_MODEL
    e_idx     = e_offset + tl.arange(0, BLOCK_MODEL)
    valid_e   = e_idx < e

    off_block = tl.arange(0, BLOCK)
    q_global  = off_i * BLOCK + off_block              # [BLOCK]
    valid_q   = q_global < n

    # ---- 加载 q ----
    q = tl.load(
        Q + qk_offset + q_global[:, None] * d + tl.arange(0, d)[None, :],
        mask=valid_q[:, None], other=0.0,
    ).to(tl.float32)

    # ---- 在线 softmax 状态 ----
    running_max    = tl.full([BLOCK], float("-inf"), dtype=tl.float32)
    running_expsum = tl.zeros([BLOCK], dtype=tl.float32)
    o = tl.zeros([BLOCK, BLOCK_MODEL], dtype=tl.float32)

    # ---- inter 配置 ----
    SUPER = WIN_BLOCKS * BLOCK
    lane_offset_in_orig = (off_i % WIN_BLOCKS) * BLOCK    # 0, BLOCK, ...

    intra_start_block = off_i - WIN_BLOCKS                 # 可能为负
    if intra_start_block >= 0:
        num_super = intra_start_block // WIN_BLOCKS
    else:
        num_super = 0

    # =====================================================================
    # Intra: 滑动窗口, 拆成 WIN_BLOCKS+1 个 sub-block
    # =====================================================================
    for sb in tl.static_range(0, WIN_BLOCKS + 1):
        sub_id = off_i - WIN_BLOCKS + sb
        k_pos = sub_id * BLOCK + tl.arange(0, BLOCK)
        valid_ks = (k_pos >= 0) & (k_pos < n)
        k_safe = tl.where(valid_ks, k_pos, 0)

        K_sub = tl.load(
            K + qk_offset + k_safe[:, None] * d + tl.arange(0, d)[None, :],
            mask=valid_ks[:, None], other=0.0,
        ).to(tl.float32)
        V_sub = tl.load(
            V + v_offset + k_safe[:, None] * e + e_idx[None, :],
            mask=valid_ks[:, None] & valid_e[None, :], other=0.0,
        ).to(tl.float32)

        idx_sub = q_global[:, None] - k_pos[None, :]
        in_window = (idx_sub >= 0) & (idx_sub < SUPER) & valid_ks[None, :]

        qk_sub = tl.dot(q, tl.trans(K_sub)) / tl.sqrt(float(d))
        qk_sub = tl.where(in_window, qk_sub, float("-inf"))

        cur_max = tl.max(qk_sub, axis=1)  # [BLOCK_q]

        # ----- NaN-safe online softmax merge -----
        NEG_INF = float("-inf")
        is_first = running_max == NEG_INF  # 之前还没有任何合法 token
        is_empty = cur_max == NEG_INF  # 当前 sub-block 全被 mask

        # new_max: 优先用非 -inf 的; 都 -inf 时保持 -inf 但下面会处理
        new_max = tl.where(is_first, cur_max,
                           tl.where(is_empty, running_max,
                                    tl.maximum(running_max, cur_max)))

        # rescale: is_first 用 1; is_empty 用 1 (o 保持不变); 否则正常 exp
        rescale = tl.where(is_first | is_empty,
                           1.0,
                           tl.exp(running_max - new_max))

        # qk_exp: in_window=False 处 qk_sub=-inf, 减去 new_max(可能是 -inf) 会 NaN
        # 所以先把 new_max 里的 -inf 替换成 0 (反正这些 lane 的 qk_sub 也都是 -inf,
        # 我们接下来会把 qk_exp 显式置 0)
        safe_new_max = tl.where(new_max == NEG_INF, 0.0, new_max)
        qk_exp = tl.exp(qk_sub - safe_new_max[:, None])
        qk_exp = tl.where(in_window, qk_exp, 0.0)  # 显式置零防御

        cur_expsum = tl.sum(qk_exp, axis=1)

        o = o * rescale[:, None] + tl.dot(qk_exp, V_sub)
        running_expsum = running_expsum * rescale + cur_expsum
        running_max = new_max
    # =====================================================================
    # Inter: super-block 跳步 (lane-wise)
    # =====================================================================
    for J in range(0, num_super):
        k_pos    = J * SUPER + lane_offset_in_orig + off_block   # [BLOCK]
        valid_kj = (k_pos >= 0) & (k_pos < n)

        K_j = tl.load(
            K + qk_offset + k_pos[:, None] * d + tl.arange(0, d)[None, :],
            mask=valid_kj[:, None], other=0.0,
        ).to(tl.float32)
        V_j = tl.load(
            V + v_offset + k_pos[:, None] * e + e_idx[None, :],
            mask=valid_kj[:, None] & valid_e[None, :], other=0.0,
        ).to(tl.float32)

        qk_j = tl.sum(q * K_j, axis=1) / tl.sqrt(float(d))       # [BLOCK]
        qk_j = tl.where(valid_kj, qk_j, float("-inf"))

        new_max     = tl.maximum(running_max, qk_j)
        rescale     = tl.exp(running_max - new_max)
        exp_j       = tl.exp(qk_j - new_max)                     # [BLOCK]
        running_expsum = running_expsum * rescale + exp_j
        o = o * rescale[:, None] + exp_j[:, None] * V_j
        running_max = new_max

    # ---- Finalize ----
    safe_expsum = tl.where(running_expsum > 0, running_expsum, 1.0)
    o = o / safe_expsum[:, None]

    tl.store(
        Out + o_offset + q_global[:, None] * e + e_idx[None, :],
        o.to(Out.dtype.element_ty),
        mask=valid_q[:, None] & valid_e[None, :],
    )

    if off_e == 0:
        # 全 mask 的 query lane 写 0 而不是 -inf,避免 bwd 出 NaN
        lse_val = tl.where(
            running_expsum > 0,
            running_max + tl.log(tl.where(running_expsum > 0, running_expsum, 1.0)),
            0.0,
        )
        tl.store(
            Lse + off_bh * n + q_global,
            lse_val.to(tl.float32),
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
        Lse,                       # [b*h, n] float32
        b: tl.constexpr,
        h: tl.constexpr,
        n: tl.constexpr,
        d: tl.constexpr,
        e: tl.constexpr,
        BLOCK: tl.constexpr,        # 内部分块 (shared-mem 友好), 例如 32
        WIN_BLOCKS: tl.constexpr,   # 语义窗口 = WIN_BLOCKS * BLOCK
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

    Intra: 滑动窗口,语义长度 = WIN_BLOCKS*BLOCK,
           拆成 (WIN_BLOCKS+1) 个 sub-block,每次只加载 BLOCK 个 K/V
    Inter: 等价于原版 BLOCK=WIN_BLOCKS*BLOCK 的 stride 跳步,
           按 super-block 走,lane_offset 取决于 off_qb % WIN_BLOCKS
    """
    off_bh = tl.program_id(0)
    off_qb = tl.program_id(1)

    qk_offset = off_bh * n * d
    v_offset  = off_bh * n * e

    off_block = tl.arange(0, BLOCK)
    q_global  = off_qb * BLOCK + off_block             # [BLOCK]
    valid_q   = q_global < n

    # ---- 加载 q, do, lse ----
    q = tl.load(
        Q + qk_offset + q_global[:, None] * d + tl.arange(0, d)[None, :],
        mask=valid_q[:, None], other=0.0,
    ).to(tl.float32)
    do = tl.load(
        DO + v_offset + q_global[:, None] * e + tl.arange(0, e)[None, :],
        mask=valid_q[:, None], other=0.0,
    ).to(tl.float32)
    lse = tl.load(Lse + off_bh * n + q_global, mask=valid_q, other=0.0)   # [BLOCK]

    # ---- inter 配置:语义 super-block 大小 ----
    SUPER = WIN_BLOCKS * BLOCK
    lane_offset_in_orig = (off_qb % WIN_BLOCKS) * BLOCK    # 0, BLOCK, 2*BLOCK, ...

    # intra 覆盖到 sub_id ∈ [off_qb - WIN_BLOCKS, off_qb]
    # inter 处理在此之前的 super-block: J = 0 .. num_super-1
    intra_start_block = off_qb - WIN_BLOCKS                 # 可能为负
    if intra_start_block >= 0:
        num_super = intra_start_block // WIN_BLOCKS
    else:
        num_super = 0

    # =====================================================================
    # Pass 1: 计算 ds_global per query lane
    # =====================================================================
    ds_global = tl.zeros([BLOCK], dtype=tl.float32)

    # ---- (a) intra: WIN_BLOCKS+1 个 sub-block ----
    for sb in tl.static_range(0, WIN_BLOCKS + 1):
        sub_id   = off_qb - WIN_BLOCKS + sb
        k_pos    = sub_id * BLOCK + tl.arange(0, BLOCK)
        valid_ks = (k_pos >= 0) & (k_pos < n)
        k_safe   = tl.where(valid_ks, k_pos, 0)

        K_sub = tl.load(
            K + qk_offset + k_safe[:, None] * d + tl.arange(0, d)[None, :],
            mask=valid_ks[:, None], other=0.0,
        ).to(tl.float32)
        V_sub = tl.load(
            V + v_offset + k_safe[:, None] * e + tl.arange(0, e)[None, :],
            mask=valid_ks[:, None], other=0.0,
        ).to(tl.float32)

        idx_sub   = q_global[:, None] - k_pos[None, :]
        in_window = (idx_sub >= 0) & (idx_sub < SUPER) & valid_ks[None, :]

        qk_sub = tl.dot(q, tl.trans(K_sub)) / tl.sqrt(float(d))
        qk_sub = tl.where(in_window, qk_sub, float("-inf"))
        P_sub  = tl.where(in_window, tl.exp(qk_sub - lse[:, None]), 0.0)

        dP_sub = tl.dot(do, tl.trans(V_sub))
        ds_global += tl.sum(P_sub * dP_sub, axis=1)

    # ---- (b) inter: super-block 跳步 ----
    for J in range(0, num_super):
        k_pos    = J * SUPER + lane_offset_in_orig + off_block
        valid_kj = (k_pos >= 0) & (k_pos < n)

        K_j = tl.load(
            K + qk_offset + k_pos[:, None] * d + tl.arange(0, d)[None, :],
            mask=valid_kj[:, None], other=0.0,
        ).to(tl.float32)
        V_j = tl.load(
            V + v_offset + k_pos[:, None] * e + tl.arange(0, e)[None, :],
            mask=valid_kj[:, None], other=0.0,
        ).to(tl.float32)

        qk_j = tl.sum(q * K_j, axis=1) / tl.sqrt(float(d))
        qk_j = tl.where(valid_kj, qk_j, float("-inf"))
        P_j  = tl.where(valid_kj, tl.exp(qk_j - lse), 0.0)

        dPj  = tl.sum(do * V_j, axis=1)
        ds_global += P_j * dPj

    # =====================================================================
    # Pass 2: 用 ds_global 计算 dq, dk, dv
    # =====================================================================
    dq_accum = tl.zeros([BLOCK, d], dtype=tl.float32)

    # ---- (a) intra ----
    for sb in tl.static_range(0, WIN_BLOCKS + 1):
        sub_id   = off_qb - WIN_BLOCKS + sb
        k_pos    = sub_id * BLOCK + tl.arange(0, BLOCK)
        valid_ks = (k_pos >= 0) & (k_pos < n)
        k_safe   = tl.where(valid_ks, k_pos, 0)

        K_sub = tl.load(
            K + qk_offset + k_safe[:, None] * d + tl.arange(0, d)[None, :],
            mask=valid_ks[:, None], other=0.0,
        ).to(tl.float32)
        V_sub = tl.load(
            V + v_offset + k_safe[:, None] * e + tl.arange(0, e)[None, :],
            mask=valid_ks[:, None], other=0.0,
        ).to(tl.float32)

        idx_sub   = q_global[:, None] - k_pos[None, :]
        in_window = (idx_sub >= 0) & (idx_sub < SUPER) & valid_ks[None, :]

        qk_sub = tl.dot(q, tl.trans(K_sub)) / tl.sqrt(float(d))
        qk_sub = tl.where(in_window, qk_sub, float("-inf"))
        P_sub  = tl.where(in_window, tl.exp(qk_sub - lse[:, None]), 0.0)
        dP_sub = tl.dot(do, tl.trans(V_sub))

        d_attn_sub = P_sub * (dP_sub - ds_global[:, None])              # [BLOCK_q, BLOCK]

        # dq 累加 (一次性,一个 program 写,无需 atomic)
        dq_accum += tl.dot(d_attn_sub, K_sub) / tl.sqrt(float(d))

        # dk 累加 (多个 program 都可能写到同一 k 位置 → atomic)
        dk_contrib = tl.dot(tl.trans(d_attn_sub), q) / tl.sqrt(float(d))   # [BLOCK, d]
        tl.atomic_add(
            DK + qk_offset + k_safe[:, None] * d + tl.arange(0, d)[None, :],
            dk_contrib.to(DK.dtype.element_ty),
            mask=valid_ks[:, None],
        )

        # dv 累加
        dv_contrib = tl.dot(tl.trans(P_sub), do)                            # [BLOCK, e]
        tl.atomic_add(
            DV + v_offset + k_safe[:, None] * e + tl.arange(0, e)[None, :],
            dv_contrib.to(DV.dtype.element_ty),
            mask=valid_ks[:, None],
        )

    # ---- (b) inter ----
    for J in range(0, num_super):
        k_pos    = J * SUPER + lane_offset_in_orig + off_block
        valid_kj = (k_pos >= 0) & (k_pos < n)

        K_j = tl.load(
            K + qk_offset + k_pos[:, None] * d + tl.arange(0, d)[None, :],
            mask=valid_kj[:, None], other=0.0,
        ).to(tl.float32)
        V_j = tl.load(
            V + v_offset + k_pos[:, None] * e + tl.arange(0, e)[None, :],
            mask=valid_kj[:, None], other=0.0,
        ).to(tl.float32)

        qk_j = tl.sum(q * K_j, axis=1) / tl.sqrt(float(d))
        qk_j = tl.where(valid_kj, qk_j, float("-inf"))
        P_j  = tl.where(valid_kj, tl.exp(qk_j - lse), 0.0)                # [BLOCK]

        dPj      = tl.sum(do * V_j, axis=1)
        d_attn_j = P_j * (dPj - ds_global)                                # [BLOCK]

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

    # ---- 写回 dq ----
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

        assert d >= 16, f"head dim d={d} must be >= 16 for tl.dot"
        assert e >= 16, f"value dim e={e} must be >= 16 for tl.dot"

        o   = torch.empty((b, h, n, e), dtype=q.dtype, device=q.device)
        lse = torch.empty((b * h, n),   dtype=torch.float32, device=q.device)

        BLOCK       = 32          # 内部分块,shared-mem 友好
        WIN_BLOCKS  = 2           # 语义窗口 = 32*2 = 64,等价原版 BLOCK=64
        NUM_BLOCK   = triton.cdiv(n, BLOCK)
        BLOCK_MODEL = min(triton.next_power_of_2(e), 32)
        NUM_E_BLOCK = triton.cdiv(e, BLOCK_MODEL)

        _fwd_kernel[(b * h, NUM_BLOCK, NUM_E_BLOCK)](
            q, k, v, o, lse,
            b, h, n, d, e,
            BLOCK=BLOCK, WIN_BLOCKS=WIN_BLOCKS,
            NUM_BLOCK=NUM_BLOCK, BLOCK_MODEL=BLOCK_MODEL,
        )

        ctx.save_for_backward(q, k, v, lse)
        ctx.BLOCK = BLOCK
        ctx.WIN_BLOCKS = WIN_BLOCKS
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, lse = ctx.saved_tensors
        BLOCK      = ctx.BLOCK
        WIN_BLOCKS = ctx.WIN_BLOCKS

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
            BLOCK=BLOCK, WIN_BLOCKS=WIN_BLOCKS, NUM_BLOCK=NUM_BLOCK,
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