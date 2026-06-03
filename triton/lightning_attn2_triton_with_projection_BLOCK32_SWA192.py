import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Forward kernel — query block 维度并行
#
# 配置 W3 (消融实验): SWA=192, stride=64, BLOCK=32
# ---------------------------------------------------------------------------
# 与 lightning_attn2_triton_with_projection_BLOCK32_SWA128.py (SWA=128, stride=64)
# 唯一差异是 WIN_BLOCKS 由 4 改为 6,即把滑动窗口从 128 扩展到 192。
# STRIDE_BLOCKS=2 不变,所以 inter stride 仍为 64。
#
# 核心参数:
#   BLOCK         = 32     硬件块
#   WIN_BLOCKS    = 6      → SWA 窗口 = 32*6 = 192 (6 个硬件块)
#   STRIDE_BLOCKS = 2      → inter stride / lane 模数 = 32*2 = 64
#   要求:WIN_BLOCKS 必须是 STRIDE_BLOCKS 的整数倍 (6/2=3),否则边界对不齐。
#
# 稀疏 mask (按绝对位置 q, k):
#   Intra (sliding window): q - k ∈ [0, 192)
#   Inter (stride=64):      k ≤ q - 192  AND  (k % 64) == (q % 64)
#   两部分边界相接、不重叠,并集为 causal 子集。
#   (已在纯 Python 上对 q ∈ [0, 2048) 全数验证 0 重叠/0 遗漏/0 多余。)
#
# 几何 (推导 num_super):
#   query block off_i, lane t_block ∈ [0, BLOCK)
#   q_global = off_i * BLOCK + t_block
#   设 lane_offset = (off_i % STRIDE_BLOCKS) * BLOCK ∈ {0, BLOCK}
#   inter 命中 k = J * SUPER_STRIDE + lane_offset + t_block
#   要求 q - k ≥ WIN_BLOCKS*BLOCK,得:
#       num_super = max(0, (off_i - WIN_BLOCKS) // STRIDE_BLOCKS + 1)
#                                                      when off_i ≥ WIN_BLOCKS
#                 = 0                                  otherwise
#   等价于通用形式:max(0, off_i // STRIDE_BLOCKS - WIN_BLOCKS // STRIDE_BLOCKS + 1)
#
# 命中数 (n=2048):
#   q ≈ 191:   intra=192, inter=0    总=192
#   q = 1023:  intra=192, inter≈13   总≈205
#   q = 2047:  intra=192, inter≈29   总≈221
# ---------------------------------------------------------------------------

@triton.jit
def _fwd_kernel(
        Q,
        K,
        V,
        Out,
        Lse,                            # [b*h, n] float32
        b: tl.constexpr,
        h: tl.constexpr,
        n: tl.constexpr,
        d: tl.constexpr,
        e: tl.constexpr,
        BLOCK: tl.constexpr,            # 内部分块 (硬件块), 例如 32
        WIN_BLOCKS: tl.constexpr,       # SWA 窗口 = WIN_BLOCKS * BLOCK
        STRIDE_BLOCKS: tl.constexpr,    # inter stride / lane 模数 = STRIDE_BLOCKS * BLOCK
        NUM_BLOCK: tl.constexpr,
        BLOCK_MODEL: tl.constexpr,
):
    """
    Intra: 滑动窗口,语义长度 = WIN_BLOCKS*BLOCK = 192,
           拆成 (WIN_BLOCKS+1) = 7 个 sub-block, 每次只加载 BLOCK = 32 个 K/V
           (online softmax 累加)
    Inter: stride = STRIDE_BLOCKS*BLOCK = 64 的 lane-wise 跳步,
           lane_offset = (off_i % STRIDE_BLOCKS) * BLOCK ∈ {0, 32}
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

    # ---- 几何配置 ----
    WIN_LEN: tl.constexpr      = WIN_BLOCKS * BLOCK             # SWA 语义窗口 (= 192)
    SUPER_STRIDE: tl.constexpr = STRIDE_BLOCKS * BLOCK          # inter stride (= 64)
    lane_offset_in_orig = (off_i % STRIDE_BLOCKS) * BLOCK       # 0 或 BLOCK

    # inter 处理 k ≤ q - WIN_LEN 的 super-block
    if off_i >= WIN_BLOCKS:
        num_super = (off_i - WIN_BLOCKS) // STRIDE_BLOCKS + 1
    else:
        num_super = 0

    # =====================================================================
    # Intra: 滑动窗口, 拆成 WIN_BLOCKS+1 = 7 个 sub-block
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
        in_window = (idx_sub >= 0) & (idx_sub < WIN_LEN) & valid_ks[None, :]

        qk_sub = tl.dot(q, tl.trans(K_sub)) / tl.sqrt(float(d))
        qk_sub = tl.where(in_window, qk_sub, float("-inf"))

        cur_max = tl.max(qk_sub, axis=1)  # [BLOCK_q]

        # ----- NaN-safe online softmax merge -----
        NEG_INF = float("-inf")
        is_first = running_max == NEG_INF  # 之前还没有任何合法 token
        is_empty = cur_max == NEG_INF      # 当前 sub-block 全被 mask

        new_max = tl.where(is_first, cur_max,
                           tl.where(is_empty, running_max,
                                    tl.maximum(running_max, cur_max)))

        rescale = tl.where(is_first | is_empty,
                           1.0,
                           tl.exp(running_max - new_max))

        safe_new_max = tl.where(new_max == NEG_INF, 0.0, new_max)
        qk_exp = tl.exp(qk_sub - safe_new_max[:, None])
        qk_exp = tl.where(in_window, qk_exp, 0.0)

        cur_expsum = tl.sum(qk_exp, axis=1)

        o = o * rescale[:, None] + tl.dot(qk_exp, V_sub)
        running_expsum = running_expsum * rescale + cur_expsum
        running_max = new_max

    # =====================================================================
    # Inter: super-block 跳步 (lane-wise),stride = SUPER_STRIDE = 64
    # =====================================================================
    for J in range(0, num_super):
        k_pos    = J * SUPER_STRIDE + lane_offset_in_orig + off_block   # [BLOCK]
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
#   Intra: 滑动窗口 (长度 = WIN_BLOCKS*BLOCK = 192, 拆成 WIN_BLOCKS+1 = 7 个 sub-block)
#   Inter: stride = STRIDE_BLOCKS*BLOCK = 64, lane-wise
# ---------------------------------------------------------------------------

@triton.jit
def _bwd_kernel(
        Q, K, V,
        DO,
        DQ, DK, DV,
        Lse,                            # [b*h, n] float32
        b: tl.constexpr,
        h: tl.constexpr,
        n: tl.constexpr,
        d: tl.constexpr,
        e: tl.constexpr,
        BLOCK: tl.constexpr,            # 硬件块, 例如 32
        WIN_BLOCKS: tl.constexpr,       # SWA 窗口 = WIN_BLOCKS * BLOCK
        STRIDE_BLOCKS: tl.constexpr,    # inter stride / lane 模数 = STRIDE_BLOCKS * BLOCK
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

    # ---- 几何配置 ----
    WIN_LEN: tl.constexpr      = WIN_BLOCKS * BLOCK
    SUPER_STRIDE: tl.constexpr = STRIDE_BLOCKS * BLOCK
    lane_offset_in_orig = (off_qb % STRIDE_BLOCKS) * BLOCK

    if off_qb >= WIN_BLOCKS:
        num_super = (off_qb - WIN_BLOCKS) // STRIDE_BLOCKS + 1
    else:
        num_super = 0

    # =====================================================================
    # Pass 1: 计算 ds_global per query lane
    # =====================================================================
    ds_global = tl.zeros([BLOCK], dtype=tl.float32)

    # ---- (a) intra: WIN_BLOCKS+1 = 7 个 sub-block ----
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
        in_window = (idx_sub >= 0) & (idx_sub < WIN_LEN) & valid_ks[None, :]

        qk_sub = tl.dot(q, tl.trans(K_sub)) / tl.sqrt(float(d))
        qk_sub = tl.where(in_window, qk_sub, float("-inf"))
        P_sub  = tl.where(in_window, tl.exp(qk_sub - lse[:, None]), 0.0)

        dP_sub = tl.dot(do, tl.trans(V_sub))
        ds_global += tl.sum(P_sub * dP_sub, axis=1)

    # ---- (b) inter: super-block 跳步 ----
    for J in range(0, num_super):
        k_pos    = J * SUPER_STRIDE + lane_offset_in_orig + off_block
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
        in_window = (idx_sub >= 0) & (idx_sub < WIN_LEN) & valid_ks[None, :]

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
        k_pos    = J * SUPER_STRIDE + lane_offset_in_orig + off_block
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

        BLOCK         = 32          # 硬件块
        WIN_BLOCKS    = 6           # SWA 窗口 = 32*6 = 192
        STRIDE_BLOCKS = 2           # inter stride / lane 模数 = 32*2 = 64
        # 边界对齐要求:WIN_BLOCKS 必须是 STRIDE_BLOCKS 的整数倍
        assert WIN_BLOCKS % STRIDE_BLOCKS == 0, \
            f"WIN_BLOCKS ({WIN_BLOCKS}) must be a multiple of STRIDE_BLOCKS ({STRIDE_BLOCKS})"

        NUM_BLOCK   = triton.cdiv(n, BLOCK)
        BLOCK_MODEL = min(triton.next_power_of_2(e), 32)
        NUM_E_BLOCK = triton.cdiv(e, BLOCK_MODEL)

        _fwd_kernel[(b * h, NUM_BLOCK, NUM_E_BLOCK)](
            q, k, v, o, lse,
            b, h, n, d, e,
            BLOCK=BLOCK,
            WIN_BLOCKS=WIN_BLOCKS,
            STRIDE_BLOCKS=STRIDE_BLOCKS,
            NUM_BLOCK=NUM_BLOCK,
            BLOCK_MODEL=BLOCK_MODEL,
        )

        ctx.save_for_backward(q, k, v, lse)
        ctx.BLOCK         = BLOCK
        ctx.WIN_BLOCKS    = WIN_BLOCKS
        ctx.STRIDE_BLOCKS = STRIDE_BLOCKS
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, lse = ctx.saved_tensors
        BLOCK         = ctx.BLOCK
        WIN_BLOCKS    = ctx.WIN_BLOCKS
        STRIDE_BLOCKS = ctx.STRIDE_BLOCKS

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
            BLOCK=BLOCK,
            WIN_BLOCKS=WIN_BLOCKS,
            STRIDE_BLOCKS=STRIDE_BLOCKS,
            NUM_BLOCK=NUM_BLOCK,
        )

        return dq, dk, dv


def lightning_attn2(q, k, v):
    """
    Lightning Attention 2: sliding-window intra + stride-stride inter (W3 配置)

    Intra:  sliding window of length WIN_BLOCKS*BLOCK = 192 (覆盖 q-k ∈ [0, 192))
    Inter:  stride = STRIDE_BLOCKS*BLOCK = 64,query lane t (= q % 64) 关注 keys
            at positions j*64 + t for prior super-blocks j (k ≤ q - 192)

    q, k: [b, h, n, d]
    v   : [b, h, n, e]
    """
    return LightningAttention2.apply(q, k, v)