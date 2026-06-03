"""
Lightning Attention v2 + Linear Completion + Gated Fusion
  with per-head-per-token block decay  —  FULL TRITON FORWARD + BACKWARD
==========================================================================

v5 改动:
  - softmax 分支反向: 从用户上传文件 _bwd_kernel 原样移植 (sliding window + stride inter)
  - linear 分支反向: 沿用 v4 (dq_lin / dk_lin / dv_lin / ds / dgate)
  - 反向最终路径:  softmax kernel + 4 个 linear kernel, 全部 atomic_add 到同一份 dq/dk/dv

调用接口:
  lightning_attn2_fused(q, k, v, s, g)
    q, k:  [b, h, n, d]
    v:     [b, h, n, e]
    s:     [b, h, n]   per-head-per-token decay rate (≥0, = softplus(W_s x + b_s))
    g:     [b, h]      per-head raw logits (= W_g x + b_g)
"""

import torch
import triton
import triton.language as tl
import torch.nn.functional as F


# ===========================================================================
# Forward kernels (沿用 v4)
# ===========================================================================

@triton.jit
def _log_gamma_kernel(
    S, LogGamma,
    n: tl.constexpr, BLOCK: tl.constexpr, NUM_BLOCK: tl.constexpr,
):
    off_bh = tl.program_id(0)
    off_i  = tl.program_id(1)
    pos = off_i * BLOCK + tl.arange(0, BLOCK)
    valid = pos < n
    s = tl.load(S + off_bh * n + pos, mask=valid, other=0.0).to(tl.float32)
    log_g = -tl.sum(tl.where(valid, s, 0.0))
    tl.store(LogGamma + off_bh * NUM_BLOCK + off_i, log_g)


@triton.jit
def _linear_prefix_kernel(
    K, V, LogGamma, S_all_blocks,
    n: tl.constexpr, d: tl.constexpr, e: tl.constexpr,
    BLOCK: tl.constexpr, NUM_BLOCK: tl.constexpr, BLOCK_E: tl.constexpr,
):
    off_bh = tl.program_id(0)
    off_e  = tl.program_id(1)
    e_idx   = off_e * BLOCK_E + tl.arange(0, BLOCK_E)
    valid_e = e_idx < e
    d_idx   = tl.arange(0, d)

    kv_off  = off_bh * n * d
    v_off   = off_bh * n * e
    out_off = off_bh * (NUM_BLOCK + 1) * d * e

    S_state = tl.zeros((d, BLOCK_E), dtype=tl.float32)
    tl.store(S_all_blocks + out_off + 0 * d * e + d_idx[:, None] * e + e_idx[None, :],
             S_state, mask=valid_e[None, :])

    for i in range(0, NUM_BLOCK):
        gamma_i = tl.exp(tl.load(LogGamma + off_bh * NUM_BLOCK + i))
        block_contrib = tl.zeros((d, BLOCK_E), dtype=tl.float32)
        for t in range(0, BLOCK):
            pos = i * BLOCK + t
            valid_t = pos < n
            k_row = tl.load(K + kv_off + pos * d + d_idx, mask=valid_t, other=0.0).to(tl.float32)
            v_row = tl.load(V + v_off + pos * e + e_idx, mask=valid_t & valid_e, other=0.0).to(tl.float32)
            block_contrib += k_row[:, None] * v_row[None, :]
        S_state = gamma_i * S_state + block_contrib
        tl.store(S_all_blocks + out_off + (i + 1) * d * e + d_idx[:, None] * e + e_idx[None, :],
                 S_state, mask=valid_e[None, :])


@triton.jit
def _fwd_kernel_fused(
    Q, K, V, Gate, LogGamma, S_all_blocks,
    Out, OLinRaw, Lse,
    n: tl.constexpr, d: tl.constexpr, e: tl.constexpr,
    BLOCK: tl.constexpr, NUM_BLOCK: tl.constexpr, BLOCK_MODEL: tl.constexpr,
):
    off_bh = tl.program_id(0)
    off_i  = tl.program_id(1)
    off_e  = tl.program_id(2)

    qk_off  = off_bh * n * d
    v_off   = off_bh * n * e
    sall_off = off_bh * (NUM_BLOCK + 1) * d * e

    e_idx     = off_e * BLOCK_MODEL + tl.arange(0, BLOCK_MODEL)
    valid_e   = e_idx < e
    off_block = tl.arange(0, BLOCK)
    q_global  = off_i * BLOCK + off_block
    valid_q   = q_global < n
    d_idx     = tl.arange(0, d)

    q = tl.load(Q + qk_off + q_global[:, None] * d + d_idx[None, :],
                mask=valid_q[:, None], other=0.0).to(tl.float32)

    # ===== softmax intra (sliding window) =====
    win_off    = tl.arange(0, 2 * BLOCK)
    k_win_pos  = (off_i - 1) * BLOCK + win_off
    valid_kw   = (k_win_pos >= 0) & (k_win_pos < n)
    k_win_safe = tl.where(valid_kw, k_win_pos, 0)

    K_win = tl.load(K + qk_off + k_win_safe[:, None] * d + d_idx[None, :],
                    mask=valid_kw[:, None], other=0.0).to(tl.float32)
    V_win = tl.load(V + v_off + k_win_safe[:, None] * e + e_idx[None, :],
                    mask=valid_kw[:, None] & valid_e[None, :], other=0.0).to(tl.float32)

    idx_win   = q_global[:, None] - k_win_pos[None, :]
    in_window = (idx_win >= 0) & (idx_win < BLOCK) & valid_kw[None, :]

    qk = tl.dot(q, tl.trans(K_win)) / tl.sqrt(float(d))
    qk = tl.where(in_window, qk, float("-inf"))
    running_max    = tl.max(qk, axis=1)
    qk_exp         = tl.exp(qk - running_max[:, None])
    running_expsum = tl.sum(qk_exp, axis=1)
    o_soft = tl.dot(qk_exp, V_win)

    # ===== softmax inter + qSlane 累积 =====
    qSlane = tl.zeros((BLOCK, BLOCK_MODEL), dtype=tl.float32)
    for j in range(0, off_i):
        k_pos    = j * BLOCK + off_block
        valid_kj = k_pos < n

        K_j = tl.load(K + qk_off + k_pos[:, None] * d + d_idx[None, :],
                      mask=valid_kj[:, None], other=0.0).to(tl.float32)
        V_j = tl.load(V + v_off + k_pos[:, None] * e + e_idx[None, :],
                      mask=valid_kj[:, None] & valid_e[None, :], other=0.0).to(tl.float32)

        qk_j = tl.sum(q * K_j, axis=1) / tl.sqrt(float(d))
        qk_j = tl.where(valid_kj, qk_j, float("-inf"))

        new_max     = tl.maximum(running_max, qk_j)
        rescale     = tl.exp(running_max - new_max)
        exp_j       = tl.exp(qk_j - new_max)
        new_expsum  = running_expsum * rescale + exp_j
        o_soft = o_soft * rescale[:, None] + exp_j[:, None] * V_j
        running_max    = new_max
        running_expsum = new_expsum

        gamma_j  = tl.exp(tl.load(LogGamma + off_bh * NUM_BLOCK + j))
        qk_j_raw = tl.sum(q * K_j, axis=1)
        qk_j_raw = tl.where(valid_kj, qk_j_raw, 0.0)
        qSlane   = gamma_j * qSlane + qk_j_raw[:, None] * V_j

    safe_expsum = tl.where(running_expsum > 0, running_expsum, 1.0)
    o_softmax = o_soft / safe_expsum[:, None]

    S_all = tl.load(S_all_blocks + sall_off + off_i * d * e + d_idx[:, None] * e + e_idx[None, :],
                    mask=valid_e[None, :], other=0.0)
    qS_all = tl.dot(q, S_all)
    o_lin  = qS_all - qSlane

    tl.store(OLinRaw + off_bh * n * e + q_global[:, None] * e + e_idx[None, :],
             o_lin.to(OLinRaw.dtype.element_ty),
             mask=valid_q[:, None] & valid_e[None, :])

    g = tl.load(Gate + off_bh).to(tl.float32)
    g = tl.minimum(tl.maximum(g, -5.0), 5.0)
    sp = 1.0 / (1.0 + tl.exp(-g))
    o_final = o_softmax + 2.0 * sp * o_lin

    tl.store(Out + off_bh * n * e + q_global[:, None] * e + e_idx[None, :],
             o_final.to(Out.dtype.element_ty),
             mask=valid_q[:, None] & valid_e[None, :])

    if off_e == 0:
        lse = running_max + tl.log(safe_expsum)
        tl.store(Lse + off_bh * n + q_global, lse.to(tl.float32), mask=valid_q)


# ===========================================================================
# Backward — softmax 分支 (从用户上传文件 _bwd_kernel 原样移植)
# 唯一调整: 使用 atomic_add 写 dq, 因为后续 linear 分支也要往同一 dq 累加
# ===========================================================================

@triton.jit
def _bwd_softmax_kernel(
    Q, K, V,
    DO,
    DQ, DK, DV,
    Lse,
    n: tl.constexpr, d: tl.constexpr, e: tl.constexpr,
    BLOCK: tl.constexpr, NUM_BLOCK: tl.constexpr,
):
    """
    softmax 概率 P_j = exp(qk_j - lse[q_global])
    反传:
      dP_j     = do · v_j
      ds       = sum_j P_j * dP_j           (per query lane, 这里的 ds 是 softmax 内部 ds, 不是 decay rate)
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
    q_global  = off_qb * BLOCK + off_block
    valid_q   = q_global < n

    q = tl.load(
        Q + qk_offset + q_global[:, None] * d + tl.arange(0, d)[None, :],
        mask=valid_q[:, None], other=0.0,
    ).to(tl.float32)
    do = tl.load(
        DO + v_offset + q_global[:, None] * e + tl.arange(0, e)[None, :],
        mask=valid_q[:, None], other=0.0,
    ).to(tl.float32)
    lse = tl.load(Lse + off_bh * n + q_global, mask=valid_q, other=0.0)

    # ============= Pass 1: 计算 ds_softmax per query lane =============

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

    qk_win = tl.dot(q, tl.trans(K_win)) / tl.sqrt(float(d))
    qk_win = tl.where(in_window, qk_win, float("-inf"))
    P_win  = tl.where(in_window, tl.exp(qk_win - lse[:, None]), 0.0)

    dP_win    = tl.dot(do, tl.trans(V_win))
    ds_softmax = tl.sum(P_win * dP_win, axis=1)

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
        P_j   = tl.where(valid_kj, tl.exp(qk_j - lse), 0.0)

        dPj   = tl.sum(do * V_j, axis=1)
        ds_softmax += P_j * dPj

    # ============= Pass 2: dq, dk, dv =============

    # ---- (a) intra ----
    d_attn_win = P_win * (dP_win - ds_softmax[:, None])
    dq_accum   = tl.dot(d_attn_win, K_win) / tl.sqrt(float(d))

    dk_win_contrib = tl.dot(tl.trans(d_attn_win), q) / tl.sqrt(float(d))
    tl.atomic_add(
        DK + qk_offset + k_win_safe[:, None] * d + tl.arange(0, d)[None, :],
        dk_win_contrib.to(DK.dtype.element_ty),
        mask=valid_kw[:, None],
    )
    dv_win_contrib = tl.dot(tl.trans(P_win), do)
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
        P_j   = tl.where(valid_kj, tl.exp(qk_j - lse), 0.0)

        dPj      = tl.sum(do * V_j, axis=1)
        d_attn_j = P_j * (dPj - ds_softmax)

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

    # 写回 dq —— 使用 atomic_add 而非 store, 因为 linear 分支也写 dq
    tl.atomic_add(
        DQ + qk_offset + q_global[:, None] * d + tl.arange(0, d)[None, :],
        dq_accum.to(DQ.dtype.element_ty),
        mask=valid_q[:, None],
    )


# ===========================================================================
# Backward — Linear 分支 (沿用 v4)
# ===========================================================================

@triton.jit
def _bwd_dq_lin_kernel(
    Q, K, V, Gate, LogGamma, DO, S_all_blocks,
    DQ_lin,
    n: tl.constexpr, d: tl.constexpr, e: tl.constexpr,
    BLOCK: tl.constexpr, NUM_BLOCK: tl.constexpr, BLOCK_E: tl.constexpr,
):
    off_bh = tl.program_id(0)
    off_i  = tl.program_id(1)
    off_e  = tl.program_id(2)

    qk_off   = off_bh * n * d
    v_off    = off_bh * n * e
    sall_off = off_bh * (NUM_BLOCK + 1) * d * e
    e_idx    = off_e * BLOCK_E + tl.arange(0, BLOCK_E)
    valid_e  = e_idx < e
    d_idx    = tl.arange(0, d)
    off_blk  = tl.arange(0, BLOCK)
    q_pos    = off_i * BLOCK + off_blk
    valid_q  = q_pos < n

    do = tl.load(DO + v_off + q_pos[:, None] * e + e_idx[None, :],
                 mask=valid_q[:, None] & valid_e[None, :], other=0.0).to(tl.float32)
    g = tl.load(Gate + off_bh).to(tl.float32)
    g = tl.minimum(tl.maximum(g, -5.0), 5.0)
    sp = 1.0 / (1.0 + tl.exp(-g))
    do_eff = (2.0 * sp) * do

    S_all = tl.load(S_all_blocks + sall_off + off_i * d * e + d_idx[:, None] * e + e_idx[None, :],
                    mask=valid_e[None, :], other=0.0)
    dq_from_all = tl.dot(do_eff, tl.trans(S_all))

    dqlane = tl.zeros((BLOCK, d), dtype=tl.float32)
    for j in range(0, off_i):
        gamma_j = tl.exp(tl.load(LogGamma + off_bh * NUM_BLOCK + j))
        k_pos    = j * BLOCK + off_blk
        valid_kj = k_pos < n
        K_j = tl.load(K + qk_off + k_pos[:, None] * d + d_idx[None, :],
                      mask=valid_kj[:, None], other=0.0).to(tl.float32)
        V_j = tl.load(V + v_off + k_pos[:, None] * e + e_idx[None, :],
                      mask=valid_kj[:, None] & valid_e[None, :], other=0.0).to(tl.float32)
        alpha_j = tl.sum(do_eff * V_j, axis=1)
        alpha_j = tl.where(valid_kj, alpha_j, 0.0)
        dqlane  = gamma_j * dqlane + alpha_j[:, None] * K_j

    dq_contrib = dq_from_all - dqlane

    tl.atomic_add(
        DQ_lin + qk_off + q_pos[:, None] * d + d_idx[None, :],
        dq_contrib.to(DQ_lin.dtype.element_ty),
        mask=valid_q[:, None],
    )


@triton.jit
def _bwd_dkdv_lin_kernel(
    Q, K, V, Gate, LogGamma, DO,
    DK_lin, DV_lin, T_full,
    n: tl.constexpr, d: tl.constexpr, e: tl.constexpr,
    BLOCK: tl.constexpr, NUM_BLOCK: tl.constexpr, BLOCK_E: tl.constexpr,
    SAVE_T: tl.constexpr,
):
    off_bh   = tl.program_id(0)
    off_lane = tl.program_id(1)
    off_e    = tl.program_id(2)

    qk_off = off_bh * n * d
    v_off  = off_bh * n * e
    e_idx  = off_e * BLOCK_E + tl.arange(0, BLOCK_E)
    valid_e = e_idx < e
    d_idx  = tl.arange(0, d)

    g = tl.load(Gate + off_bh).to(tl.float32)
    g = tl.minimum(tl.maximum(g, -5.0), 5.0)
    sp_head = 1.0 / (1.0 + tl.exp(-g))

    T      = tl.zeros((d, BLOCK_E), dtype=tl.float32)
    T_lane = tl.zeros((d, BLOCK_E), dtype=tl.float32)

    for i in range(NUM_BLOCK - 1, -1, -1):
        if i < NUM_BLOCK - 1:
            pos = i * BLOCK + off_lane
            valid_p = pos < n
            k_t = tl.load(K + qk_off + pos * d + d_idx,
                          mask=valid_p, other=0.0).to(tl.float32)
            v_t = tl.load(V + v_off + pos * e + e_idx,
                          mask=valid_p & valid_e, other=0.0).to(tl.float32)
            diff = T - T_lane
            dk_t = tl.sum(diff * v_t[None, :], axis=1)
            dv_t = tl.sum(diff * k_t[:, None], axis=0)

            tl.atomic_add(
                DK_lin + qk_off + pos * d + d_idx,
                dk_t.to(DK_lin.dtype.element_ty),
                mask=valid_p,
            )
            tl.atomic_add(
                DV_lin + v_off + pos * e + e_idx,
                dv_t.to(DV_lin.dtype.element_ty),
                mask=valid_p & valid_e,
            )

        gamma_i = tl.exp(tl.load(LogGamma + off_bh * NUM_BLOCK + i))
        T = gamma_i * T
        T_lane = gamma_i * T_lane

        for tt in range(0, BLOCK):
            p = i * BLOCK + tt
            valid_pp = p < n
            q_row = tl.load(Q + qk_off + p * d + d_idx,
                            mask=valid_pp, other=0.0).to(tl.float32)
            do_row = tl.load(DO + v_off + p * e + e_idx,
                             mask=valid_pp & valid_e, other=0.0).to(tl.float32)
            do_eff_row = (2.0 * sp_head) * do_row
            T += q_row[:, None] * do_eff_row[None, :]
            if tt == off_lane:
                T_lane += q_row[:, None] * do_eff_row[None, :]

        if SAVE_T and (i - 1) >= 0:
            if off_lane == 0:
                tl.store(
                    T_full + off_bh * NUM_BLOCK * d * e
                           + (i - 1) * d * e
                           + d_idx[:, None] * e + e_idx[None, :],
                    T,
                    mask=valid_e[None, :],
                )


@triton.jit
def _bwd_ds_kernel(
    S_all_blocks, T_full, LogGamma, DLogGamma,
    n: tl.constexpr, d: tl.constexpr, e: tl.constexpr,
    NUM_BLOCK: tl.constexpr, BLOCK_E: tl.constexpr,
):
    off_bh = tl.program_id(0)
    off_i  = tl.program_id(1)
    off_e  = tl.program_id(2)
    if off_i == 0:
        return

    sall_off = off_bh * (NUM_BLOCK + 1) * d * e
    t_off    = off_bh * NUM_BLOCK * d * e
    e_idx    = off_e * BLOCK_E + tl.arange(0, BLOCK_E)
    valid_e  = e_idx < e
    d_idx    = tl.arange(0, d)

    S_all = tl.load(S_all_blocks + sall_off + off_i * d * e + d_idx[:, None] * e + e_idx[None, :],
                    mask=valid_e[None, :], other=0.0)
    T = tl.load(T_full + t_off + (off_i - 1) * d * e + d_idx[:, None] * e + e_idx[None, :],
                mask=valid_e[None, :], other=0.0)
    contrib = tl.sum(S_all * T)
    tl.atomic_add(DLogGamma + off_bh * NUM_BLOCK + off_i, contrib)


@triton.jit
def _bwd_dgate_kernel(
    OLinRaw, DO, Gate, DGate,
    n: tl.constexpr, e: tl.constexpr, BLOCK: tl.constexpr,
):
    off_bh = tl.program_id(0)
    off_n  = tl.program_id(1)
    pos = off_n * BLOCK + tl.arange(0, BLOCK)
    valid = pos < n
    e_idx = tl.arange(0, e)

    o_lin = tl.load(OLinRaw + off_bh * n * e + pos[:, None] * e + e_idx[None, :],
                    mask=valid[:, None], other=0.0).to(tl.float32)
    do    = tl.load(DO + off_bh * n * e + pos[:, None] * e + e_idx[None, :],
                    mask=valid[:, None], other=0.0).to(tl.float32)
    g = tl.load(Gate + off_bh).to(tl.float32)
    g = tl.minimum(tl.maximum(g, -5.0), 5.0)
    sig = 1.0 / (1.0 + tl.exp(-g))
    inner = tl.sum(o_lin * do, axis=1)
    dg = 2.0 * sig * (1.0 - sig) * inner
    dg_sum = tl.sum(tl.where(valid, dg, 0.0), axis=0)
    tl.atomic_add(DGate + off_bh, dg_sum.to(DGate.dtype.element_ty))


# ===========================================================================
# Autograd Function — full Triton forward + backward
# ===========================================================================
class LightningAttn2Fused(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, s, gate, monitor=False):
        q, k, v, s, gate = [x.contiguous() for x in (q, k, v, s, gate)]
        b, h, n, d = q.shape
        e = v.shape[-1]
        assert d >= 16 and e >= 16
        assert gate.shape == (b, h), "per-head gate must have shape [b, h]"

        BLOCK = 64
        NUM_BLOCK = triton.cdiv(n, BLOCK)
        BLOCK_MODEL = min(triton.next_power_of_2(e), 32)
        NUM_E_BLOCK = triton.cdiv(e, BLOCK_MODEL)
        BLOCK_E = 32

        s_flat    = s.view(b * h, n).contiguous()
        gate_flat = gate.view(b * h).contiguous()

        log_gamma = torch.empty((b * h, NUM_BLOCK), dtype=torch.float32, device=q.device)
        _log_gamma_kernel[(b * h, NUM_BLOCK)](
            s_flat, log_gamma, n=n, BLOCK=BLOCK, NUM_BLOCK=NUM_BLOCK,
        )

        S_all = torch.zeros((b * h, NUM_BLOCK + 1, d, e), dtype=torch.float32, device=q.device)
        _linear_prefix_kernel[(b * h, triton.cdiv(e, BLOCK_E))](
            k, v, log_gamma, S_all,
            n=n, d=d, e=e, BLOCK=BLOCK, NUM_BLOCK=NUM_BLOCK, BLOCK_E=BLOCK_E,
        )

        o         = torch.empty((b, h, n, e), dtype=q.dtype, device=q.device)
        o_lin_raw = torch.empty((b * h, n, e), dtype=torch.float32, device=q.device)
        lse       = torch.empty((b * h, n), dtype=torch.float32, device=q.device)

        _fwd_kernel_fused[(b * h, NUM_BLOCK, NUM_E_BLOCK)](
            q, k, v, gate_flat, log_gamma, S_all, o, o_lin_raw, lse,
            n, d, e, BLOCK=BLOCK, NUM_BLOCK=NUM_BLOCK, BLOCK_MODEL=BLOCK_MODEL,
        )

        ctx.save_for_backward(q, k, v, s, gate, log_gamma, S_all, o_lin_raw, lse)
        ctx.shape = (b, h, n, d, e, BLOCK, NUM_BLOCK, BLOCK_E)
        ctx.monitor = bool(monitor)
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, s, gate, log_gamma, S_all, o_lin_raw, lse = ctx.saved_tensors
        b, h, n, d, e, BLOCK, NUM_BLOCK, BLOCK_E = ctx.shape
        do = do.contiguous()

        gate_flat = gate.view(b * h).contiguous()

        # 全部用 zeros, 因为多个 kernel 用 atomic_add 累加
        dq = torch.zeros_like(q)
        dk = torch.zeros_like(k)
        dv = torch.zeros_like(v)

        # ---- 1. softmax 分支 (从上传文件 _bwd_kernel 移植) ----
        _bwd_softmax_kernel[(b * h, NUM_BLOCK)](
            q, k, v, do, dq, dk, dv, lse,
            n=n, d=d, e=e, BLOCK=BLOCK, NUM_BLOCK=NUM_BLOCK,
        )

        # ---- 2. linear 分支: dq_lin (累加到 dq) ----
        _bwd_dq_lin_kernel[(b * h, NUM_BLOCK, triton.cdiv(e, BLOCK_E))](
            q, k, v, gate_flat, log_gamma, do, S_all,
            dq,
            n=n, d=d, e=e, BLOCK=BLOCK, NUM_BLOCK=NUM_BLOCK, BLOCK_E=BLOCK_E,
        )

        # ---- 3. linear 分支: dk_lin, dv_lin (lane 维并行, 累加到 dk, dv) ----
        T_full = torch.zeros((b * h, NUM_BLOCK, d, e), dtype=torch.float32, device=q.device)
        _bwd_dkdv_lin_kernel[(b * h, BLOCK, triton.cdiv(e, BLOCK_E))](
            q, k, v, gate_flat, log_gamma, do,
            dk, dv, T_full,
            n=n, d=d, e=e, BLOCK=BLOCK, NUM_BLOCK=NUM_BLOCK, BLOCK_E=BLOCK_E,
            SAVE_T=True,
        )

        # ---- 4. ds (d_log_gamma → ds; block 内 token 共享) ----
        d_log_gamma = torch.zeros((b * h, NUM_BLOCK), dtype=torch.float32, device=q.device)
        _bwd_ds_kernel[(b * h, NUM_BLOCK, triton.cdiv(e, BLOCK_E))](
            S_all, T_full, log_gamma, d_log_gamma,
            n=n, d=d, e=e, NUM_BLOCK=NUM_BLOCK, BLOCK_E=BLOCK_E,
        )
        ds_flat = (-d_log_gamma).repeat_interleave(BLOCK, dim=1)[:, :n]
        ds = ds_flat.view(b, h, n).to(s.dtype)

        # ---- 5. dgate ----
        dgate_flat = torch.zeros((b * h,), dtype=torch.float32, device=q.device)
        _bwd_dgate_kernel[(b * h, triton.cdiv(n, 64))](
            o_lin_raw, do, gate_flat, dgate_flat,
            n=n, e=e, BLOCK=64,
        )
        dgate = dgate_flat.view(b, h).to(gate.dtype)

        return dq, dk, dv, ds, dgate, None


def lightning_attn2_fused(q, k, v, s, gate, monitor=False):
    """
    q, k:  [b, h, n, d]
    v:     [b, h, n, e]
    s:     [b, h, n]   per-head-per-token decay rate (≥0, = softplus(W_s x + b_s))
    gate:  [b, h]      per-head raw logits (= W_g x + b_g)
    """
    return LightningAttn2Fused.apply(q, k, v, s, gate, monitor)