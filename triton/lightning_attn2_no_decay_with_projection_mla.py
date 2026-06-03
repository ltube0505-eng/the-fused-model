# Copyright (c) 2024 Doraemonzzz
# Modified: intra attention replaced with causal softmax attention;
#           inter attention uses top-k sparse block selection.
# Modified: all tl.arange(0, d) padded to next power of 2 with masks,
#           to support non-power-of-2 head dimensions (e.g. d=192).

import math

import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Forward kernel (intra = causal softmax, inter = linear recurrence, no decay)
# ---------------------------------------------------------------------------

@triton.jit
def _fwd_kernel(
    Q,
    K,
    V,
    S,
    Out,
    Lse,          # [b*h, n] float32
    TopK_idx,     # [b*h, n, topk] int32
    b: tl.constexpr,
    h: tl.constexpr,
    n: tl.constexpr,
    d: tl.constexpr,
    e: tl.constexpr,
    BLOCK: tl.constexpr,
    NUM_BLOCK: tl.constexpr,
    BLOCK_MODEL: tl.constexpr,
    topk: tl.constexpr,
):
    # ====== 修改点 1: d 维 pad ======
    D_PAD: tl.constexpr = triton.next_power_of_2(d)
    d_mask_1d = tl.arange(0, D_PAD) < d          # [D_PAD]
    # ================================

    off_bh = tl.program_id(0)
    off_e  = tl.program_id(1)
    qk_offset = off_bh * n * d
    v_offset  = off_bh * n * e
    o_offset  = off_bh * n * e
    e_offset  = off_e * BLOCK_MODEL

    # ── 新增：读取当前 head 的 slope，计算 block_decay ──
    # s 是每 token 的衰减率，block 内 BLOCK 个 token，衰减为 exp(-s * BLOCK)
    s = tl.load(S + off_bh).to(tl.float32)
    block_decay = tl.exp(-s * BLOCK)  # 标量
    # 如果要 per-token decay（块内也衰减），还需要一个 q_decay 数组
    # 但最简化版本只给 inter 加 decay，intra（块内）保持原样
    # ────────────────────────────────────────────────

    # ====== 修改点 2: Q/K 指针 d -> D_PAD ======
    Q_block_ptr       = Q   + qk_offset + tl.arange(0, D_PAD)[None, :]
    K_trans_block_ptr = K   + qk_offset + tl.arange(0, D_PAD)[:, None]
    # ============================================
    V_block_ptr       = V   + v_offset  + e_offset + tl.arange(0, BLOCK_MODEL)[None, :]
    O_block_ptr       = Out + o_offset  + e_offset + tl.arange(0, BLOCK_MODEL)[None, :]

    off_block = tl.arange(0, BLOCK)
    index = off_block[:, None] - off_block[None, :]   # causal index
    # ====== 修改点 3: kv 形状 d -> D_PAD ======
    kv = tl.zeros([D_PAD, BLOCK_MODEL], dtype=tl.float32)
    # ==========================================

    for i in range(NUM_BLOCK):
        # ====== 修改点 4: load q 加 d_mask ======
        q = tl.load(
            Q_block_ptr + off_block[:, None] * d,
            mask=(off_block[:, None] < n) & d_mask_1d[None, :], other=0.0,
        ).to(tl.float32)
        # ====== 修改点 5: load k^T 加 d_mask ======
        k_trans = tl.load(
            K_trans_block_ptr + off_block[None, :] * d,
            mask=(off_block[None, :] < n) & d_mask_1d[:, None], other=0.0,
        ).to(tl.float32)
        v = tl.load(
            V_block_ptr + off_block[:, None] * e,
            mask=off_block[:, None] < n, other=0.0,
        ).to(tl.float32)

        qk = tl.dot(q, k_trans) / tl.sqrt(float(d))
        qk = tl.where(index >= 0, qk, float("-inf"))
        qk_max     = tl.max(qk, axis=1)
        qk_exp     = tl.exp(qk - qk_max[:, None])
        o_intra    = tl.dot(qk_exp, v)

        running_max    = qk_max
        running_expsum = tl.sum(qk_exp, axis=1)

        for ki in range(topk):
            tk_ptrs = (
                TopK_idx
                + off_bh * n * topk
                + off_block * topk
                + ki
            )
            valid_token = off_block < n
            b_idx = tl.load(tk_ptrs, mask=valid_token, other=-1)

            valid = (b_idx >= 0) & valid_token

            for t in range(BLOCK):
                t_mask      = tl.arange(0, BLOCK) == t
                b_idx_t     = tl.sum(tl.where(t_mask, b_idx, 0))
                valid_t     = tl.sum(tl.where(t_mask, valid.to(tl.int32), 0)) > 0
                blk_off     = tl.where(valid_t, b_idx_t, 0) * BLOCK + tl.arange(0, BLOCK)

                # ====== 修改点 6: top-k 内 load K 用 D_PAD + d_mask ======
                K_ki = tl.load(
                    K + qk_offset + blk_off[:, None] * d + tl.arange(0, D_PAD)[None, :],
                    mask=(blk_off[:, None] < n) & valid_t & d_mask_1d[None, :], other=0.0,
                ).to(tl.float32)                         # [BLOCK, D_PAD]
                # =========================================================

                V_ki = tl.load(
                    V + v_offset + e_offset + blk_off[:, None] * e,
                    mask=(blk_off[:, None] < n) & valid_t, other=0.0,
                ).to(tl.float32)

                q_t   = tl.sum(tl.where(t_mask[:, None], q, 0.0), axis=0)  # [D_PAD]

                qk_ki = tl.sum(q_t[None, :] * K_ki, axis=1) / tl.sqrt(float(d))
                qk_ki = tl.where((blk_off < n) & valid_t, qk_ki, float("-inf"))

                running_max_t    = tl.sum(tl.where(t_mask, running_max,    0.0))
                running_expsum_t = tl.sum(tl.where(t_mask, running_expsum, 0.0))

                new_max_t    = tl.maximum(running_max_t, tl.max(qk_ki, axis=0))
                new_expsum_t = (
                    running_expsum_t * tl.exp(running_max_t - new_max_t)
                    + tl.sum(tl.exp(qk_ki - new_max_t), axis=0)
                )

                exp_ki    = tl.exp(qk_ki - new_max_t)
                rescale_t = tl.exp(running_max_t - new_max_t)

                topk_contrib = tl.dot(exp_ki[None, :], V_ki)
                o_intra = tl.where(
                    t_mask[:, None],
                    tl.where(
                        valid_t,
                        o_intra * rescale_t + topk_contrib,
                        o_intra,
                    ),
                    o_intra,
                )

                running_max = tl.where(
                    t_mask,
                    tl.where(valid_t, new_max_t,    running_max_t),
                    running_max,
                )
                running_expsum = tl.where(
                    t_mask,
                    tl.where(valid_t, new_expsum_t, running_expsum_t),
                    running_expsum,
                )

        o_intra = o_intra / running_expsum[:, None]

        lse = running_max + tl.log(running_expsum)
        tl.store(
            Lse + off_bh * n + off_block,
            lse.to(tl.float32),
            mask=off_block < n,
        )

        # inter: linear recurrence — q 是 [BLOCK, D_PAD], kv 是 [D_PAD, BLOCK_MODEL]
        o_inter = tl.dot(q, kv)
        o = o_intra + o_inter

        tl.store(
            O_block_ptr + off_block[:, None] * e,
            o.to(O_block_ptr.dtype.element_ty),
            mask=off_block[:, None] < n,
        )
        kv = block_decay * kv + tl.dot(k_trans, v)
        off_block += BLOCK


# ---------------------------------------------------------------------------
# Top-k helper kernels
# ---------------------------------------------------------------------------

@triton.jit
def _compute_topk_scores_kernel(
    Q,           # [b*h, n, d]
    K,           # [b*h, n, d]
    Scores_buf,  # [b*h, n, T]
    n: tl.constexpr,
    d: tl.constexpr,
    B: tl.constexpr,
    T: tl.constexpr,
):
    # ====== 修改点 7: D_PAD + d_mask ======
    D_PAD: tl.constexpr = triton.next_power_of_2(d)
    d_mask = tl.arange(0, D_PAD) < d
    # ======================================

    off_bh = tl.program_id(0)
    off_q  = tl.program_id(1)

    qk_offset  = off_bh * n * d
    rep_offset = B // 2

    # ====== 修改点 8: load q 用 D_PAD + d_mask ======
    q = tl.load(
        Q + qk_offset + off_q * d + tl.arange(0, D_PAD),
        mask=(off_q < n) & d_mask, other=0.0,
    ).to(tl.float32)
    # =================================================

    K_rep_base      = K          + qk_offset + rep_offset * d
    scores_out_base = Scores_buf + off_bh * n * T + off_q * T

    for t in range(T):
        # ====== 修改点 9: load k_rep 用 D_PAD + d_mask ======
        k_rep = tl.load(
            K_rep_base + t * B * d + tl.arange(0, D_PAD),
            mask=((t * B + rep_offset) < n) & d_mask, other=0.0,
        ).to(tl.float32)
        # =====================================================
        tl.store(scores_out_base + t, tl.sum(q * k_rep))


@triton.jit
def _topk_gather_kernel(
    Scores_buf,
    TopK_idx,
    n: tl.constexpr,
    T: tl.constexpr,
    topk: tl.constexpr,
    B: tl.constexpr,
):
    # 此 kernel 不涉及 d 维，无需修改
    off_bh = tl.program_id(0)
    off_q  = tl.program_id(1)

    q_block_idx = off_q // B
    actual_k    = tl.minimum(q_block_idx, topk)

    S_ptr  = Scores_buf + off_bh * n * T + off_q * T + tl.arange(0, T)
    scores = tl.load(S_ptr, mask=tl.arange(0, T) < T, other=float("-inf"))

    t_idx  = tl.arange(0, T)
    scores = tl.where(t_idx < q_block_idx, scores, float("-inf"))

    TK_ptr = TopK_idx + off_bh * n * topk + off_q * topk
    used   = tl.zeros([T], dtype=tl.float32)

    for i in range(topk):
        masked       = tl.where(used == 0, scores, float("-inf"))
        best         = tl.argmax(masked, axis=0)

        val_to_store = tl.where(i < actual_k, best, -1)
        tl.store(TK_ptr + i, val_to_store)

        updated_used = tl.where(tl.arange(0, T) == best, 1.0, used)
        used         = tl.where(i < actual_k, updated_used, used)

def compute_topk_block_indices(q, k, B: int, topk: int):
    """
    Returns topk_idx: [b, h, n, topk] int32.
    Each query selects top-k blocks strictly before its own block.
    """
    b, h, n, d = q.shape
    T = triton.cdiv(n, B)

    scores_buf = torch.empty((b * h, n, T), dtype=torch.float32, device=q.device)
    topk_idx = torch.full(
        (b * h, n, topk), fill_value=-1,
        dtype=torch.int32, device=q.device
    )

    _compute_topk_scores_kernel[(b * h, n)](
        q.reshape(b * h, n, d).contiguous(),
        k.reshape(b * h, n, d).contiguous(),
        scores_buf,
        n=n, d=d, B=B, T=T,
    )

    _topk_gather_kernel[(b * h, n)](
        scores_buf, topk_idx,
        n=n, T=T, topk=topk, B=B,
    )

    return topk_idx.view(b, h, n, topk)


# ---------------------------------------------------------------------------
# Backward – sparse softmax kernel
# ---------------------------------------------------------------------------

@triton.jit
def _bwd_sparse_softmax_kernel(
    Q, K, V,
    DO,
    DQ, DK, DV,
    Lse,         # [b*h, n] float32
    TopK_idx,    # [b*h, n, topk]
    h: tl.constexpr,
    n: tl.constexpr,
    d: tl.constexpr,
    e: tl.constexpr,
    B: tl.constexpr,
    topk: tl.constexpr,
):
    # ====== 修改点 10: D_PAD + d_mask ======
    D_PAD: tl.constexpr = triton.next_power_of_2(d)
    d_mask_1d = tl.arange(0, D_PAD) < d
    # =======================================

    off_bh = tl.program_id(0)
    off_qb = tl.program_id(1)

    qk_offset = off_bh * n * d
    v_offset  = off_bh * n * e

    self_offset = off_qb * B + tl.arange(0, B)

    # ====== 修改点 11: load K_self 用 D_PAD + d_mask ======
    K_self = tl.load(
        K + qk_offset + self_offset[:, None] * d + tl.arange(0, D_PAD)[None, :],
        mask=(self_offset[:, None] < n) & d_mask_1d[None, :], other=0.0,
    ).to(tl.float32)
    # ======================================================

    # e 不需要 pad，保持原样
    V_self = tl.load(
        V + v_offset + self_offset[:, None] * e + tl.arange(0, e)[None, :],
        mask=self_offset[:, None] < n, other=0.0,
    ).to(tl.float32)

    for qi in range(B):
        q_global = off_qb * B + qi

        # ====== 修改点 12: load q 用 D_PAD + d_mask ======
        q = tl.load(
            Q + qk_offset + q_global * d + tl.arange(0, D_PAD),
            mask=(q_global < n) & d_mask_1d, other=0.0,
        ).to(tl.float32)
        # ==================================================

        # e 不需要 pad
        do = tl.load(
            DO + v_offset + q_global * e + tl.arange(0, e),
            mask=q_global < n, other=0.0,
        ).to(tl.float32)

        lse = tl.load(Lse + off_bh * n + q_global, mask=q_global < n, other=0.0)

        causal_mask = self_offset <= q_global
        qk_self = tl.sum(q[None, :] * K_self, axis=1) / tl.sqrt(float(d))
        qk_self = tl.where(causal_mask, qk_self, float("-inf"))

        softmax_self = tl.where(causal_mask, tl.exp(qk_self - lse), 0.0)

        dqk_self = tl.sum(do[None, :] * V_self, axis=1)

        # ---- 全局 ds ----
        ds_global = tl.sum(dqk_self * softmax_self, axis=0)
        for ki in range(topk):
            blk_idx_   = tl.load(TopK_idx + off_bh * n * topk + q_global * topk + ki)
            valid_     = blk_idx_ >= 0
            blk_off_   = tl.where(valid_, blk_idx_, 0) * B + tl.arange(0, B)
            # ====== 修改点 13: load K_ki_ 用 D_PAD + d_mask ======
            K_ki_ = tl.load(
                K + qk_offset + blk_off_[:, None] * d + tl.arange(0, D_PAD)[None, :],
                mask=(blk_off_[:, None] < n) & valid_ & d_mask_1d[None, :], other=0.0,
            ).to(tl.float32)
            # =====================================================
            # e 不需要 pad
            V_ki_ = tl.load(
                V + v_offset + blk_off_[:, None] * e + tl.arange(0, e)[None, :],
                mask=(blk_off_[:, None] < n) & valid_, other=0.0,
            ).to(tl.float32)
            qk_ki_ = tl.sum(q[None, :] * K_ki_, axis=1) / tl.sqrt(float(d))
            sm_ki_ = tl.where(valid_, tl.exp(qk_ki_ - lse), 0.0)
            dqk_ki_ = tl.sum(do[None, :] * V_ki_, axis=1)
            ds_global += tl.sum(dqk_ki_ * sm_ki_, axis=0)

        # ====== 修改点 14: dq_accum 用 D_PAD ======
        dq_accum = tl.zeros([D_PAD], dtype=tl.float32)
        # ===========================================

        d_attn_self = softmax_self * (dqk_self - ds_global)

        dq_accum += tl.sum(d_attn_self[:, None] * K_self, axis=0) / tl.sqrt(float(d))

        # ====== 修改点 15: atomic_add DK 用 D_PAD + d_mask ======
        tl.atomic_add(
            DK + qk_offset + self_offset[:, None] * d + tl.arange(0, D_PAD)[None, :],
            (d_attn_self[:, None] / tl.sqrt(float(d)) * q[None, :]).to(DK.dtype.element_ty),
            mask=(self_offset[:, None] < n) & d_mask_1d[None, :],
        )
        # =========================================================
        # e 不需要 pad
        tl.atomic_add(
            DV + v_offset + self_offset[:, None] * e + tl.arange(0, e)[None, :],
            (softmax_self[:, None] * do[None, :]).to(DV.dtype.element_ty),
            mask=self_offset[:, None] < n,
        )

        # ---- top-k blocks 梯度 ----
        for ki in range(topk):
            blk_idx    = tl.load(TopK_idx + off_bh * n * topk + q_global * topk + ki)
            valid      = blk_idx >= 0
            blk_offset = tl.where(valid, blk_idx, 0) * B + tl.arange(0, B)

            # ====== 修改点 16: load K_ki 用 D_PAD + d_mask ======
            K_ki = tl.load(
                K + qk_offset + blk_offset[:, None] * d + tl.arange(0, D_PAD)[None, :],
                mask=(blk_offset[:, None] < n) & valid & d_mask_1d[None, :], other=0.0,
            ).to(tl.float32)
            # ====================================================
            # e 不需要 pad
            V_ki = tl.load(
                V + v_offset + blk_offset[:, None] * e + tl.arange(0, e)[None, :],
                mask=(blk_offset[:, None] < n) & valid, other=0.0,
            ).to(tl.float32)

            qk_ki      = tl.sum(q[None, :] * K_ki, axis=1) / tl.sqrt(float(d))
            softmax_ki = tl.where(valid, tl.exp(qk_ki - lse), 0.0)

            dqk_ki    = tl.sum(do[None, :] * V_ki, axis=1)
            d_attn_ki = softmax_ki * (dqk_ki - ds_global)

            dq_accum += tl.sum(d_attn_ki[:, None] * K_ki, axis=0) / tl.sqrt(float(d))

            safe_blk_offset = tl.where(valid, blk_idx, 0) * B + tl.arange(0, B)
            # ====== 修改点 17: atomic_add DK (top-k) 用 D_PAD + d_mask ======
            tl.atomic_add(
                DK + qk_offset + safe_blk_offset[:, None] * d + tl.arange(0, D_PAD)[None, :],
                (d_attn_ki[:, None] / tl.sqrt(float(d)) * q[None, :]).to(DK.dtype.element_ty),
                mask=(safe_blk_offset[:, None] < n) & valid & d_mask_1d[None, :],
            )
            # =================================================================
            # e 不需要 pad
            tl.atomic_add(
                DV + v_offset + safe_blk_offset[:, None] * e + tl.arange(0, e)[None, :],
                (softmax_ki[:, None] * do[None, :]).to(DV.dtype.element_ty),
                mask=(safe_blk_offset[:, None] < n) & valid,
            )

        # ====== 修改点 18: load/store DQ 用 D_PAD + d_mask ======
        dq_old = tl.load(
            DQ + qk_offset + q_global * d + tl.arange(0, D_PAD),
            mask=(q_global < n) & d_mask_1d, other=0.0,
        )
        tl.store(
            DQ + qk_offset + q_global * d + tl.arange(0, D_PAD),
            (dq_old + dq_accum).to(DQ.dtype.element_ty),
            mask=(q_global < n) & d_mask_1d,
        )
        # =========================================================


# ---------------------------------------------------------------------------
# Backward – inter kernel (linear recurrence, unchanged for e; pad d only)
# ---------------------------------------------------------------------------

@triton.jit
def _bwd_inter_kernel(
    Q, K, V, DO, DQ, DK, DV,
    S,
    b: tl.constexpr,
    h: tl.constexpr,
    n: tl.constexpr,
    d: tl.constexpr,
    e: tl.constexpr,
    BLOCK: tl.constexpr,
    NUM_BLOCK: tl.constexpr,
    CBLOCK: tl.constexpr,
    NUM_CBLOCK: tl.constexpr,
):
    # ====== 修改点 19: D_PAD + d_mask ======
    D_PAD: tl.constexpr = triton.next_power_of_2(d)
    d_mask_1d = tl.arange(0, D_PAD) < d
    # =======================================

    off_bh = tl.program_id(0)

    # ── 新增：读取 slope ──
    s = tl.load(S + off_bh).to(tl.float32)
    block_decay = tl.exp(-s * BLOCK)
    # ──────────────────────

    qk_offset = off_bh * n * d
    v_offset  = off_bh * n * e
    o_offset  = off_bh * n * e

    # ====== 修改点 20: DQ/K 指针 d -> D_PAD; V/DO 指针 e 不变 ======
    DQ_block_ptr = (
        DQ + qk_offset + tl.arange(0, CBLOCK)[:, None] * d + tl.arange(0, D_PAD)[None, :]
    )
    K_block_ptr = (
        K + qk_offset + tl.arange(0, CBLOCK)[:, None] * d + tl.arange(0, D_PAD)[None, :]
    )
    V_trans_block_ptr = (
        V + v_offset + tl.arange(0, CBLOCK)[None, :] * e + tl.arange(0, e)[:, None]
    )
    DO_block_ptr = (
        DO + o_offset + tl.arange(0, CBLOCK)[:, None] * e + tl.arange(0, e)[None, :]
    )
    # ==================================================================
    off_block1 = tl.arange(0, CBLOCK)
    off_block2 = tl.arange(0, CBLOCK)
    # ====== 修改点 21: kv_trans 形状 [e, d] -> [e, D_PAD] ======
    kv_trans = tl.zeros([e, D_PAD], dtype=tl.float32)
    # ============================================================

    for i in range(NUM_BLOCK):
        for j in range(NUM_CBLOCK):
            if i > 0:
                # DO: [CBLOCK, e] — e 不变，无需 mask
                do = tl.load(DO_block_ptr, mask=off_block1[:, None] < n, other=0.0).to(tl.float32)
                # do @ kv_trans: [CBLOCK, e] x [e, D_PAD] = [CBLOCK, D_PAD]
                dq_inter = tl.dot(do, kv_trans)
                # ====== 修改点 22: load/store DQ 加 d_mask ======
                dq = dq_inter + tl.load(DQ_block_ptr, mask=(off_block1[:, None] < n) & d_mask_1d[None, :], other=0.0)
                tl.store(DQ_block_ptr, dq.to(DQ_block_ptr.dtype.element_ty), mask=(off_block1[:, None] < n) & d_mask_1d[None, :])
                # ================================================
            DQ_block_ptr += CBLOCK * d
            DO_block_ptr += CBLOCK * e
            off_block1   += CBLOCK

        # ====== 修改点 23: kv_trans_current [e, D_PAD] ======
        kv_trans_current = tl.zeros([e, D_PAD], dtype=tl.float32)
        # =====================================================
        for j in range(NUM_CBLOCK):
            # V^T: [e, CBLOCK] — e 不变
            v_trans = tl.load(V_trans_block_ptr, mask=off_block2[None, :] < n, other=0.0).to(tl.float32)
            # ====== 修改点 24: load K 加 d_mask ======
            k       = tl.load(K_block_ptr,       mask=(off_block2[:, None] < n) & d_mask_1d[None, :], other=0.0).to(tl.float32)
            # =========================================
            # v_trans @ k: [e, CBLOCK] x [CBLOCK, D_PAD] = [e, D_PAD]
            kv_trans_current  += tl.dot(v_trans, k)
            K_block_ptr        += CBLOCK * d
            V_trans_block_ptr  += CBLOCK * e
            off_block2         += CBLOCK

        # ★★★ 修改：kv_trans 累加带 decay ★★★
        kv_trans = block_decay * kv_trans + kv_trans_current
        # ═══════════════════════════════════

    m = NUM_BLOCK * BLOCK
    off_block1 = m + tl.arange(0, CBLOCK)
    off_block2 = m + tl.arange(0, CBLOCK)

    # ====== 修改点 25: 第二段指针 d -> D_PAD, e 不变 ======
    Q_trans_block_ptr  = Q  + qk_offset + m * d + tl.arange(0, CBLOCK)[None, :] * d + tl.arange(0, D_PAD)[:, None]
    K_block_ptr        = K  + qk_offset + m * d + tl.arange(0, CBLOCK)[:, None] * d + tl.arange(0, D_PAD)[None, :]
    V_trans_block_ptr  = V  + v_offset  + m * e + tl.arange(0, CBLOCK)[None, :] * e + tl.arange(0, e)[:, None]
    DK_trans_block_ptr = DK + qk_offset + m * d + tl.arange(0, CBLOCK)[None, :] * d + tl.arange(0, D_PAD)[:, None]
    DV_block_ptr       = DV + v_offset  + m * e + tl.arange(0, CBLOCK)[:, None] * e + tl.arange(0, e)[None, :]
    DO_block_ptr       = DO + o_offset  + m * e + tl.arange(0, CBLOCK)[:, None] * e + tl.arange(0, e)[None, :]
    # =======================================================

    # ====== 修改点 26: dkv [d, e] -> [D_PAD, e] ======
    dkv = tl.zeros([D_PAD, e], dtype=tl.float32)
    # ==================================================

    for i in range(NUM_BLOCK - 1, -1, -1):
        for j in range(NUM_CBLOCK - 1, -1, -1):
            K_block_ptr        -= CBLOCK * d
            V_trans_block_ptr  -= CBLOCK * e
            DK_trans_block_ptr -= CBLOCK * d
            DV_block_ptr       -= CBLOCK * e
            off_block1         -= CBLOCK

            if i < NUM_BLOCK - 1:
                # ====== 修改点 27: load k 加 d_mask ======
                k       = tl.load(K_block_ptr,      mask=(off_block1[:, None] < n) & d_mask_1d[None, :], other=0.0).to(tl.float32)
                # e 不变
                v_trans = tl.load(V_trans_block_ptr, mask=off_block1[None, :] < n, other=0.0).to(tl.float32)

                # dkv: [D_PAD, e], v_trans: [e, CBLOCK] => dk_trans: [D_PAD, CBLOCK]
                # ====== 修改点 28: load/store DK^T 加 d_mask ======
                dk_trans = tl.dot(dkv, v_trans) + tl.load(DK_trans_block_ptr, mask=(off_block1[None, :] < n) & d_mask_1d[:, None], other=0.0)
                # k: [CBLOCK, D_PAD], dkv: [D_PAD, e] => dv: [CBLOCK, e]
                dv       = tl.dot(k, dkv)       + tl.load(DV_block_ptr,       mask=off_block1[:, None] < n, other=0.0)
                tl.store(DK_trans_block_ptr, dk_trans.to(DK_trans_block_ptr.dtype.element_ty), mask=(off_block1[None, :] < n) & d_mask_1d[:, None])
                tl.store(DV_block_ptr,       dv.to(DV_block_ptr.dtype.element_ty),             mask=off_block1[:, None] < n)
                # =====================================================

        # ====== 修改点 29: dkv_current [D_PAD, e] ======
        dkv_current = tl.zeros([D_PAD, e], dtype=tl.float32)
        # =================================================
        for j in range(NUM_CBLOCK - 1, -1, -1):
            DO_block_ptr      -= CBLOCK * e
            Q_trans_block_ptr -= CBLOCK * d
            off_block2        -= CBLOCK
            # e 不变
            do      = tl.load(DO_block_ptr,      mask=off_block2[:, None] < n, other=0.0).to(tl.float32)
            # ====== 修改点 30: load Q^T 加 d_mask ======
            q_trans = tl.load(Q_trans_block_ptr, mask=(off_block2[None, :] < n) & d_mask_1d[:, None], other=0.0).to(tl.float32)
            # ============================================
            # q_trans: [D_PAD, CBLOCK] x do: [CBLOCK, e] = [D_PAD, e]
            dkv_current += tl.dot(q_trans, do)

        # ★★★ 修改：dkv 累加带 decay（反向，所以是倒着走的 decay）★★★
        dkv = block_decay * dkv + dkv_current
        # ════════════════════════════════════════════════════════

# ---------------------------------------------------------------------------
# Autograd Function
# ---------------------------------------------------------------------------

class LightningAttention2NoDecay(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, s, topk):
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()
        s = s.contiguous()

        b, h, n, d = q.shape
        e = v.shape[-1]
        # 如果传进来的 s 是 [h]，expand 到 [b*h]
        if s.numel() == h:
            s = s.view(1, h).expand(b, h).reshape(-1).contiguous()
        else:
            assert s.numel() == b * h, f"s shape mismatch: {s.shape}"
        o   = torch.empty((b, h, n, e), dtype=q.dtype, device=q.device)
        lse = torch.empty((b * h, n),   dtype=torch.float32, device=q.device)

        BLOCK       = 64
        NUM_BLOCK   = triton.cdiv(n, BLOCK)
        BLOCK_MODEL = min(triton.next_power_of_2(e), 32)

        actual_topk = min(topk, max(NUM_BLOCK - 1, 1))
        topk_idx    = compute_topk_block_indices(q, k, B=BLOCK, topk=actual_topk)

        _fwd_kernel[(b * h, triton.cdiv(e, BLOCK_MODEL))](
            q, k, v, s, o, lse,
            topk_idx.view(b * h, n, actual_topk),
            b, h, n, d, e,
            BLOCK=BLOCK, NUM_BLOCK=NUM_BLOCK, BLOCK_MODEL=BLOCK_MODEL,
            topk=actual_topk,
        )

        ctx.save_for_backward(q, k, v, s, topk_idx, lse)
        ctx.actual_topk = actual_topk
        ctx.BLOCK       = BLOCK

        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, s, topk_idx, lse = ctx.saved_tensors
        topk  = ctx.actual_topk
        BLOCK = ctx.BLOCK

        q  = q.contiguous()
        k  = k.contiguous()
        v  = v.contiguous()
        do = do.contiguous()

        b, h, n, d = q.shape
        e          = v.shape[-1]
        NUM_BLOCK  = triton.cdiv(n, BLOCK)
        CBLOCK     = 32
        NUM_CBLOCK = BLOCK // CBLOCK

        dq = torch.zeros_like(q)
        dk = torch.zeros_like(k)
        dv = torch.zeros_like(v)

        topk_idx_flat = topk_idx.view(b * h, n, topk).contiguous()

        _bwd_sparse_softmax_kernel[(b * h, NUM_BLOCK)](
            q, k, v, do, dq, dk, dv,
            lse,
            topk_idx_flat,
            h=h, n=n, d=d, e=e, B=BLOCK, topk=topk,
        )

        _bwd_inter_kernel[(b * h,)](
            q, k, v, do, dq, dk, dv,
            s,
            b, h, n, d, e,
            BLOCK=BLOCK, NUM_BLOCK=NUM_BLOCK, CBLOCK=CBLOCK, NUM_CBLOCK=NUM_CBLOCK,
        )

        return dq, dk, dv, None, None


# ---------------------------------------------------------------------------
# 投影反传
# ---------------------------------------------------------------------------

def _projection_backward(x, Q, K, V, dq, dk, dv):
    b, h, n, d = dq.shape
    e = dv.shape[-1]
    dim = Q.shape[0]
    D = Q.shape[1]
    E = V.shape[1]

    dq_flat = dq.permute(0, 2, 1, 3).reshape(b, n, -1)
    dk_flat = dk.permute(0, 2, 1, 3).reshape(b, n, -1)
    dv_flat = dv.permute(0, 2, 1, 3).reshape(b, n, -1)

    dQ = torch.einsum("bnd,bne->de", x, dq_flat)
    dK = torch.einsum("bnd,bne->de", x, dk_flat)
    dV = torch.einsum("bnd,bne->de", x, dv_flat)

    dx = torch.einsum("bne,de->bnd", dq_flat, Q) \
         + torch.einsum("bne,de->bnd", dk_flat, K) \
         + torch.einsum("bne,de->bnd", dv_flat, V)

    return dx, dQ, dK, dV


def _run_bwd_kernels(q, k, v, s, do, topk_idx, lse, actual_topk, BLOCK):
    q, k, v, do = q.contiguous(), k.contiguous(), v.contiguous(), do.contiguous()
    s = s.contiguous()
    b, h, n, d = q.shape
    e = v.shape[-1]
    NUM_BLOCK = triton.cdiv(n, BLOCK)
    CBLOCK = 32
    NUM_CBLOCK = BLOCK // CBLOCK

    dq = torch.zeros_like(q)
    dk = torch.zeros_like(k)
    dv = torch.zeros_like(v)
    topk_idx_flat = topk_idx.view(b * h, n, actual_topk).contiguous()

    _bwd_sparse_softmax_kernel[(b * h, NUM_BLOCK)](
        q, k, v, do, dq, dk, dv,
        lse,
        topk_idx_flat,
        h=h, n=n, d=d, e=e, B=BLOCK, topk=actual_topk,
    )
    _bwd_inter_kernel[(b * h,)](
        q, k, v, do, dq, dk, dv,
        s,
        b, h, n, d, e,
        BLOCK=BLOCK, NUM_BLOCK=NUM_BLOCK, CBLOCK=CBLOCK, NUM_CBLOCK=NUM_CBLOCK,
    )
    return dq, dk, dv


class LightningAttention2NoDecayWithProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, Q, K, V, s, topk):
        b, n, dim = x.shape
        x = x.contiguous()
        Q, K, V = Q.contiguous(), K.contiguous(), V.contiguous()
        s = s.contiguous()

        q_flat = torch.nn.functional.linear(x, Q)
        k_flat = torch.nn.functional.linear(x, K)
        v_flat = torch.nn.functional.linear(x, V)
        D_out = q_flat.shape[-1]
        E_out = v_flat.shape[-1]

        if D_out <= 0 or E_out <= 0:
            raise ValueError(f"D_out 和 E_out 必须为正整数，当前 D_out={D_out}, E_out={E_out}")

        def _valid_head_count(hcand: int) -> bool:
            if hcand <= 0:
                return False
            if D_out % hcand != 0 or E_out % hcand != 0:
                return False
            d_cand = D_out // hcand
            e_cand = E_out // hcand
            return (d_cand % 16 == 0) and (e_cand % 16 == 0)

        gcd_out = math.gcd(D_out, E_out)
        valid_h = [h for h in range(1, gcd_out + 1) if gcd_out % h == 0 and _valid_head_count(h)]
        if not valid_h:
            raise ValueError(
                f"无法从 D_out={D_out}, E_out={E_out} 推导合法 (h,d,e)，"
                "需要满足 D_out=h*d, E_out=h*e 且 d/e 能被 16 整除。"
            )

        h = max(valid_h)
        d = D_out // h
        e = E_out // h

        # s 的 broadcast 也要加
        if s.numel() == h:
            s = s.view(1, h).expand(b, h).reshape(-1).contiguous()
        else:
            assert s.numel() == b * h, f"s shape mismatch: {s.shape}"

        q = q_flat.view(b, n, h, d).permute(0, 2, 1, 3).contiguous()
        k = k_flat.view(b, n, h, d).permute(0, 2, 1, 3).contiguous()
        v = v_flat.view(b, n, h, e).permute(0, 2, 1, 3).contiguous()

        BLOCK = 64
        NUM_BLOCK = triton.cdiv(n, BLOCK)
        BLOCK_MODEL = min(triton.next_power_of_2(e), 32)
        o   = torch.empty((b, h, n, e), dtype=q.dtype, device=q.device)
        lse = torch.empty((b * h, n),   dtype=torch.float32, device=q.device)

        actual_topk = min(topk, max(NUM_BLOCK - 1, 1))
        topk_idx = compute_topk_block_indices(q, k, B=BLOCK, topk=actual_topk)

        _fwd_kernel[(b * h, triton.cdiv(e, BLOCK_MODEL))](
            q, k, v, s, o, lse,
            topk_idx.view(b * h, n, actual_topk),
            b, h, n, d, e,
            BLOCK=BLOCK, NUM_BLOCK=NUM_BLOCK, BLOCK_MODEL=BLOCK_MODEL,
            topk=actual_topk,
        )

        ctx.save_for_backward(x, Q, K, V, q, k, v, s, topk_idx, lse)
        ctx.actual_topk = actual_topk
        ctx.BLOCK = BLOCK
        return o

    @staticmethod
    def backward(ctx, do):
        x, Q, K, V, q, k, v, s, topk_idx, lse = ctx.saved_tensors
        actual_topk = ctx.actual_topk
        BLOCK = ctx.BLOCK

        dq, dk, dv = _run_bwd_kernels(q, k, v, s, do, topk_idx, lse, actual_topk, BLOCK)
        dx, dQ, dK, dV = _projection_backward(x, Q, K, V, dq, dk, dv)
        return dx, dQ, dK, dV, None, None


def lightning_attn2_no_decay_with_projection(x, Q, K, V, s, topk: int = 2):
    return LightningAttention2NoDecayWithProjection.apply(x, Q, K, V, s, topk)


def lightning_attn2_no_decay(q, k, v, s, topk: int = 2):
    """
    Entry point. Wraps LightningAttention2NoDecay.apply with a default topk.
    autograd.Function.apply does not support default arguments, so we wrap here.
    """
    return LightningAttention2NoDecay.apply(q, k, v, s, topk)