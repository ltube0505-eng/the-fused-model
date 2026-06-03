# Copyright (c) 2024 Doraemonzzz
# Modified: intra attention replaced with causal softmax attention;
#           inter attention uses top-k sparse block selection.
# [CHANGE] Decay (log-lambda, S) integrated from lightning_attn2_triton.py

import math

import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Forward kernel (intra = causal softmax, inter = linear recurrence, WITH decay)
# ---------------------------------------------------------------------------

@triton.jit
def _fwd_kernel(
        Q,
        K,
        V,
        Out,
        Lse,  # [b*h, n] float32，保存每个 token 的 log-sum-exp
        TopK_idx,  # [b*h, n, topk] int32，top-k 块索引
        S,  # [CHANGE] 新增: [h] float32, log-lambda per head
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
    off_bh = tl.program_id(0)
    off_h = off_bh % h  # [CHANGE] 新增: 取 head index
    off_e = tl.program_id(1)
    qk_offset = off_bh * n * d
    v_offset = off_bh * n * e
    o_offset = off_bh * n * e
    e_offset = off_e * BLOCK_MODEL

    Q_block_ptr = Q + qk_offset + tl.arange(0, d)[None, :]
    K_trans_block_ptr = K + qk_offset + tl.arange(0, d)[:, None]
    V_block_ptr = V + v_offset + e_offset + tl.arange(0, BLOCK_MODEL)[None, :]
    O_block_ptr = Out + o_offset + e_offset + tl.arange(0, BLOCK_MODEL)[None, :]
    S_block_ptr = S + off_h  # [CHANGE] 新增

    off_block = tl.arange(0, BLOCK)
    index = off_block[:, None] - off_block[None, :]  # causal index

    # [CHANGE] 新增: 加载 decay 参数 s，计算 q_decay, k_trans_decay, block_decay
    s = tl.load(S_block_ptr)
    q_decay = tl.exp(-s.to(tl.float32) * off_block[:, None])
    k_trans_decay = tl.exp(-s.to(tl.float32) * (BLOCK - off_block[None, :]))
    block_decay = tl.exp(-s.to(tl.float32) * BLOCK)
    # [CHANGE] 新增: intra-block softmax 的 decay logit 偏置 = -s * (qi - kj)，因果位置
    s_index = s.to(tl.float32) * index  # index = qi - kj
    diag_decay_logit = tl.where(index >= 0, -s_index, float("-inf"))  # [BLOCK, BLOCK]

    kv = tl.zeros([d, BLOCK_MODEL], dtype=tl.float32)

    for i in range(NUM_BLOCK):
        q = tl.load(
            Q_block_ptr + off_block[:, None] * d,
            mask=off_block[:, None] < n, other=0.0,
        ).to(tl.float32)
        k_trans = tl.load(
            K_trans_block_ptr + off_block[None, :] * d,
            mask=off_block[None, :] < n, other=0.0,
        ).to(tl.float32)
        v = tl.load(
            V_block_ptr + off_block[:, None] * e,
            mask=off_block[:, None] < n, other=0.0,
        ).to(tl.float32)

        # intra: causal softmax (all fp32, no dtype cast inside tl.dot)
        # [CHANGE] qk 加入 decay logit 偏置: qk_ij += -s * (i - j)，已含因果 mask
        qk = tl.dot(q, k_trans) / tl.sqrt(float(d)) + diag_decay_logit
        qk_max = tl.max(qk, axis=1)
        qk_exp = tl.exp(qk - qk_max[:, None])
        o_intra = tl.dot(qk_exp, v)

        running_max = qk_max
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
                t_mask = tl.arange(0, BLOCK) == t
                b_idx_t = tl.sum(tl.where(t_mask, b_idx, 0))
                valid_t = tl.sum(tl.where(t_mask, valid.to(tl.int32), 0)) > 0
                blk_off = tl.where(valid_t, b_idx_t, 0) * BLOCK + tl.arange(0, BLOCK)

                K_ki = tl.load(
                    K + qk_offset + blk_off[:, None] * d + tl.arange(0, d)[None, :],
                    mask=(blk_off[:, None] < n) & valid_t, other=0.0,
                ).to(tl.float32)

                V_ki = tl.load(
                    V + v_offset + e_offset + blk_off[:, None] * e,
                    mask=(blk_off[:, None] < n) & valid_t, other=0.0,
                ).to(tl.float32)

                q_t = tl.sum(tl.where(t_mask[:, None], q, 0.0), axis=0)

                qk_ki = tl.sum(q_t[None, :] * K_ki, axis=1) / tl.sqrt(float(d))
                # [CHANGE] 新增: top-k block 的 decay logit 偏置 = -s * (qi_global - kj_global)
                qi_global = tl.sum(tl.where(tl.arange(0, BLOCK) == t, off_block, 0))  # token t 的全局位置
                topk_decay_bias = -s.to(tl.float32) * (qi_global - blk_off).to(tl.float32)
                qk_ki = qk_ki + tl.where((blk_off < n) & valid_t, topk_decay_bias, 0.0)
                qk_ki = tl.where((blk_off < n) & valid_t, qk_ki, float("-inf"))

                running_max_t = tl.sum(tl.where(t_mask, running_max, 0.0))
                running_expsum_t = tl.sum(tl.where(t_mask, running_expsum, 0.0))

                new_max_t = tl.maximum(running_max_t, tl.max(qk_ki, axis=0))
                new_expsum_t = (
                        running_expsum_t * tl.exp(running_max_t - new_max_t)
                        + tl.sum(tl.exp(qk_ki - new_max_t), axis=0)
                )

                exp_ki = tl.exp(qk_ki - new_max_t)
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
                    tl.where(valid_t, new_max_t, running_max_t),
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

        # inter: linear recurrence [CHANGE] 乘以 q_decay
        o_inter = tl.dot(q, kv) * q_decay
        o = o_intra + o_inter

        tl.store(
            O_block_ptr + off_block[:, None] * e,
            o.to(O_block_ptr.dtype.element_ty),
            mask=off_block[:, None] < n,
        )
        # [CHANGE] kv 更新加入 block_decay 和 k_trans_decay
        kv = block_decay * kv + tl.dot(k_trans * k_trans_decay, v)
        off_block += BLOCK


# ---------------------------------------------------------------------------
# Top-k helper kernels (unchanged)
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
    off_bh = tl.program_id(0)
    off_q  = tl.program_id(1)

    qk_offset  = off_bh * n * d
    rep_offset = B // 2   # floor(B/2): representative token index within block

    q = tl.load(
        Q + qk_offset + off_q * d + tl.arange(0, d),
        mask=off_q < n, other=0.0,
    ).to(tl.float32)

    K_rep_base      = K          + qk_offset + rep_offset * d
    scores_out_base = Scores_buf + off_bh * n * T + off_q * T

    for t in range(T):
        k_rep = tl.load(
            K_rep_base + t * B * d + tl.arange(0, d),
            mask=(t * B + rep_offset) < n, other=0.0,
        ).to(tl.float32)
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

    # step 1: raw scores
    _compute_topk_scores_kernel[(b * h, n)](
        q.reshape(b * h, n, d).contiguous(),
        k.reshape(b * h, n, d).contiguous(),
        scores_buf,
        n=n, d=d, B=B, T=T,
    )

    # step 2: top-k gather
    _topk_gather_kernel[(b * h, n)](
        scores_buf, topk_idx,
        n=n, T=T, topk=topk, B=B,
    )

    return topk_idx.view(b, h, n, topk)


# ---------------------------------------------------------------------------
# Backward – sparse softmax kernel (unchanged from no-decay version)
# ---------------------------------------------------------------------------

@triton.jit
def _bwd_sparse_softmax_kernel(
    Q, K, V,
    DO,
    DQ, DK, DV,
    Lse,         # [b*h, n] float32
    TopK_idx,    # [b*h, n, topk]
    S,           # [h] float32, log-lambda per head
    h: tl.constexpr,
    n: tl.constexpr,
    d: tl.constexpr,
    e: tl.constexpr,
    B: tl.constexpr,
    topk: tl.constexpr,
):
    """
    Softmax backward，Pass 1 已移至前向保存为 Lse，此处直接读取。
    softmax(x_i) = exp(x_i - lse)，lse = running_max + log(running_expsum)。
    """
    off_bh = tl.program_id(0)
    off_qb = tl.program_id(1)
    off_h = off_bh % h

    qk_offset = off_bh * n * d
    v_offset  = off_bh * n * e

    s = tl.load(S + off_h)

    self_offset = off_qb * B + tl.arange(0, B)

    K_self = tl.load(
        K + qk_offset + self_offset[:, None] * d + tl.arange(0, d)[None, :],
        mask=self_offset[:, None] < n, other=0.0,
    ).to(tl.float32)

    V_self = tl.load(
        V + v_offset + self_offset[:, None] * e + tl.arange(0, e)[None, :],
        mask=self_offset[:, None] < n, other=0.0,
    ).to(tl.float32)

    for qi in range(B):
        q_global = off_qb * B + qi

        q = tl.load(
            Q + qk_offset + q_global * d + tl.arange(0, d),
            mask=q_global < n, other=0.0,
        ).to(tl.float32)

        do = tl.load(
            DO + v_offset + q_global * e + tl.arange(0, e),
            mask=q_global < n, other=0.0,
        ).to(tl.float32)

        lse = tl.load(Lse + off_bh * n + q_global, mask=q_global < n, other=0.0)

        causal_mask = self_offset <= q_global
        qk_self = tl.sum(q[None, :] * K_self, axis=1) / tl.sqrt(float(d))  # [B]
        self_decay_bias = -s.to(tl.float32) * (q_global - self_offset).to(tl.float32)
        qk_self = qk_self + tl.where(causal_mask, self_decay_bias, 0.0)
        qk_self = tl.where(causal_mask, qk_self, float("-inf"))

        softmax_self = tl.where(causal_mask, tl.exp(qk_self - lse), 0.0)  # [B]

        dqk_self = tl.sum(do[None, :] * V_self, axis=1)                    # [B]

        # ---- 计算全局 ds = sum_j softmax_j * dqk_j (跨 self + 所有 topk blocks) ----
        ds_global = tl.sum(dqk_self * softmax_self, axis=0)                # 先累加 self block
        for ki in range(topk):
            blk_idx_   = tl.load(TopK_idx + off_bh * n * topk + q_global * topk + ki)
            valid_     = blk_idx_ >= 0
            blk_off_   = tl.where(valid_, blk_idx_, 0) * B + tl.arange(0, B)
            K_ki_ = tl.load(
                K + qk_offset + blk_off_[:, None] * d + tl.arange(0, d)[None, :],
                mask=(blk_off_[:, None] < n) & valid_, other=0.0,
            ).to(tl.float32)
            V_ki_ = tl.load(
                V + v_offset + blk_off_[:, None] * e + tl.arange(0, e)[None, :],
                mask=(blk_off_[:, None] < n) & valid_, other=0.0,
            ).to(tl.float32)
            qk_ki_ = tl.sum(q[None, :] * K_ki_, axis=1) / tl.sqrt(float(d))
            topk_bias_ = -s.to(tl.float32) * (q_global - blk_off_).to(tl.float32)
            qk_ki_ = qk_ki_ + tl.where(valid_, topk_bias_, 0.0)
            sm_ki_ = tl.where(valid_, tl.exp(qk_ki_ - lse), 0.0)
            dqk_ki_ = tl.sum(do[None, :] * V_ki_, axis=1)
            ds_global += tl.sum(dqk_ki_ * sm_ki_, axis=0)                  # 累加 top-k 贡献

        # ---- 用全局 ds_global 计算 self block 的梯度 ----
        d_attn_self = softmax_self * (dqk_self - ds_global)

        dq_accum = tl.sum(d_attn_self[:, None] * K_self, axis=0) / tl.sqrt(float(d))

        tl.atomic_add(
            DK + qk_offset + self_offset[:, None] * d + tl.arange(0, d)[None, :],
            (d_attn_self[:, None] / tl.sqrt(float(d)) * q[None, :]).to(DK.dtype.element_ty),
            mask=self_offset[:, None] < n,
        )
        tl.atomic_add(
            DV + v_offset + self_offset[:, None] * e + tl.arange(0, e)[None, :],
            (softmax_self[:, None] * do[None, :]).to(DV.dtype.element_ty),
            mask=self_offset[:, None] < n,
        )

        # ---- 用全局 ds_global 计算 top-k blocks 的梯度 (重新加载/重算 softmax) ----
        for ki in range(topk):
            blk_idx    = tl.load(TopK_idx + off_bh * n * topk + q_global * topk + ki)
            valid      = blk_idx >= 0
            blk_offset = tl.where(valid, blk_idx, 0) * B + tl.arange(0, B)

            K_ki = tl.load(
                K + qk_offset + blk_offset[:, None] * d + tl.arange(0, d)[None, :],
                mask=(blk_offset[:, None] < n) & valid, other=0.0,
            ).to(tl.float32)
            V_ki = tl.load(
                V + v_offset + blk_offset[:, None] * e + tl.arange(0, e)[None, :],
                mask=(blk_offset[:, None] < n) & valid, other=0.0,
            ).to(tl.float32)

            qk_ki = tl.sum(q[None, :] * K_ki, axis=1) / tl.sqrt(float(d))
            topk_decay_bias = -s.to(tl.float32) * (q_global - blk_offset).to(tl.float32)
            qk_ki = qk_ki + tl.where(valid, topk_decay_bias, 0.0)
            softmax_ki = tl.where(valid, tl.exp(qk_ki - lse), 0.0)

            dqk_ki    = tl.sum(do[None, :] * V_ki, axis=1)
            d_attn_ki = softmax_ki * (dqk_ki - ds_global)      # 用全局 ds_global

            dq_accum += tl.sum(d_attn_ki[:, None] * K_ki, axis=0) / tl.sqrt(float(d))

            safe_blk_offset = tl.where(valid, blk_idx, 0) * B + tl.arange(0, B)
            tl.atomic_add(
                DK + qk_offset + safe_blk_offset[:, None] * d + tl.arange(0, d)[None, :],
                (d_attn_ki[:, None] / tl.sqrt(float(d)) * q[None, :]).to(DK.dtype.element_ty),
                mask=(safe_blk_offset[:, None] < n) & valid,
            )
            tl.atomic_add(
                DV + v_offset + safe_blk_offset[:, None] * e + tl.arange(0, e)[None, :],
                (softmax_ki[:, None] * do[None, :]).to(DV.dtype.element_ty),
                mask=(safe_blk_offset[:, None] < n) & valid,
            )

        dq_old = tl.load(
            DQ + qk_offset + q_global * d + tl.arange(0, d),
            mask=q_global < n, other=0.0,
        )
        tl.store(
            DQ + qk_offset + q_global * d + tl.arange(0, d),
            (dq_old + dq_accum).to(DQ.dtype.element_ty),
            mask=q_global < n,
        )


# ---------------------------------------------------------------------------
# Backward – inter kernel (linear recurrence, WITH decay)
# ---------------------------------------------------------------------------

@triton.jit
def _bwd_inter_kernel(
    Q, K, V,
    S,            # [CHANGE] 新增: decay 参数
    DO, DQ, DK, DV,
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
    off_bh = tl.program_id(0)
    off_h  = off_bh % h                                    # [CHANGE] 新增

    qk_offset = off_bh * n * d
    v_offset  = off_bh * n * e
    o_offset  = off_bh * n * e
    S_block_ptr = S + off_h                                 # [CHANGE] 新增

    DQ_block_ptr = (
        DQ + qk_offset + tl.arange(0, CBLOCK)[:, None] * d + tl.arange(0, d)[None, :]
    )
    K_block_ptr = (
        K + qk_offset + tl.arange(0, CBLOCK)[:, None] * d + tl.arange(0, d)[None, :]
    )
    V_trans_block_ptr = (
        V + v_offset + tl.arange(0, CBLOCK)[None, :] * e + tl.arange(0, e)[:, None]
    )
    DO_block_ptr = (
        DO + o_offset + tl.arange(0, CBLOCK)[:, None] * e + tl.arange(0, e)[None, :]
    )
    off_block1 = tl.arange(0, CBLOCK)
    off_block2 = tl.arange(0, CBLOCK)
    c_array = tl.arange(0, CBLOCK)                         # [CHANGE] 新增

    # [CHANGE] 新增: 加载 decay 参数
    s = tl.load(S_block_ptr)
    block_decay = tl.exp(-s.to(tl.float32) * BLOCK)

    kv_trans = tl.zeros([e, d], dtype=tl.float32)

    ##### compute dq inter
    for i in range(NUM_BLOCK):
        for j in range(NUM_CBLOCK):
            if i > 0:
                # [CHANGE] 新增 q_decay
                q_decay = tl.exp(-s.to(tl.float32) * (j * CBLOCK + c_array[:, None]))
                do = tl.load(DO_block_ptr, mask=off_block1[:, None] < n, other=0.0).to(tl.float32)
                dq_inter = tl.dot(do, kv_trans) * q_decay   # [CHANGE] 乘以 q_decay
                dq = dq_inter + tl.load(DQ_block_ptr, mask=off_block1[:, None] < n, other=0.0)
                tl.store(DQ_block_ptr, dq.to(DQ_block_ptr.dtype.element_ty), mask=off_block1[:, None] < n)
            DQ_block_ptr += CBLOCK * d
            DO_block_ptr += CBLOCK * e
            off_block1   += CBLOCK

        kv_trans_current = tl.zeros([e, d], dtype=tl.float32)
        for j in range(NUM_CBLOCK):
            v_trans = tl.load(V_trans_block_ptr, mask=off_block2[None, :] < n, other=0.0).to(tl.float32)
            k       = tl.load(K_block_ptr,       mask=off_block2[:, None] < n, other=0.0).to(tl.float32)
            # [CHANGE] 新增 k_decay
            k_decay = tl.exp(
                -s.to(tl.float32) * (BLOCK - (j * CBLOCK + c_array[:, None]))
            )
            kv_trans_current += tl.dot(v_trans, k * k_decay)  # [CHANGE] k 乘以 k_decay
            K_block_ptr        += CBLOCK * d
            V_trans_block_ptr  += CBLOCK * e
            off_block2         += CBLOCK
        kv_trans = block_decay * kv_trans + kv_trans_current  # [CHANGE] 乘以 block_decay

    m = NUM_BLOCK * BLOCK
    off_block1 = m + tl.arange(0, CBLOCK)
    off_block2 = m + tl.arange(0, CBLOCK)

    Q_trans_block_ptr  = Q  + qk_offset + m * d + tl.arange(0, CBLOCK)[None, :] * d + tl.arange(0, d)[:, None]
    K_block_ptr        = K  + qk_offset + m * d + tl.arange(0, CBLOCK)[:, None] * d + tl.arange(0, d)[None, :]
    V_trans_block_ptr  = V  + v_offset  + m * e + tl.arange(0, CBLOCK)[None, :] * e + tl.arange(0, e)[:, None]
    DK_trans_block_ptr = DK + qk_offset + m * d + tl.arange(0, CBLOCK)[None, :] * d + tl.arange(0, d)[:, None]
    DV_block_ptr       = DV + v_offset  + m * e + tl.arange(0, CBLOCK)[:, None] * e + tl.arange(0, e)[None, :]
    DO_block_ptr       = DO + o_offset  + m * e + tl.arange(0, CBLOCK)[:, None] * e + tl.arange(0, e)[None, :]

    dkv = tl.zeros([d, e], dtype=tl.float32)

    ##### compute dk, dv inter
    for i in range(NUM_BLOCK - 1, -1, -1):
        for j in range(NUM_CBLOCK - 1, -1, -1):
            K_block_ptr        -= CBLOCK * d
            V_trans_block_ptr  -= CBLOCK * e
            DK_trans_block_ptr -= CBLOCK * d
            DV_block_ptr       -= CBLOCK * e
            off_block1         -= CBLOCK

            if i < NUM_BLOCK - 1:
                k       = tl.load(K_block_ptr,      mask=off_block1[:, None] < n, other=0.0).to(tl.float32)
                v_trans = tl.load(V_trans_block_ptr, mask=off_block1[None, :] < n, other=0.0).to(tl.float32)

                # [CHANGE] 新增 k_decay_trans 和 k_decay
                k_decay_trans = tl.exp(
                    -s.to(tl.float32) * (BLOCK - (j * CBLOCK + c_array[None, :]))
                )
                k_decay = tl.exp(
                    -s.to(tl.float32) * (BLOCK - (j * CBLOCK + c_array[:, None]))
                )
                dk_inter_trans = tl.dot(dkv, v_trans) * k_decay_trans  # [CHANGE] 乘以 k_decay_trans
                dv_inter = tl.dot(k, dkv) * k_decay                    # [CHANGE] 乘以 k_decay

                dk_trans = dk_inter_trans + tl.load(DK_trans_block_ptr, mask=off_block1[None, :] < n, other=0.0)
                dv       = dv_inter       + tl.load(DV_block_ptr,       mask=off_block1[:, None] < n, other=0.0)
                tl.store(DK_trans_block_ptr, dk_trans.to(DK_trans_block_ptr.dtype.element_ty), mask=off_block1[None, :] < n)
                tl.store(DV_block_ptr,       dv.to(DV_block_ptr.dtype.element_ty),             mask=off_block1[:, None] < n)

        dkv_current = tl.zeros([d, e], dtype=tl.float32)
        for j in range(NUM_CBLOCK - 1, -1, -1):
            DO_block_ptr      -= CBLOCK * e
            Q_trans_block_ptr -= CBLOCK * d
            off_block2        -= CBLOCK
            do      = tl.load(DO_block_ptr,      mask=off_block2[:, None] < n, other=0.0).to(tl.float32)
            q_trans = tl.load(Q_trans_block_ptr, mask=off_block2[None, :] < n, other=0.0).to(tl.float32)
            # [CHANGE] 新增 q_decay_trans
            q_decay_trans = tl.exp(-s.to(tl.float32) * (j * CBLOCK + c_array[None, :]))
            dkv_current += tl.dot(q_trans * q_decay_trans, do)  # [CHANGE] q_trans 乘以 q_decay_trans
        dkv = block_decay * dkv + dkv_current                  # [CHANGE] 乘以 block_decay


# ---------------------------------------------------------------------------
# Autograd Function
# ---------------------------------------------------------------------------

class LightningAttention2NoDecay(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, s, topk):                    # [CHANGE] 新增参数 s
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()
        s = s.contiguous()                                  # [CHANGE] 新增

        b, h, n, d = q.shape
        e = v.shape[-1]
        o   = torch.empty((b, h, n, e), dtype=q.dtype, device=q.device)
        lse = torch.empty((b * h, n),   dtype=torch.float32, device=q.device)

        BLOCK       = 64
        NUM_BLOCK   = triton.cdiv(n, BLOCK)
        BLOCK_MODEL = min(triton.next_power_of_2(e), 32)

        actual_topk = min(topk, max(NUM_BLOCK - 1, 1))
        topk_idx    = compute_topk_block_indices(q, k, B=BLOCK, topk=actual_topk)

        _fwd_kernel[(b * h, triton.cdiv(e, BLOCK_MODEL))](
            q, k, v, o, lse,
            topk_idx.view(b * h, n, actual_topk),
            s,                                              # [CHANGE] 新增传入 s
            b, h, n, d, e,
            BLOCK=BLOCK, NUM_BLOCK=NUM_BLOCK, BLOCK_MODEL=BLOCK_MODEL,
            topk=actual_topk,
        )

        ctx.save_for_backward(q, k, v, s, topk_idx, lse)   # [CHANGE] 新增保存 s
        ctx.actual_topk = actual_topk
        ctx.BLOCK       = BLOCK

        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, s, topk_idx, lse = ctx.saved_tensors      # [CHANGE] 新增 s
        topk  = ctx.actual_topk
        BLOCK = ctx.BLOCK

        q  = q.contiguous()
        k  = k.contiguous()
        v  = v.contiguous()
        s  = s.contiguous()                                 # [CHANGE] 新增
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
            s,
            h=h, n=n, d=d, e=e, B=BLOCK, topk=topk,
        )

        _bwd_inter_kernel[(b * h,)](
            q, k, v,
            s,                                              # [CHANGE] 新增传入 s
            do, dq, dk, dv,
            b, h, n, d, e,
            BLOCK=BLOCK, NUM_BLOCK=NUM_BLOCK, CBLOCK=CBLOCK, NUM_CBLOCK=NUM_CBLOCK,
        )

        return dq, dk, dv, None, None                      # [CHANGE] 多返回一个 None 对应 s


# ---------------------------------------------------------------------------
# 投影反传: 从 dq, dk, dv 和 x 得到 dQ, dK, dV 和 dx (unchanged)
# ---------------------------------------------------------------------------

def _projection_backward(x, Q, K, V, dq, dk, dv):
    """
    给定 x, Q, K, V 以及 attention 反传得到的 dq, dk, dv，
    计算对投影矩阵和输入的梯度: dQ, dK, dV。
    """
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
    """在已知 q,k,v,s,do,lse 和 topk_idx 时，运行两个 bwd kernel，返回 dq, dk, dv。"""
    q, k, v, s, do = q.contiguous(), k.contiguous(), v.contiguous(), s.contiguous(), do.contiguous()  # [CHANGE] 新增 s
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
        s,
        h=h, n=n, d=d, e=e, B=BLOCK, topk=actual_topk,
    )
    _bwd_inter_kernel[(b * h,)](
        q, k, v,
        s,                                                  # [CHANGE] 新增传入 s
        do, dq, dk, dv,
        b, h, n, d, e,
        BLOCK=BLOCK, NUM_BLOCK=NUM_BLOCK, CBLOCK=CBLOCK, NUM_CBLOCK=NUM_CBLOCK,
    )
    return dq, dk, dv


class LightningAttention2WithDecayAndProjection(torch.autograd.Function):
    """
    输入为 x 与投影矩阵 Q, K, V 以及 decay 参数 s；内部计算 q=Qx, k=Kx, v=Vx 后做 attention，
    反传时在得到 dq, dk, dv 后再算 dQ, dK, dV。
    约定: x (B, N, D), Q/K (D, D), V (D, E), s ([h]) float32; q/k (b,h,n,d), v (b,h,n,e)。
    """

    @staticmethod
    def forward(ctx, x, Q, K, V, s, topk):                 # [CHANGE] 新增参数 s
        b, n, dim = x.shape
        x = x.contiguous()
        Q, K, V = Q.contiguous(), K.contiguous(), V.contiguous()
        s = s.contiguous()                                  # [CHANGE] 新增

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
            q, k, v, o, lse,
            topk_idx.view(b * h, n, actual_topk),
            s,                                              # [CHANGE] 新增传入 s
            b, h, n, d, e,
            BLOCK=BLOCK, NUM_BLOCK=NUM_BLOCK, BLOCK_MODEL=BLOCK_MODEL,
            topk=actual_topk,
        )

        ctx.save_for_backward(x, Q, K, V, s, q, k, v, topk_idx, lse)  # [CHANGE] 新增保存 s
        ctx.actual_topk = actual_topk
        ctx.BLOCK = BLOCK
        return o

    @staticmethod
    def backward(ctx, do):
        x, Q, K, V, s, q, k, v, topk_idx, lse = ctx.saved_tensors  # [CHANGE] 新增 s
        actual_topk = ctx.actual_topk
        BLOCK = ctx.BLOCK

        dq, dk, dv = _run_bwd_kernels(q, k, v, s, do, topk_idx, lse, actual_topk, BLOCK)  # [CHANGE] 新增 s
        dx, dQ, dK, dV = _projection_backward(x, Q, K, V, dq, dk, dv)
        return dx, dQ, dK, dV, None, None                  # [CHANGE] 多返回一个 None 对应 s


def lightning_attn2_with_decay_and_projection(x, Q, K, V, s, topk: int = 2):
    """
    输入 x (B, N, D) 与投影矩阵 Q, K (D, D), V (D, E) 及 decay s ([h])；
    q=Qx, k=Kx, v=Vx 后做 attention（含 decay），反传得到 dQ, dK, dV 和 dx。
    """
    return LightningAttention2WithDecayAndProjection.apply(x, Q, K, V, s, topk)


def lightning_attn2_with_decay(q, k, v, s, topk: int = 2):
    """
    Entry point with decay. Wraps LightningAttention2NoDecay.apply.
    s: [h] float32, log-lambda per head.
    """
    return LightningAttention2NoDecay.apply(q, k, v, s, topk)