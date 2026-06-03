# Copyright (c) 2024 Doraemonzzz
# Modified: intra attention replaced with causal softmax attention;
#           inter attention uses top-k sparse block selection.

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
    Out,
    Lse,          # 新增: [b*h, n] float32，保存每个 token 的 log-sum-exp
    TopK_idx,     # 新增: [b*h, n, topk] int32，top-k 块索引（已由 Python 端算好）
    b: tl.constexpr,
    h: tl.constexpr,
    n: tl.constexpr,
    d: tl.constexpr,
    e: tl.constexpr,
    BLOCK: tl.constexpr,
    NUM_BLOCK: tl.constexpr,
    BLOCK_MODEL: tl.constexpr,
    topk: tl.constexpr,   # 新增
):
    off_bh = tl.program_id(0)
    off_e  = tl.program_id(1)
    qk_offset = off_bh * n * d
    v_offset  = off_bh * n * e
    o_offset  = off_bh * n * e
    e_offset  = off_e * BLOCK_MODEL

    Q_block_ptr       = Q   + qk_offset + tl.arange(0, d)[None, :]
    K_trans_block_ptr = K   + qk_offset + tl.arange(0, d)[:, None]
    V_block_ptr       = V   + v_offset  + e_offset + tl.arange(0, BLOCK_MODEL)[None, :]
    O_block_ptr       = Out + o_offset  + e_offset + tl.arange(0, BLOCK_MODEL)[None, :]

    off_block = tl.arange(0, BLOCK)
    index = off_block[:, None] - off_block[None, :]   # causal index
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
        qk = tl.dot(q, k_trans) / tl.sqrt(float(d))
        qk = tl.where(index >= 0, qk, float("-inf"))
        qk_max     = tl.max(qk, axis=1)                 # [BLOCK]
        qk_exp     = tl.exp(qk - qk_max[:, None])
        # o_intra 暂存未归一化形式: sum_exp(qk - qk_max) * v
        # 最终在循环结束后用全局 lse 重新归一化
        o_intra    = tl.dot(qk_exp, v)                  # [BLOCK, BLOCK_MODEL] 未归一化

        # ---- 计算全局 running_max / running_expsum (含 top-k 块)，同步累加 o_intra ----
        # 先从 intra 的结果初始化
        running_max    = qk_max                          # [BLOCK]
        running_expsum = tl.sum(qk_exp, axis=1)         # [BLOCK]

        # 向量化 top-k 累加：对每个 ki，同时处理 BLOCK 个 token
        for ki in range(topk):
            # 加载当前块内所有 token 的 top-k 第 ki 个块索引，形状 [BLOCK]
            tk_ptrs = (
                TopK_idx
                + off_bh * n * topk
                + off_block * topk          # [BLOCK] 每个 token 的基地址
                + ki
            )
            valid_token = off_block < n     # [BLOCK]
            b_idx = tl.load(tk_ptrs, mask=valid_token, other=-1)  # [BLOCK] int32

            valid = (b_idx >= 0) & valid_token   # [BLOCK]

            # 对每个 token t，其 top-k 块起始位置 = b_idx[t] * BLOCK
            # K_ki[t, j] = K[off_bh, b_idx[t]*BLOCK + j, :]
            # 由于每个 token 的 b_idx 不同，需逐 token 处理（Triton 不支持 gather 矩阵）
            # 改为：对每个 token t，用 t_mask 向量化控制，在同一个 ki 循环内串行处理
            for t in range(BLOCK):
                t_mask      = tl.arange(0, BLOCK) == t   # [BLOCK]
                b_idx_t     = tl.sum(tl.where(t_mask, b_idx, 0))        # 标量
                valid_t     = tl.sum(tl.where(t_mask, valid.to(tl.int32), 0)) > 0
                blk_off     = tl.where(valid_t, b_idx_t, 0) * BLOCK + tl.arange(0, BLOCK)

                K_ki = tl.load(
                    K + qk_offset + blk_off[:, None] * d + tl.arange(0, d)[None, :],
                    mask=(blk_off[:, None] < n) & valid_t, other=0.0,
                ).to(tl.float32)                         # [BLOCK, d]

                V_ki = tl.load(
                    V + v_offset + e_offset + blk_off[:, None] * e,
                    mask=(blk_off[:, None] < n) & valid_t, other=0.0,
                ).to(tl.float32)                         # [BLOCK, BLOCK_MODEL]

                # q_t: token t 的 query 向量 [d]，用 t_mask 从 q[BLOCK, d] 中提取
                q_t   = tl.sum(tl.where(t_mask[:, None], q, 0.0), axis=0)  # [d]

                # qk_ki: token t 对 ki 块内各 token 的相似度 [BLOCK]
                qk_ki = tl.sum(q_t[None, :] * K_ki, axis=1) / tl.sqrt(float(d))
                qk_ki = tl.where((blk_off < n) & valid_t, qk_ki, float("-inf"))

                # running_max_t / running_expsum_t: 标量，token t 当前的统计量
                running_max_t    = tl.sum(tl.where(t_mask, running_max,    0.0))
                running_expsum_t = tl.sum(tl.where(t_mask, running_expsum, 0.0))

                new_max_t    = tl.maximum(running_max_t, tl.max(qk_ki, axis=0))
                new_expsum_t = (
                    running_expsum_t * tl.exp(running_max_t - new_max_t)
                    + tl.sum(tl.exp(qk_ki - new_max_t), axis=0)
                )

                exp_ki    = tl.exp(qk_ki - new_max_t)              # [BLOCK]
                rescale_t = tl.exp(running_max_t - new_max_t)      # 标量

                # 更新 o_intra 第 t 行：rescale 旧值 + 累加新 top-k 贡献
                # exp_ki: [BLOCK], V_ki: [BLOCK, BLOCK_MODEL]
                # tl.dot(exp_ki[None,:], V_ki): [1, BLOCK_MODEL]，squeeze 后广播给第 t 行
                topk_contrib = tl.dot(exp_ki[None, :], V_ki)       # [1, BLOCK_MODEL]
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

        # 用全局 lse 对 o_intra 归一化: softmax = exp(x - lse)，分母已含在 expsum 中
        # o_intra[t] 当前存的是 sum_j exp(qk_j - running_max[t]) * v_j
        # 归一化: o_intra[t] /= running_expsum[t]  即 * exp(running_max[t] - lse[t]) / 1
        #       = o_intra[t] / running_expsum[t]
        o_intra = o_intra / running_expsum[:, None]                  # [BLOCK, BLOCK_MODEL]

        # lse[token] = running_max + log(running_expsum)
        lse = running_max + tl.log(running_expsum)                   # [BLOCK]
        tl.store(
            Lse + off_bh * n + off_block,
            lse.to(tl.float32),
            mask=off_block < n,
        )

        # inter: linear recurrence
        o_inter = tl.dot(q, kv)
        o = o_intra + o_inter

        tl.store(
            O_block_ptr + off_block[:, None] * e,
            o.to(O_block_ptr.dtype.element_ty),
            mask=off_block[:, None] < n,
        )
        kv += tl.dot(k_trans, v)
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

    q_block_idx = off_q // B                          # 运行时标量
    actual_k    = tl.minimum(q_block_idx, topk)       # 运行时标量

    S_ptr  = Scores_buf + off_bh * n * T + off_q * T + tl.arange(0, T)
    scores = tl.load(S_ptr, mask=tl.arange(0, T) < T, other=float("-inf"))

    # 因果掩码: 向量与运行时标量比较，合法
    t_idx  = tl.arange(0, T)
    scores = tl.where(t_idx < q_block_idx, scores, float("-inf"))

    TK_ptr = TopK_idx + off_bh * n * topk + off_q * topk
    used   = tl.zeros([T], dtype=tl.float32)

    for i in range(topk):                             # i 是编译期常量
        masked       = tl.where(used == 0, scores, float("-inf"))
        best         = tl.argmax(masked, axis=0)

        # 运行时选择: i < actual_k 写 best，否则写 -1
        val_to_store = tl.where(i < actual_k, best, -1)
        tl.store(TK_ptr + i, val_to_store)

        # 运行时选择: 只在有效列时更新 used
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
# Backward – sparse softmax kernel
# ---------------------------------------------------------------------------

@triton.jit
def _bwd_sparse_softmax_kernel(
    Q, K, V,
    DO,
    DQ, DK, DV,
    Lse,         # [b*h, n] float32，前向保存的 log-sum-exp
    TopK_idx,    # [b*h, n, topk]
    h: tl.constexpr,   # 新增：head 数，用于从 off_bh 提取 off_h（no-decay 版 S 未用，保留接口一致）
    n: tl.constexpr,
    d: tl.constexpr,
    e: tl.constexpr,
    B: tl.constexpr,
    topk: tl.constexpr,
):
    """
    Softmax backward，Pass 1 已移至前向保存为 Lse，此处直接读取。
    softmax(x_i) = exp(x_i - lse)，lse = running_max + log(running_expsum)。

    修复：ds 必须跨 self block + 所有 top-k blocks 全局累加后，
    再统一用 ds_global 计算各 block 的 d_attn，否则梯度不正确。
    （原错误版本对每个 block 单独算局部 ds，导致梯度错误。）
    """
    off_bh = tl.program_id(0)
    off_qb = tl.program_id(1)

    qk_offset = off_bh * n * d
    v_offset  = off_bh * n * e

    self_offset = off_qb * B + tl.arange(0, B)   # [B]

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
        qk_self = tl.sum(q[None, :] * K_self, axis=1) / tl.sqrt(float(d))
        qk_self = tl.where(causal_mask, qk_self, float("-inf"))

        softmax_self = tl.where(causal_mask, tl.exp(qk_self - lse), 0.0)  # [B]

        dqk_self = tl.sum(do[None, :] * V_self, axis=1)                    # [B]

        # ---- 计算全局 ds = sum_j softmax_j * dqk_j（跨 self + 所有 topk blocks）----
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
            sm_ki_ = tl.where(valid_, tl.exp(qk_ki_ - lse), 0.0)
            dqk_ki_ = tl.sum(do[None, :] * V_ki_, axis=1)
            ds_global += tl.sum(dqk_ki_ * sm_ki_, axis=0)                  # 累加 top-k 贡献

        # ---- 用全局 ds_global 计算 self block 的梯度 ----
        dq_accum = tl.zeros([d], dtype=tl.float32)

        d_attn_self = softmax_self * (dqk_self - ds_global)

        dq_accum += tl.sum(d_attn_self[:, None] * K_self, axis=0) / tl.sqrt(float(d))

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

        # ---- 用全局 ds_global 计算 top-k blocks 的梯度（重新加载/重算 softmax）----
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

            qk_ki      = tl.sum(q[None, :] * K_ki, axis=1) / tl.sqrt(float(d))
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
# Backward – inter kernel (linear recurrence, unchanged)
# ---------------------------------------------------------------------------

@triton.jit
def _bwd_inter_kernel(
    Q, K, V, DO, DQ, DK, DV,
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

    qk_offset = off_bh * n * d
    v_offset  = off_bh * n * e
    o_offset  = off_bh * n * e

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
    kv_trans = tl.zeros([e, d], dtype=tl.float32)

    for i in range(NUM_BLOCK):
        for j in range(NUM_CBLOCK):
            if i > 0:
                do = tl.load(DO_block_ptr, mask=off_block1[:, None] < n, other=0.0).to(tl.float32)
                dq_inter = tl.dot(do, kv_trans)
                dq = dq_inter + tl.load(DQ_block_ptr, mask=off_block1[:, None] < n, other=0.0)
                tl.store(DQ_block_ptr, dq.to(DQ_block_ptr.dtype.element_ty), mask=off_block1[:, None] < n)
            DQ_block_ptr += CBLOCK * d
            DO_block_ptr += CBLOCK * e
            off_block1   += CBLOCK

        kv_trans_current = tl.zeros([e, d], dtype=tl.float32)
        for j in range(NUM_CBLOCK):
            v_trans = tl.load(V_trans_block_ptr, mask=off_block2[None, :] < n, other=0.0).to(tl.float32)
            k       = tl.load(K_block_ptr,       mask=off_block2[:, None] < n, other=0.0).to(tl.float32)
            kv_trans_current  += tl.dot(v_trans, k)
            K_block_ptr        += CBLOCK * d
            V_trans_block_ptr  += CBLOCK * e
            off_block2         += CBLOCK
        kv_trans += kv_trans_current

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

                dk_trans = tl.dot(dkv, v_trans) + tl.load(DK_trans_block_ptr, mask=off_block1[None, :] < n, other=0.0)
                dv       = tl.dot(k, dkv)       + tl.load(DV_block_ptr,       mask=off_block1[:, None] < n, other=0.0)
                tl.store(DK_trans_block_ptr, dk_trans.to(DK_trans_block_ptr.dtype.element_ty), mask=off_block1[None, :] < n)
                tl.store(DV_block_ptr,       dv.to(DV_block_ptr.dtype.element_ty),             mask=off_block1[:, None] < n)

        dkv_current = tl.zeros([d, e], dtype=tl.float32)
        for j in range(NUM_CBLOCK - 1, -1, -1):
            DO_block_ptr      -= CBLOCK * e
            Q_trans_block_ptr -= CBLOCK * d
            off_block2        -= CBLOCK
            do      = tl.load(DO_block_ptr,      mask=off_block2[:, None] < n, other=0.0).to(tl.float32)
            q_trans = tl.load(Q_trans_block_ptr, mask=off_block2[None, :] < n, other=0.0).to(tl.float32)
            dkv_current += tl.dot(q_trans, do)
        dkv += dkv_current


# ---------------------------------------------------------------------------
# Autograd Function
# ---------------------------------------------------------------------------

class LightningAttention2NoDecay(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, topk):
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()

        b, h, n, d = q.shape
        e = v.shape[-1]
        o   = torch.empty((b, h, n, e), dtype=q.dtype, device=q.device)
        lse = torch.empty((b * h, n),   dtype=torch.float32, device=q.device)  # 新增

        BLOCK       = 64
        NUM_BLOCK   = triton.cdiv(n, BLOCK)
        BLOCK_MODEL = min(triton.next_power_of_2(e), 32)

        # guard: at most (NUM_BLOCK - 1) prior blocks available
        actual_topk = min(topk, max(NUM_BLOCK - 1, 1))
        topk_idx    = compute_topk_block_indices(q, k, B=BLOCK, topk=actual_topk)

        _fwd_kernel[(b * h, triton.cdiv(e, BLOCK_MODEL))](
            q, k, v, o, lse,                              # 新增 lse
            topk_idx.view(b * h, n, actual_topk),         # 新增 TopK_idx
            b, h, n, d, e,
            BLOCK=BLOCK, NUM_BLOCK=NUM_BLOCK, BLOCK_MODEL=BLOCK_MODEL,
            topk=actual_topk,                             # 新增
        )

        ctx.save_for_backward(q, k, v, topk_idx, lse)    # 新增 lse
        ctx.actual_topk = actual_topk
        ctx.BLOCK       = BLOCK

        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, topk_idx, lse = ctx.saved_tensors    # 新增 lse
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
            lse,            # 新增
            topk_idx_flat,
            h=h, n=n, d=d, e=e, B=BLOCK, topk=topk,
        )

        _bwd_inter_kernel[(b * h,)](
            q, k, v, do, dq, dk, dv,
            b, h, n, d, e,
            BLOCK=BLOCK, NUM_BLOCK=NUM_BLOCK, CBLOCK=CBLOCK, NUM_CBLOCK=NUM_CBLOCK,
        )

        return dq, dk, dv, None


# ---------------------------------------------------------------------------
# 投影反传: 从 dq, dk, dv 和 x 得到 dQ, dK, dV 和 dx
# 约定: q = x @ Q^T, k = x @ K^T, v = x @ V^T (PyTorch linear)
#       x (B, N, D), Q/K (D, D), V (D, E); q/k (b,h,n,d), v (b,h,n,e)
# 嵌入说明: 若你已有 q,k,v 的 bwd（只算到 dq,dk,dv），在得到 dq,dk,dv 后
#           调用 _projection_backward(x, Q, K, V, dq, dk, dv) 即可得到 dQ,dK,dV。
#           若希望一步到位用 x 和 Q,K,V 训练，直接使用 lightning_attn2_no_decay_with_projection。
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

    # (b, h, n, d) -> (b, n, h*d) = (b, n, D)
    dq_flat = dq.permute(0, 2, 1, 3).reshape(b, n, -1)
    dk_flat = dk.permute(0, 2, 1, 3).reshape(b, n, -1)
    dv_flat = dv.permute(0, 2, 1, 3).reshape(b, n, -1)

    # d(L)/d(Q): 若 q = x @ Q^T，则 grad_Q = x^T @ dq_flat (对 batch*seq 求和)
    dQ = torch.einsum("bnd,bne->de", x, dq_flat)
    dK = torch.einsum("bnd,bne->de", x, dk_flat)
    dV = torch.einsum("bnd,bne->de", x, dv_flat)

    # d(L)/d(x): 若 q = x @ Q^T，则 grad_x += dq_flat @ Q (对三个投影求和)
    dx = torch.einsum("bne,de->bnd", dq_flat, Q) \
         + torch.einsum("bne,de->bnd", dk_flat, K) \
         + torch.einsum("bne,de->bnd", dv_flat, V)

    return dx, dQ, dK, dV


def _run_bwd_kernels(q, k, v, do, topk_idx, lse, actual_topk, BLOCK):
    """在已知 q,k,v,do,lse 和 topk_idx 时，运行两个 bwd kernel，返回 dq, dk, dv。"""
    q, k, v, do = q.contiguous(), k.contiguous(), v.contiguous(), do.contiguous()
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
        lse,            # 新增
        topk_idx_flat,
        h=h, n=n, d=d, e=e, B=BLOCK, topk=actual_topk,
    )
    _bwd_inter_kernel[(b * h,)](
        q, k, v, do, dq, dk, dv,
        b, h, n, d, e,
        BLOCK=BLOCK, NUM_BLOCK=NUM_BLOCK, CBLOCK=CBLOCK, NUM_CBLOCK=NUM_CBLOCK,
    )
    return dq, dk, dv


class LightningAttention2NoDecayWithProjection(torch.autograd.Function):
    """
    输入为 x 与投影矩阵 Q, K, V；内部计算 q=Qx, k=Kx, v=Vx 后做 attention，
    反传时在得到 dq, dk, dv 后再算 dQ, dK, dV。
    约定: x (B, N, D), Q/K (D, D), V (D, E); q/k (b,h,n,d), v (b,h,n,e)。
    """

    @staticmethod
    def forward(ctx, x, Q, K, V, topk):
        b, n, dim = x.shape
        x = x.contiguous()
        Q, K, V = Q.contiguous(), K.contiguous(), V.contiguous()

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
        lse = torch.empty((b * h, n),   dtype=torch.float32, device=q.device)  # 新增

        actual_topk = min(topk, max(NUM_BLOCK - 1, 1))
        topk_idx = compute_topk_block_indices(q, k, B=BLOCK, topk=actual_topk)

        _fwd_kernel[(b * h, triton.cdiv(e, BLOCK_MODEL))](
            q, k, v, o, lse,                              # 新增 lse
            topk_idx.view(b * h, n, actual_topk),         # 新增 TopK_idx
            b, h, n, d, e,
            BLOCK=BLOCK, NUM_BLOCK=NUM_BLOCK, BLOCK_MODEL=BLOCK_MODEL,
            topk=actual_topk,                             # 新增
        )

        ctx.save_for_backward(x, Q, K, V, q, k, v, topk_idx, lse)  # 新增 lse
        ctx.actual_topk = actual_topk
        ctx.BLOCK = BLOCK
        return o

    @staticmethod
    def backward(ctx, do):
        x, Q, K, V, q, k, v, topk_idx, lse = ctx.saved_tensors  # 新增 lse
        actual_topk = ctx.actual_topk
        BLOCK = ctx.BLOCK

        dq, dk, dv = _run_bwd_kernels(q, k, v, do, topk_idx, lse, actual_topk, BLOCK)  # 新增 lse
        dx, dQ, dK, dV = _projection_backward(x, Q, K, V, dq, dk, dv)
        return dx, dQ, dK, dV, None


def lightning_attn2_no_decay_with_projection(x, Q, K, V, topk: int = 2):
    """
    输入 x (B, N, D) 与投影矩阵 Q, K (D, D), V (D, E)；
    q=Qx, k=Kx, v=Vx 后做 attention，反传得到 dQ, dK, dV 和 dx。
    """
    return LightningAttention2NoDecayWithProjection.apply(x, Q, K, V, topk)


def lightning_attn2_no_decay(q, k, v, topk: int = 2):
    """
    Entry point. Wraps LightningAttention2NoDecay.apply with a default topk.
    autograd.Function.apply does not support default arguments, so we wrap here.
    """
    return LightningAttention2NoDecay.apply(q, k, v, topk)