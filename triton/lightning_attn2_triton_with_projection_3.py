import math
import torch
import triton
import triton.language as tl


# =====================================================================
# 设计说明（关于"奇偶头 / 奇偶块"的分流逻辑）
# ---------------------------------------------------------------------
# 原版 Lightning Attention 2:
#   每个块内做 softmax 注意力 (intra)
#   每个块对前面所有块做线性 KV 递推 (inter)
#
# 新需求(根据文件中"注意："注释):
#   对于一个多头注意力模块, 根据头的奇偶性把 inter 部分分流:
#     * 偶数头 (head_idx % 2 == 0) 关注的历史 softmax 块是"偶数块"
#     * 奇数头 (head_idx % 2 == 1) 关注的历史 softmax 块是"奇数块"
#     * 当前块自己一定纳入 softmax (causal)
#   KV 线性递推 state 只由"异奇偶块"贡献.
#
# 本次额外的 3 条"注意："已处理:
#   [注意 1]  _fwd_kernel 内: "先load到一个向量里，然后一起softmax"
#       含义: 不要在循环里用 log-sum-exp 在线合并, 而是整体做一次 softmax.
#       实现: 采用 "两遍 softmax" ——
#             第一遍: 扫描"当前块 + 同奇偶历史块", 只为算 global_max
#             第二遍: 再扫一次, 用 global_max 做 exp, 累加 o_numer / expsum_denom
#             最后做一次归一化.
#       它在数学上等价于"把所有相关 K 先拼成一个大向量再 softmax",
#       但避免了构造 [BLOCK, NUM_BLOCK*BLOCK] 的超大张量(Triton 张量形状需 constexpr,
#       且太大会爆 register). 两遍扫描没有 scale 再相加的误差源, 比在线合并更干净.
#
#   [注意 2]  _bwd_sparse_softmax_kernel 内: "下面的循环没必要，当前块整体处理"
#       含义: 删掉 `for qi in range(B):`, 对整个 B 个 query 整体向量化.
#       实现: q 从 [D_PAD] 变成 [B, D_PAD], do 从 [e] 变成 [B, e],
#             lse 从标量变成 [B], qk/softmax 变成 [B, B] (intra) 或 [B, B] (cross),
#             dqk 变成 [B], ds_global 变成 [B]. 历史块贡献用 [B, B] 的 matmul.
#
#   [注意 3]  _bwd_inter_kernel 顶部: "d_mask_1d[None, :]没用到？要不要删掉？"
#       结论: **不删**. 经过代码审计, d_mask_1d 在 _bwd_inter_kernel 的多处 load/store
#       mask 里被实际使用(如 K_block_ptr、DQ_block_ptr、DK_trans_block_ptr、
#       Q_trans_block_ptr 等). 删掉会导致 d 不是 2 的幂时越界. 保留注释作为提醒,
#       但代码保持使用 d_mask_1d.
# =====================================================================
# 本次代码审计后的修复 (v3):
#   [修复 1] dq_old / dk_old / dv_old 在和 fp32 的 dq_accum/dk_trans/dv 相加前
#       一律 `.to(tl.float32)`, 避免与低精度(fp16/bf16)存储隐式 promote 引起告警.
#   [修复 2] 删掉 _fwd_kernel / _bwd_inter_kernel 签名里未使用的 `b: tl.constexpr`,
#       并同步修改 forward/backward 里的调用处位置参数.
#   [修复 5] _bwd_inter_kernel 里把 `tl.load(DO)`、`tl.load(K/V)`、`tl.dot` 等
#       也一并包进 `if diff_parity_i` 里, 避免在同奇偶块上做无用功 (访存 + 计算).
#
# 未改动的审计建议 (仅记录, 需要权衡才决定):
#   [建议 3] 前向两遍扫描 K_hist/V_hist 各读一次 (共 2 次). 想合并成一遍必须回到
#       log-sum-exp 在线合并, 但那会违背 [注意 1] 的"一次性 softmax"语义.
#       反向两遍扫描不可合并: 第二遍依赖第一遍算出的全局 ds_global, 这是
#       FlashAttention backward 的本质限制.
#       => 结论: 前向若追求带宽, 可回退 log-sum-exp; 反向保持两遍.
#
#   [建议 4] DK / DV 的写入当前都用 `tl.atomic_add`.
#       - cross (同奇偶历史块) 必须保留 atomic: 不同 off_qb 的 program 可能同时
#         写同一段 hist_offset 对应的 K/V 梯度, 有 race.
#       - intra (当前块自己) 可以降级成 `load + add + store`: 每个 off_qb 只写
#         自己不同的 self_offset 区段, 程序间不重叠. 降级可能省一点原子开销,
#         但 atomic_add 也正确, 为了代码一致性此处保留.
#       => 结论: cross 必须 atomic; intra 可选 atomic (目前仍用 atomic).
# =====================================================================


@triton.jit
def _fwd_kernel(
    Q,
    K,
    V,
    S,
    Out,
    Lse,
    h: tl.constexpr,
    n: tl.constexpr,
    d: tl.constexpr,
    e: tl.constexpr,
    BLOCK: tl.constexpr,
    NUM_BLOCK: tl.constexpr,
    BLOCK_MODEL: tl.constexpr,
):
    # ====== d 维 pad ======
    D_PAD: tl.constexpr = triton.next_power_of_2(d)
    d_mask_1d = tl.arange(0, D_PAD) < d          # [D_PAD]
    # =======================

    off_bh = tl.program_id(0)
    off_e  = tl.program_id(1)
    qk_offset = off_bh * n * d
    v_offset  = off_bh * n * e
    o_offset  = off_bh * n * e
    e_offset  = off_e * BLOCK_MODEL

    # ── slope -> block_decay ──
    s = tl.load(S + off_bh).to(tl.float32)
    block_decay = tl.exp(-s * BLOCK)  # 标量

    # ── head 奇偶性 ──
    head_idx    = off_bh % h
    head_parity = head_idx % 2          # 0 = 偶数头, 1 = 奇数头

    # ── Q / K^T 指针 (d -> D_PAD) ──
    Q_block_ptr       = Q   + qk_offset + tl.arange(0, D_PAD)[None, :]
    K_trans_block_ptr = K   + qk_offset + tl.arange(0, D_PAD)[:, None]
    V_block_ptr       = V   + v_offset  + e_offset + tl.arange(0, BLOCK_MODEL)[None, :]
    O_block_ptr       = Out + o_offset  + e_offset + tl.arange(0, BLOCK_MODEL)[None, :]

    off_block = tl.arange(0, BLOCK)
    index = off_block[:, None] - off_block[None, :]   # causal index (当前块内)
    kv = tl.zeros([D_PAD, BLOCK_MODEL], dtype=tl.float32)

    for i in range(NUM_BLOCK):
        block_parity = i % 2
        same_parity  = (block_parity == head_parity)

        # ─── load 当前块的 q / k^T / v ───
        q = tl.load(
            Q_block_ptr + off_block[:, None] * d,
            mask=(off_block[:, None] < n) & d_mask_1d[None, :], other=0.0,
        ).to(tl.float32)
        k_trans = tl.load(
            K_trans_block_ptr + off_block[None, :] * d,
            mask=(off_block[None, :] < n) & d_mask_1d[:, None], other=0.0,
        ).to(tl.float32)
        v = tl.load(
            V_block_ptr + off_block[:, None] * e,
            mask=off_block[:, None] < n, other=0.0,
        ).to(tl.float32)

        scale_d = 1.0 / tl.sqrt(float(d))

        # ════════════════════════════════════════════════════════════════
        # [注意 1] "先 load 到一个向量里，然后一起 softmax"
        #
        # 采用 "两遍 softmax" 的向量化写法:
        #   第一遍: 扫描 (当前块 + 所有同奇偶历史块) 的 qk, 算出 global_max
        #   第二遍: 再扫一次, 累加 exp(qk - global_max) 以及 exp(...) @ v
        #   最后一次归一化.
        # 这样, 整个 softmax 在 "一次性" 的语义下完成, 不再是 log-sum-exp 在线合并.
        # ════════════════════════════════════════════════════════════════

        # ---------- 第一遍: 计算 global_max ----------
        # 当前块内 (causal): qk = q @ k_trans / sqrt(d), index<0 处 -inf
        qk_cur = tl.dot(q, k_trans) * scale_d
        qk_cur = tl.where(index >= 0, qk_cur, float("-inf"))
        global_max = tl.max(qk_cur, axis=1)   # [BLOCK]

        for j in range(0, NUM_BLOCK):
            j_parity = j % 2
            if (j < i) and (j_parity == head_parity):
                off_block_j = j * BLOCK + tl.arange(0, BLOCK)
                k_trans_j = tl.load(
                    K + qk_offset + off_block_j[None, :] * d + tl.arange(0, D_PAD)[:, None],
                    mask=(off_block_j[None, :] < n) & d_mask_1d[:, None], other=0.0,
                ).to(tl.float32)
                qk_j = tl.dot(q, k_trans_j) * scale_d
                # 超出序列长度的位置也要屏蔽 (padding 不参与 softmax)
                qk_j = tl.where(off_block_j[None, :] < n, qk_j, float("-inf"))
                global_max = tl.maximum(global_max, tl.max(qk_j, axis=1))

        # ---------- 第二遍: 累加 numerator 和 denominator ----------
        # 当前块
        qk_exp_cur = tl.exp(qk_cur - global_max[:, None])    # index<0 处是 exp(-inf)=0
        expsum     = tl.sum(qk_exp_cur, axis=1)              # [BLOCK]
        o_numer    = tl.dot(qk_exp_cur, v)                   # [BLOCK, BLOCK_MODEL]

        for j in range(0, NUM_BLOCK):
            j_parity = j % 2
            if (j < i) and (j_parity == head_parity):
                off_block_j = j * BLOCK + tl.arange(0, BLOCK)
                k_trans_j = tl.load(
                    K + qk_offset + off_block_j[None, :] * d + tl.arange(0, D_PAD)[:, None],
                    mask=(off_block_j[None, :] < n) & d_mask_1d[:, None], other=0.0,
                ).to(tl.float32)
                v_j = tl.load(
                    V + v_offset + e_offset + off_block_j[:, None] * e + tl.arange(0, BLOCK_MODEL)[None, :],
                    mask=off_block_j[:, None] < n, other=0.0,
                ).to(tl.float32)

                qk_j     = tl.dot(q, k_trans_j) * scale_d
                qk_j     = tl.where(off_block_j[None, :] < n, qk_j, float("-inf"))
                qk_j_exp = tl.exp(qk_j - global_max[:, None])
                expsum  += tl.sum(qk_j_exp, axis=1)
                o_numer += tl.dot(qk_j_exp, v_j)

        # ---------- 归一化 ----------
        o_softmax = o_numer / expsum[:, None]
        lse       = global_max + tl.log(expsum)              # [BLOCK]
        # ════════════════════════════════════════════════════════════════

        tl.store(
            Lse + off_bh * n + off_block,
            lse.to(tl.float32),
            mask=off_block < n,
        )

        # ─── inter (KV 线性递推): 异奇偶历史块承载于 kv state ───
        o_inter = tl.dot(q, kv)
        o = o_softmax + o_inter

        tl.store(
            O_block_ptr + off_block[:, None] * e,
            o.to(O_block_ptr.dtype.element_ty),
            mask=off_block[:, None] < n,
        )

        # ─── KV state 累加: 只在异奇偶块累加 ───
        if not same_parity:
            kv = block_decay * kv + tl.dot(k_trans, v)

        off_block += BLOCK



# ---------------------------------------------------------------------------
# Backward – sparse softmax kernel  (向量化: 当前块整体处理, 删去 for qi)
# ---------------------------------------------------------------------------
# [注意 2] "下面的循环没必要，当前块整体处理"
#   原版: for qi in range(B):   每次处理一个 token 的 q / do / lse
#   新版: 一次性处理 B 个 token, 所有中间量带上 [B, ...] 维度.
#
# 形状总结(新版):
#   Q_blk    : [B, D_PAD]     (当前块的 query)
#   K_self   : [B, D_PAD]     (当前块的 key)
#   V_self   : [B, e]         (当前块的 value)
#   DO_blk   : [B, e]         (当前块的 do)
#   lse_blk  : [B]            (当前块 B 个 token 的 lse)
#   qk_self  : [B, B]         行=query, 列=key (都在当前块内)
#   softmax_self / dqk_self / d_attn_self 类似
#   历史块同奇偶贡献里用 K_hist/V_hist [B, D_PAD]/[B, e], qk_hist [B, B],
#   跨块不需要 causal mask.
#
# 关键点:
#   * causal_mask 从 [B] 标量关系变成 [B, B] 矩阵关系:
#         causal_mask[qi, kj] = (kj <= qi)          当前块内
#         历史块严格在前, 无需 causal
#   * ds_global 的 reduce 方向: 每个 query 行对所有 key 列求和 -> [B]
#   * dq 对同奇偶历史块的贡献可以直接 matmul:
#         dq += (d_attn_hist @ K_hist) / sqrt(d)    其中 d_attn_hist: [B, B], K_hist: [B, D_PAD]
#   * dk/dv 对每个历史块的贡献也变成 matmul:
#         dK_hist += (d_attn_hist^T @ q) / sqrt(d)
#         dV_hist += softmax_hist^T @ do
# ---------------------------------------------------------------------------
@triton.jit
def _bwd_sparse_softmax_kernel(
    Q, K, V,
    DO,
    DQ, DK, DV,
    Lse,         # [b*h, n] float32
    h: tl.constexpr,
    n: tl.constexpr,
    d: tl.constexpr,
    e: tl.constexpr,
    B: tl.constexpr,
    NUM_BLOCK: tl.constexpr,
):
    D_PAD: tl.constexpr = triton.next_power_of_2(d)
    d_mask_1d = tl.arange(0, D_PAD) < d

    off_bh = tl.program_id(0)
    off_qb = tl.program_id(1)

    head_idx    = off_bh % h
    head_parity = head_idx % 2

    qk_offset = off_bh * n * d
    v_offset  = off_bh * n * e

    self_offset = off_qb * B + tl.arange(0, B)          # [B]

    # ===== 当前块整体 load =====
    # Q_blk  : [B, D_PAD]
    # K_self : [B, D_PAD]
    # V_self : [B, e]
    # DO_blk : [B, e]
    # lse_blk: [B]
    Q_blk = tl.load(
        Q + qk_offset + self_offset[:, None] * d + tl.arange(0, D_PAD)[None, :],
        mask=(self_offset[:, None] < n) & d_mask_1d[None, :], other=0.0,
    ).to(tl.float32)

    K_self = tl.load(
        K + qk_offset + self_offset[:, None] * d + tl.arange(0, D_PAD)[None, :],
        mask=(self_offset[:, None] < n) & d_mask_1d[None, :], other=0.0,
    ).to(tl.float32)

    V_self = tl.load(
        V + v_offset + self_offset[:, None] * e + tl.arange(0, e)[None, :],
        mask=self_offset[:, None] < n, other=0.0,
    ).to(tl.float32)

    DO_blk = tl.load(
        DO + v_offset + self_offset[:, None] * e + tl.arange(0, e)[None, :],
        mask=self_offset[:, None] < n, other=0.0,
    ).to(tl.float32)

    lse_blk = tl.load(
        Lse + off_bh * n + self_offset,
        mask=self_offset < n, other=0.0,
    ).to(tl.float32)                                    # [B]

    cur_block_idx = off_qb
    scale_d = 1.0 / tl.sqrt(float(d))

    # ═══════════════════════════════════════════════════════════════════
    # intra (当前块内 causal softmax) 的前向重算 + 反向
    # ═══════════════════════════════════════════════════════════════════
    # qk_self[i, j]   = Q_blk[i] · K_self[j] / sqrt(d)    shape: [B, B]
    # causal_mask[i,j]= self_offset[j] <= self_offset[i]
    qk_self = tl.dot(Q_blk, tl.trans(K_self)) * scale_d           # [B, B]
    causal_mask = self_offset[None, :] <= self_offset[:, None]    # [B, B] (row=query, col=key)
    # 同时屏蔽超出 n 的 key
    valid_key = self_offset[None, :] < n                          # [1, B]
    keep_self = causal_mask & valid_key
    qk_self = tl.where(keep_self, qk_self, float("-inf"))

    softmax_self = tl.where(keep_self, tl.exp(qk_self - lse_blk[:, None]), 0.0)   # [B, B]

    # dqk_self[i, j] = DO_blk[i] · V_self[j]     shape: [B, B]
    dqk_self = tl.dot(DO_blk, tl.trans(V_self))                   # [B, B]

    # ds_global[i] = sum_j softmax_all[i, j] * dqk_all[i, j]
    # 先从 intra 部分开始累加, 再加上同奇偶历史块
    ds_global = tl.sum(softmax_self * dqk_self, axis=1)           # [B]

    # ═══════════════════════════════════════════════════════════════════
    # 第一遍扫描历史同奇偶块: 完成 ds_global 的累加
    # ═══════════════════════════════════════════════════════════════════
    for jb in range(0, NUM_BLOCK):
        jb_parity = jb % 2
        if (jb < cur_block_idx) and (jb_parity == head_parity):
            hist_offset = jb * B + tl.arange(0, B)                # [B]
            K_hist = tl.load(
                K + qk_offset + hist_offset[:, None] * d + tl.arange(0, D_PAD)[None, :],
                mask=(hist_offset[:, None] < n) & d_mask_1d[None, :], other=0.0,
            ).to(tl.float32)                                      # [B, D_PAD]
            V_hist = tl.load(
                V + v_offset + hist_offset[:, None] * e + tl.arange(0, e)[None, :],
                mask=hist_offset[:, None] < n, other=0.0,
            ).to(tl.float32)                                      # [B, e]

            qk_hist   = tl.dot(Q_blk, tl.trans(K_hist)) * scale_d # [B, B]
            valid_hist_k = hist_offset[None, :] < n               # [1, B]
            qk_hist   = tl.where(valid_hist_k, qk_hist, float("-inf"))
            sm_hist   = tl.where(valid_hist_k, tl.exp(qk_hist - lse_blk[:, None]), 0.0)  # [B, B]
            dqk_hist  = tl.dot(DO_blk, tl.trans(V_hist))          # [B, B]
            ds_global += tl.sum(sm_hist * dqk_hist, axis=1)       # [B]

    # ═══════════════════════════════════════════════════════════════════
    # intra 部分对 dq / dk / dv 的贡献  (一次性)
    # ═══════════════════════════════════════════════════════════════════
    # d_attn_self[i, j] = softmax_self[i, j] * (dqk_self[i, j] - ds_global[i])
    d_attn_self = softmax_self * (dqk_self - ds_global[:, None])  # [B, B]

    # dq_accum: [B, D_PAD]
    dq_accum = tl.dot(d_attn_self, K_self) * scale_d              # (B,B) @ (B,D_PAD) = (B,D_PAD)

    # dK_self += d_attn_self^T @ Q_blk / sqrt(d)     shape: [B, D_PAD]
    dK_self_contrib = tl.dot(tl.trans(d_attn_self), Q_blk) * scale_d
    tl.atomic_add(
        DK + qk_offset + self_offset[:, None] * d + tl.arange(0, D_PAD)[None, :],
        dK_self_contrib.to(DK.dtype.element_ty),
        mask=(self_offset[:, None] < n) & d_mask_1d[None, :],
    )

    # dV_self += softmax_self^T @ DO_blk       shape: [B, e]
    dV_self_contrib = tl.dot(tl.trans(softmax_self), DO_blk)
    tl.atomic_add(
        DV + v_offset + self_offset[:, None] * e + tl.arange(0, e)[None, :],
        dV_self_contrib.to(DV.dtype.element_ty),
        mask=self_offset[:, None] < n,
    )

    # ═══════════════════════════════════════════════════════════════════
    # 第二遍扫描历史同奇偶块: 累加到 dq / dK_hist / dV_hist
    # (和第一遍分开, 是因为 ds_global 在第一遍结束后才定型)
    # ═══════════════════════════════════════════════════════════════════
    for jb in range(0, NUM_BLOCK):
        jb_parity = jb % 2
        if (jb < cur_block_idx) and (jb_parity == head_parity):
            hist_offset = jb * B + tl.arange(0, B)
            K_hist = tl.load(
                K + qk_offset + hist_offset[:, None] * d + tl.arange(0, D_PAD)[None, :],
                mask=(hist_offset[:, None] < n) & d_mask_1d[None, :], other=0.0,
            ).to(tl.float32)
            V_hist = tl.load(
                V + v_offset + hist_offset[:, None] * e + tl.arange(0, e)[None, :],
                mask=hist_offset[:, None] < n, other=0.0,
            ).to(tl.float32)

            qk_hist      = tl.dot(Q_blk, tl.trans(K_hist)) * scale_d
            valid_hist_k = hist_offset[None, :] < n
            qk_hist      = tl.where(valid_hist_k, qk_hist, float("-inf"))
            sm_hist      = tl.where(valid_hist_k, tl.exp(qk_hist - lse_blk[:, None]), 0.0)
            dqk_hist     = tl.dot(DO_blk, tl.trans(V_hist))

            d_attn_hist  = sm_hist * (dqk_hist - ds_global[:, None])     # [B, B]

            # dq 累加: [B, D_PAD]
            dq_accum += tl.dot(d_attn_hist, K_hist) * scale_d

            # dK_hist += d_attn_hist^T @ Q_blk / sqrt(d)
            dK_hist_contrib = tl.dot(tl.trans(d_attn_hist), Q_blk) * scale_d
            tl.atomic_add(
                DK + qk_offset + hist_offset[:, None] * d + tl.arange(0, D_PAD)[None, :],
                dK_hist_contrib.to(DK.dtype.element_ty),
                mask=(hist_offset[:, None] < n) & d_mask_1d[None, :],
            )
            # dV_hist += softmax_hist^T @ DO_blk
            dV_hist_contrib = tl.dot(tl.trans(sm_hist), DO_blk)
            tl.atomic_add(
                DV + v_offset + hist_offset[:, None] * e + tl.arange(0, e)[None, :],
                dV_hist_contrib.to(DV.dtype.element_ty),
                mask=hist_offset[:, None] < n,
            )

    # ═══════════════════════════════════════════════════════════════════
    # 写回 DQ  (整个块一次写回)
    # ═══════════════════════════════════════════════════════════════════
    # 显式把 dq_old 升到 fp32 再加, 避免与 fp32 的 dq_accum 隐式 promote 触发告警
    dq_old = tl.load(
        DQ + qk_offset + self_offset[:, None] * d + tl.arange(0, D_PAD)[None, :],
        mask=(self_offset[:, None] < n) & d_mask_1d[None, :], other=0.0,
    ).to(tl.float32)
    tl.store(
        DQ + qk_offset + self_offset[:, None] * d + tl.arange(0, D_PAD)[None, :],
        (dq_old + dq_accum).to(DQ.dtype.element_ty),
        mask=(self_offset[:, None] < n) & d_mask_1d[None, :],
    )


# ---------------------------------------------------------------------------
# Backward – inter kernel
# ---------------------------------------------------------------------------
# [注意 3] "d_mask_1d[None, :]没用到？要不要删掉？"
#   -> 审计后确认 d_mask_1d 在本 kernel 的多处 load/store mask 里被实际使用
#      (例如 K_block_ptr / DQ_block_ptr / DK_trans_block_ptr / Q_trans_block_ptr
#       对应的 load 和 store). 一旦 d 不是 2 的幂, 删除它会让 D_PAD 维度越界.
#   结论: 保留, 不删.
# ---------------------------------------------------------------------------
@triton.jit
def _bwd_inter_kernel(
    Q, K, V, DO, DQ, DK, DV,
    S,
    h: tl.constexpr,
    n: tl.constexpr,
    d: tl.constexpr,
    e: tl.constexpr,
    BLOCK: tl.constexpr,
    NUM_BLOCK: tl.constexpr,
    CBLOCK: tl.constexpr,
    NUM_CBLOCK: tl.constexpr,
):
    D_PAD: tl.constexpr = triton.next_power_of_2(d)
    d_mask_1d = tl.arange(0, D_PAD) < d            # 在下方多个 load/store 的 mask 中使用

    off_bh = tl.program_id(0)

    s = tl.load(S + off_bh).to(tl.float32)
    block_decay = tl.exp(-s * BLOCK)

    head_idx    = off_bh % h
    head_parity = head_idx % 2

    qk_offset = off_bh * n * d
    v_offset  = off_bh * n * e
    o_offset  = off_bh * n * e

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

    off_block1 = tl.arange(0, CBLOCK)
    off_block2 = tl.arange(0, CBLOCK)
    kv_trans   = tl.zeros([e, D_PAD], dtype=tl.float32)

    for i in range(NUM_BLOCK):
        diff_parity_i = ((i % 2) != head_parity)

        for j in range(NUM_CBLOCK):
            if i > 0:
                # [修改 5] 把 DO 的 load、kv_trans 的 dot 以及 DQ 的 load/store
                # 一起包进 if diff_parity_i, 避免在"同奇偶"块上做无用功
                if diff_parity_i:
                    do = tl.load(DO_block_ptr, mask=off_block1[:, None] < n, other=0.0).to(tl.float32)
                    dq_inter = tl.dot(do, kv_trans)                        # fp32
                    # [修改 1] 显式把 DQ 旧值升到 fp32, 避免与 fp32 的 dq_inter 隐式 promote
                    dq_old = tl.load(
                        DQ_block_ptr,
                        mask=(off_block1[:, None] < n) & d_mask_1d[None, :], other=0.0,
                    ).to(tl.float32)
                    dq = dq_inter + dq_old
                    tl.store(
                        DQ_block_ptr,
                        dq.to(DQ_block_ptr.dtype.element_ty),
                        mask=(off_block1[:, None] < n) & d_mask_1d[None, :],
                    )
            DQ_block_ptr += CBLOCK * d
            DO_block_ptr += CBLOCK * e
            off_block1   += CBLOCK

        kv_trans_current = tl.zeros([e, D_PAD], dtype=tl.float32)
        for j in range(NUM_CBLOCK):
            v_trans = tl.load(V_trans_block_ptr, mask=off_block2[None, :] < n, other=0.0).to(tl.float32)
            k       = tl.load(K_block_ptr,       mask=(off_block2[:, None] < n) & d_mask_1d[None, :], other=0.0).to(tl.float32)
            kv_trans_current  += tl.dot(v_trans, k)
            K_block_ptr        += CBLOCK * d
            V_trans_block_ptr  += CBLOCK * e
            off_block2         += CBLOCK

        if diff_parity_i:
            kv_trans = block_decay * kv_trans + kv_trans_current

    m = NUM_BLOCK * BLOCK
    off_block1 = m + tl.arange(0, CBLOCK)
    off_block2 = m + tl.arange(0, CBLOCK)

    Q_trans_block_ptr  = Q  + qk_offset + m * d + tl.arange(0, CBLOCK)[None, :] * d + tl.arange(0, D_PAD)[:, None]
    K_block_ptr        = K  + qk_offset + m * d + tl.arange(0, CBLOCK)[:, None] * d + tl.arange(0, D_PAD)[None, :]
    V_trans_block_ptr  = V  + v_offset  + m * e + tl.arange(0, CBLOCK)[None, :] * e + tl.arange(0, e)[:, None]
    DK_trans_block_ptr = DK + qk_offset + m * d + tl.arange(0, CBLOCK)[None, :] * d + tl.arange(0, D_PAD)[:, None]
    DV_block_ptr       = DV + v_offset  + m * e + tl.arange(0, CBLOCK)[:, None] * e + tl.arange(0, e)[None, :]
    DO_block_ptr       = DO + o_offset  + m * e + tl.arange(0, CBLOCK)[:, None] * e + tl.arange(0, e)[None, :]

    dkv = tl.zeros([D_PAD, e], dtype=tl.float32)

    for i in range(NUM_BLOCK - 1, -1, -1):
        diff_parity_i = ((i % 2) != head_parity)

        for j in range(NUM_CBLOCK - 1, -1, -1):
            K_block_ptr        -= CBLOCK * d
            V_trans_block_ptr  -= CBLOCK * e
            DK_trans_block_ptr -= CBLOCK * d
            DV_block_ptr       -= CBLOCK * e
            off_block1         -= CBLOCK

            if i < NUM_BLOCK - 1:
                # [修改 5] 把 k / v_trans 的 load 和 dot 都移进 if diff_parity_i,
                # 同奇偶块完全跳过这里所有访存与计算
                if diff_parity_i:
                    k       = tl.load(K_block_ptr,      mask=(off_block1[:, None] < n) & d_mask_1d[None, :], other=0.0).to(tl.float32)
                    v_trans = tl.load(V_trans_block_ptr, mask=off_block1[None, :] < n, other=0.0).to(tl.float32)

                    # [修改 1] 显式把 DK^T / DV 的旧值升到 fp32 再加, 与 fp32 的 dot 结果对齐
                    dk_old = tl.load(
                        DK_trans_block_ptr,
                        mask=(off_block1[None, :] < n) & d_mask_1d[:, None], other=0.0,
                    ).to(tl.float32)
                    dv_old = tl.load(
                        DV_block_ptr,
                        mask=off_block1[:, None] < n, other=0.0,
                    ).to(tl.float32)
                    dk_trans = tl.dot(dkv, v_trans) + dk_old
                    dv       = tl.dot(k, dkv)       + dv_old
                    tl.store(DK_trans_block_ptr, dk_trans.to(DK_trans_block_ptr.dtype.element_ty), mask=(off_block1[None, :] < n) & d_mask_1d[:, None])
                    tl.store(DV_block_ptr,       dv.to(DV_block_ptr.dtype.element_ty),             mask=off_block1[:, None] < n)

        dkv_current = tl.zeros([D_PAD, e], dtype=tl.float32)
        for j in range(NUM_CBLOCK - 1, -1, -1):
            DO_block_ptr      -= CBLOCK * e
            Q_trans_block_ptr -= CBLOCK * d
            off_block2        -= CBLOCK
            do      = tl.load(DO_block_ptr,      mask=off_block2[:, None] < n, other=0.0).to(tl.float32)
            q_trans = tl.load(Q_trans_block_ptr, mask=(off_block2[None, :] < n) & d_mask_1d[:, None], other=0.0).to(tl.float32)
            dkv_current += tl.dot(q_trans, do)

        if diff_parity_i:
            dkv = block_decay * dkv + dkv_current


# ---------------------------------------------------------------------------
# autograd.Function
# ---------------------------------------------------------------------------
class LightningAttention2NoDecay(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, s):
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()
        s = s.contiguous()

        b, h, n, d = q.shape
        e = v.shape[-1]
        if s.numel() == h:
            s = s.view(1, h).expand(b, h).reshape(-1).contiguous()
        else:
            assert s.numel() == b * h, f"s shape mismatch: {s.shape}"
        o   = torch.empty((b, h, n, e), dtype=q.dtype, device=q.device)
        lse = torch.empty((b * h, n),   dtype=torch.float32, device=q.device)

        BLOCK       = 64
        NUM_BLOCK   = triton.cdiv(n, BLOCK)
        BLOCK_MODEL = min(triton.next_power_of_2(e), 32)

        _fwd_kernel[(b * h, triton.cdiv(e, BLOCK_MODEL))](
            q, k, v, s, o, lse,
            h, n, d, e,
            BLOCK=BLOCK, NUM_BLOCK=NUM_BLOCK, BLOCK_MODEL=BLOCK_MODEL,
        )

        ctx.save_for_backward(q, k, v, s, lse)
        ctx.BLOCK = BLOCK
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, s, lse = ctx.saved_tensors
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

        _bwd_sparse_softmax_kernel[(b * h, NUM_BLOCK)](
            q, k, v, do, dq, dk, dv,
            lse,
            h=h, n=n, d=d, e=e, B=BLOCK, NUM_BLOCK=NUM_BLOCK,
        )

        _bwd_inter_kernel[(b * h,)](
            q, k, v, do, dq, dk, dv,
            s,
            h, n, d, e,
            BLOCK=BLOCK, NUM_BLOCK=NUM_BLOCK, CBLOCK=CBLOCK, NUM_CBLOCK=NUM_CBLOCK,
        )

        return dq, dk, dv, None


def lightning_attn2_no_decay(q, k, v, s):
    """
    Entry point. Wraps LightningAttention2NoDecay.apply with a default topk.
    autograd.Function.apply does not support default arguments, so we wrap here.
    """
    return LightningAttention2NoDecay.apply(q, k, v, s)