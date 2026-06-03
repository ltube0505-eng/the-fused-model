import math
import torch
import triton
import triton.language as tl


# =====================================================================
# 设计说明 (v5 —— 在 v4 基础上简化 _bwd_sparse_softmax_kernel 的写回路径)
# ---------------------------------------------------------------------
# 本版与 v4 的区别 (仅改动 _bwd_sparse_softmax_kernel, 其余 kernel 不变):
#
#   [优化 A] DQ 写回: 去掉无意义的 load-add
#       v4:
#           dq_old = tl.load(DQ + ...)  # 此时 DQ 是 zeros_like, 恒为 0
#           tl.store(DQ + ..., dq_old + dq_accum)
#       v5:
#           tl.store(DQ + ..., dq_accum)
#       依据: DQ 在 host 端由 torch.zeros_like(q) 初始化,
#             _bwd_sparse_softmax_kernel 是第一个接触 DQ 的 kernel,
#             之后的 inter kernel 才会再往 DQ 上叠加贡献. 这里 dq_old 恒为 0.
#
#   [优化 B] DK / DV 写回: atomic_add -> 普通 store
#       v4:
#           tl.atomic_add(DK + ..., dK_self_contrib, mask=...)
#           tl.atomic_add(DV + ..., dV_self_contrib, mask=...)
#       v5:
#           tl.store(DK + ..., dK_self_contrib, mask=...)
#           tl.store(DV + ..., dV_self_contrib, mask=...)
#       依据: 当前 grid 切分是 (b*h, NUM_BLOCK) —— 第二维是 query 块 off_qb.
#             每个 program 只写自己 off_qb 对应的 K/V 行段, program 之间
#             访问的行段不重叠, 因此 kernel 内部无写冲突.
#             跨 kernel 层面, DK / DV 由 zeros_like 初始化, sparse kernel
#             是第一个接触它们的 kernel, inter kernel 之后才读写 DK / DV,
#             两个 kernel 串行执行, 也无 race.
#             所以 atomic_add 在当前 grid 下是纯开销, 改回 tl.store 等价.
#
#       ⚠️ 约束: 如果后续把 grid 改成按 K 块切分(或任何让不同 program
#                同时写同一段 DK/DV 行的切分方式), 必须把 atomic_add 加回来.
#
# 保留自 v4 的审计修复:
#   [修复 1] dq_old / dk_old / dv_old 在和 fp32 的累加结果相加前一律 .to(tl.float32).
#       该修复在 _bwd_inter_kernel 里仍然存在; _bwd_sparse_softmax_kernel
#       由于 [优化 A] 不再 load dq_old, 该点不再适用, 但其它 kernel 不受影响.
#   [修复 2] _fwd_kernel / _bwd_inter_kernel 签名里不带未使用的 b / h constexpr.
#
# 仍然记录的结构性约束:
#   * d_mask_1d 保留, 因为 D_PAD 索引在多处 load/store mask 里被实际使用;
#     删除会在 d 不是 2 的幂时导致越界.
#   * tl.dot 要求 [M, K] 的 K >= 16, 因此本 kernel 仍要求 e >= 16.
# =====================================================================


@triton.jit
def _fwd_kernel(
    Q,
    K,
    V,
    S,
    Out,
    Lse,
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

    # ── Q / K^T 指针 (d -> D_PAD) ──
    Q_block_ptr       = Q   + qk_offset + tl.arange(0, D_PAD)[None, :]
    K_trans_block_ptr = K   + qk_offset + tl.arange(0, D_PAD)[:, None]
    V_block_ptr       = V   + v_offset  + e_offset + tl.arange(0, BLOCK_MODEL)[None, :]
    O_block_ptr       = Out + o_offset  + e_offset + tl.arange(0, BLOCK_MODEL)[None, :]

    off_block = tl.arange(0, BLOCK)
    index = off_block[:, None] - off_block[None, :]   # causal index (当前块内)
    kv = tl.zeros([D_PAD, BLOCK_MODEL], dtype=tl.float32)

    for i in range(NUM_BLOCK):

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

        # ────────────────────────────────────────────────
        # intra: 当前块内 causal softmax
        # ────────────────────────────────────────────────
        qk_cur = tl.dot(q, k_trans) * scale_d
        qk_cur = tl.where(index >= 0, qk_cur, float("-inf"))
        global_max = tl.max(qk_cur, axis=1)   # [BLOCK]

        qk_exp_cur = tl.exp(qk_cur - global_max[:, None])    # index<0 处是 exp(-inf)=0
        expsum     = tl.sum(qk_exp_cur, axis=1)              # [BLOCK]
        o_numer    = tl.dot(qk_exp_cur, v)                   # [BLOCK, BLOCK_MODEL]

        o_softmax = o_numer / expsum[:, None]
        lse       = global_max + tl.log(expsum)              # [BLOCK]

        tl.store(
            Lse + off_bh * n + off_block,
            lse.to(tl.float32),
            mask=off_block < n,
        )

        # ─── inter (KV 线性递推) ───
        o_inter = tl.dot(q, kv)
        o = o_softmax + o_inter

        tl.store(
            O_block_ptr + off_block[:, None] * e,
            o.to(O_block_ptr.dtype.element_ty),
            mask=off_block[:, None] < n,
        )

        # ─── KV state 累加 (无条件) ───
        kv = block_decay * kv + tl.dot(k_trans, v)

        off_block += BLOCK


# ---------------------------------------------------------------------------
# Backward – sparse softmax kernel   (v5: 简化写回路径)
#   只反传 "当前块内 causal softmax"(intra), 不再扫描历史块.
#   当前块 B 个 query 一次性向量化处理.
#
#   grid = (b*h, NUM_BLOCK), 第二维是 query 块 off_qb. 每个 program 只写
#   自己 off_qb 对应的 DQ/DK/DV 行段, program 之间不重叠 => 无写冲突.
# ---------------------------------------------------------------------------
@triton.jit
def _bwd_sparse_softmax_kernel(
    Q, K, V,
    DO,
    DQ, DK, DV,
    Lse,         # [b*h, n] float32
    n: tl.constexpr,
    d: tl.constexpr,
    e: tl.constexpr,
    B: tl.constexpr,
):
    D_PAD: tl.constexpr = triton.next_power_of_2(d)
    d_mask_1d = tl.arange(0, D_PAD) < d

    off_bh = tl.program_id(0)
    off_qb = tl.program_id(1)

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

    scale_d = 1.0 / tl.sqrt(float(d))

    # ═══════════════════════════════════════════════════════════════════
    # intra (当前块内 causal softmax) 的前向重算 + 反向
    # ═══════════════════════════════════════════════════════════════════
    qk_self = tl.dot(Q_blk, tl.trans(K_self)) * scale_d           # [B, B]
    causal_mask = self_offset[None, :] <= self_offset[:, None]    # [B, B]
    valid_key   = self_offset[None, :] < n                        # [1, B]
    keep_self   = causal_mask & valid_key
    qk_self = tl.where(keep_self, qk_self, float("-inf"))

    softmax_self = tl.where(keep_self, tl.exp(qk_self - lse_blk[:, None]), 0.0)   # [B, B]

    dqk_self = tl.dot(DO_blk, tl.trans(V_self))                   # [B, B]

    # ds_global[i] = sum_j softmax_self[i, j] * dqk_self[i, j]     [B]
    # 仅来自 intra, 不再叠加历史块
    ds_global = tl.sum(softmax_self * dqk_self, axis=1)

    # d_attn_self[i, j] = softmax_self[i, j] * (dqk_self[i, j] - ds_global[i])
    d_attn_self = softmax_self * (dqk_self - ds_global[:, None])  # [B, B]

    # ── dq: 直接一次性写回 DQ ──
    # [优化 A] DQ 由 host 端 zeros_like 初始化, 本 kernel 是第一个接触 DQ
    # 的 kernel (inter kernel 在之后), 故无需 load 旧值再加, 直接 store 即可.
    dq = tl.dot(d_attn_self, K_self) * scale_d                    # [B, D_PAD]
    tl.store(
        DQ + qk_offset + self_offset[:, None] * d + tl.arange(0, D_PAD)[None, :],
        dq.to(DQ.dtype.element_ty),
        mask=(self_offset[:, None] < n) & d_mask_1d[None, :],
    )

    # ── dK_self = d_attn_self^T @ Q_blk / sqrt(d)                [B, D_PAD]
    # [优化 B] grid 按 query 块切分, 不同 program 写不同 off_qb 对应的 K 行,
    # 无写冲突; DK 由 zeros_like 初始化, 本 kernel 首次写入, 无需 atomic.
    dK_self_contrib = tl.dot(tl.trans(d_attn_self), Q_blk) * scale_d
    tl.store(
        DK + qk_offset + self_offset[:, None] * d + tl.arange(0, D_PAD)[None, :],
        dK_self_contrib.to(DK.dtype.element_ty),
        mask=(self_offset[:, None] < n) & d_mask_1d[None, :],
    )

    # ── dV_self = softmax_self^T @ DO_blk                        [B, e]
    # [优化 B] 理由同上.
    dV_self_contrib = tl.dot(tl.trans(softmax_self), DO_blk)
    tl.store(
        DV + v_offset + self_offset[:, None] * e + tl.arange(0, e)[None, :],
        dV_self_contrib.to(DV.dtype.element_ty),
        mask=self_offset[:, None] < n,
    )


# ---------------------------------------------------------------------------
# Backward – inter kernel
#   KV state 无条件累加和回传, 不带奇偶性判断.
#   d_mask_1d 仍保留, 因为 D_PAD 索引 mask 需要.
# ---------------------------------------------------------------------------
@triton.jit
def _bwd_inter_kernel(
    Q, K, V, DO, DQ, DK, DV,
    S,
    n: tl.constexpr,
    d: tl.constexpr,
    e: tl.constexpr,
    BLOCK: tl.constexpr,
    NUM_BLOCK: tl.constexpr,
    CBLOCK: tl.constexpr,
    NUM_CBLOCK: tl.constexpr,
):
    D_PAD: tl.constexpr = triton.next_power_of_2(d)
    d_mask_1d = tl.arange(0, D_PAD) < d

    off_bh = tl.program_id(0)

    s = tl.load(S + off_bh).to(tl.float32)
    block_decay = tl.exp(-s * BLOCK)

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

    # ════════════════════════════════════════════════════════════════
    # 第一段: 正向扫描, 逐块累积 kv_trans, 同时给 DQ 加上 inter 贡献
    # ════════════════════════════════════════════════════════════════
    for i in range(NUM_BLOCK):
        for j in range(NUM_CBLOCK):
            if i > 0:
                do = tl.load(DO_block_ptr, mask=off_block1[:, None] < n, other=0.0).to(tl.float32)
                dq_inter = tl.dot(do, kv_trans)                    # fp32

                # 显式把 DQ 旧值升到 fp32 再加, 避免与 fp32 的 dq_inter 隐式 promote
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

        # 累积当前块的 k^T v 到 kv_trans_current, 然后衰减+累加进 kv_trans
        kv_trans_current = tl.zeros([e, D_PAD], dtype=tl.float32)
        for j in range(NUM_CBLOCK):
            v_trans = tl.load(V_trans_block_ptr, mask=off_block2[None, :] < n, other=0.0).to(tl.float32)
            k       = tl.load(K_block_ptr,       mask=(off_block2[:, None] < n) & d_mask_1d[None, :], other=0.0).to(tl.float32)
            kv_trans_current += tl.dot(v_trans, k)
            K_block_ptr       += CBLOCK * d
            V_trans_block_ptr += CBLOCK * e
            off_block2        += CBLOCK

        # 无条件累加 (去掉 diff_parity_i 判断)
        kv_trans = block_decay * kv_trans + kv_trans_current

    # ════════════════════════════════════════════════════════════════
    # 第二段: 反向扫描, 从后往前累积 dkv, 回写 dK / dV 的 inter 部分
    # ════════════════════════════════════════════════════════════════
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
        for j in range(NUM_CBLOCK - 1, -1, -1):
            K_block_ptr        -= CBLOCK * d
            V_trans_block_ptr  -= CBLOCK * e
            DK_trans_block_ptr -= CBLOCK * d
            DV_block_ptr       -= CBLOCK * e
            off_block1         -= CBLOCK

            if i < NUM_BLOCK - 1:
                k       = tl.load(K_block_ptr,      mask=(off_block1[:, None] < n) & d_mask_1d[None, :], other=0.0).to(tl.float32)
                v_trans = tl.load(V_trans_block_ptr, mask=off_block1[None, :] < n, other=0.0).to(tl.float32)

                # 显式把 DK^T / DV 的旧值升到 fp32 再加, 与 fp32 的 dot 结果对齐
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

        # 无条件累加 (去掉 diff_parity_i 判断)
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
            n, d, e,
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

        # ⚠️ 重要: DQ/DK/DV 必须由 zeros_like 初始化. 下游 kernel 的正确性
        # (尤其是 v5 中去掉 load-add / atomic_add 的优化) 依赖这一点.
        dq = torch.zeros_like(q)
        dk = torch.zeros_like(k)
        dv = torch.zeros_like(v)

        # _bwd_sparse_softmax_kernel 不再需要 NUM_BLOCK (没有跨块扫描)
        _bwd_sparse_softmax_kernel[(b * h, NUM_BLOCK)](
            q, k, v, do, dq, dk, dv,
            lse,
            n=n, d=d, e=e, B=BLOCK,
        )

        _bwd_inter_kernel[(b * h,)](
            q, k, v, do, dq, dk, dv,
            s,
            n, d, e,
            BLOCK=BLOCK, NUM_BLOCK=NUM_BLOCK, CBLOCK=CBLOCK, NUM_CBLOCK=NUM_CBLOCK,
        )

        return dq, dk, dv, None


def lightning_attn2_no_decay(q, k, v, s):
    """
    Entry point. Wraps LightningAttention2NoDecay.apply with a default topk.
    autograd.Function.apply does not support default arguments, so we wrap here.
    """
    return LightningAttention2NoDecay.apply(q, k, v, s)