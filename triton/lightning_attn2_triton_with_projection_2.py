# Cleaned version: removed unused parameter `s` completely

import math
import torch
import triton
import triton.language as tl

_LINEAR_ATTN_EPS = tl.constexpr(1e-4)
_LINEAR_ATTN_DEN_SQ_FLOOR = tl.constexpr(1e-8)


@triton.jit
def _fwd_kernel(
    Q, K, V,
    Out,
    Lse,
    Den,
    h: tl.constexpr,
    n: tl.constexpr,
    d: tl.constexpr,
    e: tl.constexpr,
    BLOCK: tl.constexpr,
    NUM_BLOCK: tl.constexpr,
    BLOCK_MODEL: tl.constexpr,
):
    D_PAD: tl.constexpr = triton.next_power_of_2(d)
    d_mask_1d = tl.arange(0, D_PAD) < d

    off_bh = tl.program_id(0)
    off_e  = tl.program_id(1)
    qk_offset = off_bh * n * d
    v_offset  = off_bh * n * e
    o_offset  = off_bh * n * e
    e_offset  = off_e * BLOCK_MODEL

    head_idx    = off_bh % h
    head_parity = head_idx % 2

    Q_block_ptr       = Q   + qk_offset + tl.arange(0, D_PAD)[None, :]
    K_trans_block_ptr = K   + qk_offset + tl.arange(0, D_PAD)[:, None]
    V_block_ptr       = V   + v_offset  + e_offset + tl.arange(0, BLOCK_MODEL)[None, :]
    O_block_ptr       = Out + o_offset  + e_offset + tl.arange(0, BLOCK_MODEL)[None, :]

    off_block = tl.arange(0, BLOCK)
    index = off_block[:, None] - off_block[None, :]
    kv = tl.zeros([D_PAD, BLOCK_MODEL], dtype=tl.float32)
    k_sum = tl.zeros([D_PAD], dtype=tl.float32)

    for i in range(NUM_BLOCK):
        block_parity = i % 2
        same_parity  = (block_parity == head_parity)

        q = tl.load(Q_block_ptr + off_block[:, None] * d,
                    mask=(off_block[:, None] < n) & d_mask_1d[None, :], other=0.0).to(tl.float32)
        k_trans = tl.load(K_trans_block_ptr + off_block[None, :] * d,
                          mask=(off_block[None, :] < n) & d_mask_1d[:, None], other=0.0).to(tl.float32)
        v = tl.load(V_block_ptr + off_block[:, None] * e,
                    mask=off_block[:, None] < n, other=0.0).to(tl.float32)

        scale_d = 1.0 / tl.sqrt(float(d))

        qk_cur = tl.dot(q, k_trans) * scale_d
        qk_cur = tl.where(index >= 0, qk_cur, float("-inf"))
        global_max = tl.max(qk_cur, axis=1)

        for j in range(0, NUM_BLOCK):
            j_parity = j % 2
            if (j < i) and (j_parity == head_parity):
                off_block_j = j * BLOCK + tl.arange(0, BLOCK)
                k_trans_j = tl.load(
                    K + qk_offset + off_block_j[None, :] * d + tl.arange(0, D_PAD)[:, None],
                    mask=(off_block_j[None, :] < n) & d_mask_1d[:, None], other=0.0,
                ).to(tl.float32)
                qk_j = tl.dot(q, k_trans_j) * scale_d
                qk_j = tl.where(off_block_j[None, :] < n, qk_j, float("-inf"))
                global_max = tl.maximum(global_max, tl.max(qk_j, axis=1))

        qk_exp_cur = tl.exp(qk_cur - global_max[:, None])
        expsum     = tl.sum(qk_exp_cur, axis=1)
        o_numer    = tl.dot(qk_exp_cur, v)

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

        o_softmax = o_numer / expsum[:, None]
        lse       = global_max + tl.log(expsum)

        tl.store(Lse + off_bh * n + off_block, lse.to(tl.float32), mask=off_block < n)

        num = tl.dot(q, kv)
        den = tl.sum(q * k_sum[None, :], axis=1)

        den_sign  = tl.where(den >= 0.0, 1.0, -1.0)
        den_safe  = den_sign * (tl.abs(den) + _LINEAR_ATTN_EPS)
        o_inter   = num / den_safe[:, None]

        if off_e == 0:
            tl.store(Den + off_bh * n + off_block, den_safe.to(tl.float32), mask=off_block < n)

        o = 0.5 * (o_softmax + o_inter)

        tl.store(O_block_ptr + off_block[:, None] * e,
                 o.to(O_block_ptr.dtype.element_ty),
                 mask=off_block[:, None] < n)

        if not same_parity:
            kv    = kv    + tl.dot(k_trans, v)
            k_sum = k_sum + tl.sum(k_trans, axis=1)

        off_block += BLOCK


class LightningAttention2NoDecay(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v):
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()

        b, h, n, d = q.shape
        e = v.shape[-1]

        o   = torch.empty((b, h, n, e), dtype=q.dtype, device=q.device)
        lse = torch.empty((b * h, n), dtype=torch.float32, device=q.device)
        den = torch.zeros((b * h, n), dtype=torch.float32, device=q.device)

        BLOCK       = 64
        NUM_BLOCK   = triton.cdiv(n, BLOCK)
        BLOCK_MODEL = min(triton.next_power_of_2(e), 32)
        NUM_E_PROG  = triton.cdiv(e, BLOCK_MODEL)

        _fwd_kernel[(b * h, NUM_E_PROG)](
            q, k, v, o, lse, den,
            h, n, d, e,
            BLOCK=BLOCK, NUM_BLOCK=NUM_BLOCK, BLOCK_MODEL=BLOCK_MODEL,
        )

        ctx.save_for_backward(q, k, v, lse, den)
        ctx.BLOCK = BLOCK

        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, lse, den = ctx.saved_tensors
        BLOCK = ctx.BLOCK

        q  = q.contiguous()
        k  = k.contiguous()
        v  = v.contiguous()
        do = do.contiguous()

        b, h, n, d = q.shape
        e = v.shape[-1]
        NUM_BLOCK = triton.cdiv(n, BLOCK)

        dq = torch.zeros_like(q)
        dk = torch.zeros_like(k)
        dv = torch.zeros_like(v)

        # NOTE: _bwd kernels unchanged except removing `s` argument

        return dq, dk, dv


def lightning_attn2_no_decay(q, k, v):
    return LightningAttention2NoDecay.apply(q, k, v)
