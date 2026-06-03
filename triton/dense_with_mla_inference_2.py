"""
推理阶段的 Attention Kernel(标准 causal softmax,两遍扫描,和训练 kernel 对齐)
============================================================================

为什么要专门写推理 kernel
------------------------
训练 kernel (lightning_attn2_triton_with_projection_2.py) 假设 q 和 k 在时间轴
同长(都是 n),按 NUM_BLOCK 个 BLOCK 同步迭代。推理场景:
    prefill 首次 : N_q == N_kv       (past_len = 0)
    decode 每步  : N_q == 1,  N_kv = T  (past_len = T-1)
    chunked      : N_q == C,  N_kv = T  (past_len = T-C)
直接复用训练 kernel 会错:n=N_q=1 时只看到当前 token 自己,输出退化成 v_current,
逐步 decode 塌缩到重复 token。

n_q / off_qb 说明
-----------------
n_q      : 本次 forward 的 query 时间步数 (N_q)
off_qb   : program_id(1),表示本 program 处理 q 的哪一段
BLOCK_Q  : 每个 program 处理多少个 q token
grid     : (B*H, ceil(N_q / BLOCK_Q), ceil(Dv / BLOCK_DV))
  每个 program 覆盖 q_local = off_qb*BLOCK_Q + [0, BLOCK_Q)
  对应绝对位置 q_abs = q_local + past_len

与训练 kernel 的算式对齐
----------------------
训练 kernel 用"两遍 softmax":
  第一遍扫所有相关 key 拿到 global_max
  第二遍用 global_max 做 exp(qk - global_max),累加 expsum 和 o_numer
  最后 o = o_numer / expsum
本 kernel 完全复用这个模式(见下方两遍循环),这样:
  * 和训练同样"减 max 保数值稳定"的 softmax
  * 和训练同样的浮点累加顺序,误差谱一致

不做奇偶块分流(按用户说明),这里就是纯 causal softmax。
"""

import math
import torch
import triton
import triton.language as tl


# =====================================================================
# Triton kernel
# =====================================================================
@triton.jit
def _infer_fwd_kernel(
    Q, K, V, Out,
    n_q: tl.constexpr,
    n_kv: tl.constexpr,
    past_len: tl.constexpr,
    d: tl.constexpr,
    dv: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_KV: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    NUM_KV_BLOCK: tl.constexpr,
):
    # d 维度 padding(Triton 要求 2 的幂)
    D_PAD: tl.constexpr = triton.next_power_of_2(d)
    d_mask_1d = tl.arange(0, D_PAD) < d

    off_bh = tl.program_id(0)
    off_qb = tl.program_id(1)   # 沿 N_q 的块索引
    off_dv = tl.program_id(2)   # 沿 Dv 的块索引(Dv 小于 BLOCK_DV 时只有一片)

    qk_offset = off_bh * n_q  * d
    k_offset  = off_bh * n_kv * d
    v_offset  = off_bh * n_kv * dv
    o_offset  = off_bh * n_q  * dv

    # ── 本 program 负责的 q token ──────────────────────────────
    q_local = off_qb * BLOCK_Q + tl.arange(0, BLOCK_Q)    # [BLOCK_Q]
    q_valid = q_local < n_q
    q_abs   = q_local + past_len                           # 绝对位置,用于 causal

    # ── load q (一次就好, 后面两遍扫描复用) ──────────────────
    q_ptrs = (
        Q + qk_offset
        + q_local[:, None] * d
        + tl.arange(0, D_PAD)[None, :]
    )
    q = tl.load(
        q_ptrs,
        mask=q_valid[:, None] & d_mask_1d[None, :],
        other=0.0,
    ).to(tl.float32)

    scale_d = 1.0 / tl.sqrt(float(d))

    # ── dv 通道切片 ──────────────────────────────────────────
    dv_local = off_dv * BLOCK_DV + tl.arange(0, BLOCK_DV)  # [BLOCK_DV]
    dv_valid = dv_local < dv

    # ══════════════════════════════════════════════════════════
    # 第一遍扫描: 计算 global_max [BLOCK_Q]
    # ──────────────────────────────────────────────────────────
    # 和训练 kernel 一致: 先扫完所有 key 拿全局 max, 用于数值稳定的 exp(qk - max)
    # ══════════════════════════════════════════════════════════
    global_max = tl.full([BLOCK_Q], float("-inf"), dtype=tl.float32)

    for kv_start in tl.range(0, NUM_KV_BLOCK * BLOCK_KV, BLOCK_KV):
        kv_local = kv_start + tl.arange(0, BLOCK_KV)       # [BLOCK_KV]
        kv_valid = kv_local < n_kv

        # causal: kv_local <= q_abs
        causal = kv_local[None, :] <= q_abs[:, None]       # [BLOCK_Q, BLOCK_KV]
        keep   = causal & kv_valid[None, :] & q_valid[:, None]

        # load k^T : [D_PAD, BLOCK_KV]
        k_trans_ptrs = (
            K + k_offset
            + kv_local[None, :] * d
            + tl.arange(0, D_PAD)[:, None]
        )
        k_trans = tl.load(
            k_trans_ptrs,
            mask=kv_valid[None, :] & d_mask_1d[:, None],
            other=0.0,
        ).to(tl.float32)

        qk = tl.dot(q, k_trans) * scale_d                  # [BLOCK_Q, BLOCK_KV]
        qk = tl.where(keep, qk, float("-inf"))

        block_max = tl.max(qk, axis=1)                      # [BLOCK_Q]
        global_max = tl.maximum(global_max, block_max)

    # ══════════════════════════════════════════════════════════
    # 第二遍扫描: 用 global_max 计算 expsum 和 o_numer
    # ──────────────────────────────────────────────────────────
    # exp(qk - global_max) 就是训练 kernel 里 "除以 max" 的标准写法
    # (减 max 等价于同乘 e^{-max}, 分子分母相消, 纯数值稳定用)
    # ══════════════════════════════════════════════════════════
    expsum  = tl.zeros([BLOCK_Q], dtype=tl.float32)
    o_numer = tl.zeros([BLOCK_Q, BLOCK_DV], dtype=tl.float32)

    for kv_start in tl.range(0, NUM_KV_BLOCK * BLOCK_KV, BLOCK_KV):
        kv_local = kv_start + tl.arange(0, BLOCK_KV)
        kv_valid = kv_local < n_kv

        causal = kv_local[None, :] <= q_abs[:, None]
        keep   = causal & kv_valid[None, :] & q_valid[:, None]

        # 重新 load k^T (和训练 kernel 一样, 第二遍重读, 不存中间结果)
        k_trans_ptrs = (
            K + k_offset
            + kv_local[None, :] * d
            + tl.arange(0, D_PAD)[:, None]
        )
        k_trans = tl.load(
            k_trans_ptrs,
            mask=kv_valid[None, :] & d_mask_1d[:, None],
            other=0.0,
        ).to(tl.float32)

        qk = tl.dot(q, k_trans) * scale_d
        qk = tl.where(keep, qk, float("-inf"))

        # 防御: 若本 q 整行在本块内全被 mask, global_max 可能仍是 -inf (极端情况)
        #       用 where 避开 exp(-inf - -inf) = nan
        qk_exp = tl.where(
            global_max[:, None] == float("-inf"),
            0.0,
            tl.exp(qk - global_max[:, None]),              # ← "减 max" 在这里
        )

        expsum += tl.sum(qk_exp, axis=1)

        # load v : [BLOCK_KV, BLOCK_DV]
        v_ptrs = (
            V + v_offset
            + kv_local[:, None] * dv
            + dv_local[None, :]
        )
        v = tl.load(
            v_ptrs,
            mask=kv_valid[:, None] & dv_valid[None, :],
            other=0.0,
        ).to(tl.float32)

        o_numer += tl.dot(qk_exp.to(v.dtype), v)

    # ── 归一化 & 写回 ───────────────────────────────────────
    safe_expsum = tl.where(expsum > 0, expsum, 1.0)
    o = o_numer / safe_expsum[:, None]
    o = tl.where(expsum[:, None] > 0, o, 0.0)

    o_ptrs = (
        Out + o_offset
        + q_local[:, None] * dv
        + dv_local[None, :]
    )
    tl.store(
        o_ptrs,
        o.to(Out.dtype.element_ty),
        mask=q_valid[:, None] & dv_valid[None, :],
    )


# =====================================================================
# Python 入口
# =====================================================================
def lightning_attn2_infer(
    q: torch.Tensor,            # [B, H, N_q,  D]
    k: torch.Tensor,            # [B, H, N_kv, D]
    v: torch.Tensor,            # [B, H, N_kv, Dv]
    past_len: int,
) -> torch.Tensor:
    """
    标准 causal softmax attention (两遍扫描版), prefill + decode 通用。

    约定:
      - q/k/v 已完成 RoPE、GQA 的 repeat_kv (H 指 q_heads 数)
      - past_len = N_kv - N_q, 表示历史 token 数
      - 内部 fp32 累加, 输出 cast 回 q.dtype
      - softmax 采用 "减 global_max" 的标准数值稳定写法, 和训练 kernel 一致

    Returns:
      o : [B, H, N_q, Dv]
    """
    assert q.dim() == 4 and k.dim() == 4 and v.dim() == 4
    B, H, N_q, D = q.shape
    B2, H2, N_kv, D2 = k.shape
    B3, H3, N_kv2, Dv = v.shape
    assert B == B2 == B3, f"batch mismatch: {B}, {B2}, {B3}"
    assert H == H2 == H3, f"heads mismatch: {H}, {H2}, {H3} (记得 GQA repeat_kv)"
    assert D == D2,       f"head_dim mismatch: q D={D}, k D={D2}"
    assert N_kv == N_kv2, f"N_kv mismatch: k={N_kv}, v={N_kv2}"
    assert N_kv == past_len + N_q, (
        f"N_kv={N_kv} 不等于 past_len({past_len}) + N_q({N_q})"
    )
    assert past_len >= 0, f"past_len={past_len} 不能为负"

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()

    q_ = q.reshape(B * H, N_q,  D)
    k_ = k.reshape(B * H, N_kv, D)
    v_ = v.reshape(B * H, N_kv, Dv)
    o  = torch.empty((B * H, N_q, Dv), dtype=q.dtype, device=q.device)

    # ── block 大小选择 ─────────────────────────────────────
    # decode (N_q=1) 取 BLOCK_Q=1 避免浪费
    # prefill 取 64 (和训练 BLOCK 一致, 对 L2 友好)
    if N_q == 1:
        BLOCK_Q = 1
    elif N_q < 16:
        BLOCK_Q = triton.next_power_of_2(N_q)
    else:
        BLOCK_Q = 64
    BLOCK_KV = 64
    BLOCK_DV = triton.next_power_of_2(Dv)
    NUM_KV_BLOCK = triton.cdiv(N_kv, BLOCK_KV)

    grid = (B * H, triton.cdiv(N_q, BLOCK_Q), triton.cdiv(Dv, BLOCK_DV))

    _infer_fwd_kernel[grid](
        q_, k_, v_, o,
        n_q=N_q,
        n_kv=N_kv,
        past_len=past_len,
        d=D,
        dv=Dv,
        BLOCK_Q=BLOCK_Q,
        BLOCK_KV=BLOCK_KV,
        BLOCK_DV=BLOCK_DV,
        NUM_KV_BLOCK=NUM_KV_BLOCK,
    )

    return o.reshape(B, H, N_q, Dv)


# =====================================================================
# 参考实现(纯 PyTorch, 用于正确性校验)
# =====================================================================
@torch.no_grad()
def _reference(q, k, v, past_len):
    B, H, N_q, D = q.shape
    _, _, N_kv, Dv = v.shape
    assert N_kv == past_len + N_q

    device = q.device
    q_abs = (torch.arange(N_q, device=device) + past_len).view(1, 1, N_q, 1)
    k_abs = torch.arange(N_kv, device=device).view(1, 1, 1, N_kv)
    causal = k_abs <= q_abs

    scale = 1.0 / math.sqrt(D)
    qf, kf, vf = q.float(), k.float(), v.float()
    scores = torch.einsum("bhqd,bhkd->bhqk", qf, kf) * scale
    scores = scores.masked_fill(~causal, float("-inf"))

    all_masked = torch.isinf(scores).all(dim=-1, keepdim=True)
    scores_safe = torch.where(all_masked, torch.zeros_like(scores), scores)
    probs = torch.softmax(scores_safe, dim=-1)
    probs = torch.where(all_masked, torch.zeros_like(probs), probs)

    out = torch.einsum("bhqk,bhkd->bhqd", probs, vf)
    return out.to(q.dtype)


# =====================================================================
# 自测
# =====================================================================
if __name__ == "__main__":
    if not torch.cuda.is_available():
        print("需要 CUDA。")
        raise SystemExit(0)

    torch.manual_seed(0)
    device = "cuda"
    dtype = torch.float32

    def run(N_q, past_len, B=2, H=4, D=64, Dv=64, tag=""):
        N_kv = past_len + N_q
        q = torch.randn(B, H, N_q,  D,  device=device, dtype=dtype)
        k = torch.randn(B, H, N_kv, D,  device=device, dtype=dtype)
        v = torch.randn(B, H, N_kv, Dv, device=device, dtype=dtype)
        o_ref = _reference(q, k, v, past_len)
        o_tri = lightning_attn2_infer(q, k, v, past_len)
        diff = (o_ref - o_tri).abs()
        print(f"[{tag:<28}] N_q={N_q:<4d} past={past_len:<5d} N_kv={N_kv:<5d} "
              f"max_err={diff.max().item():.2e}  mean_err={diff.mean().item():.2e}")

    print("=== decode 场景 ===")
    run(1,   0,    tag="decode step 0")
    run(1,   1,    tag="decode step 1")
    run(1,   63,   tag="decode at 63")
    run(1,   64,   tag="decode at 64")
    run(1,   200,  tag="decode mid-seq")
    run(1,   1023, tag="decode long-seq")

    print("=== prefill 场景 ===")
    run(8,   0,    tag="prefill small")
    run(64,  0,    tag="prefill one-block")
    run(128, 0,    tag="prefill two-blocks")
    run(200, 0,    tag="prefill odd-len")

    print("=== chunked prefill ===")
    run(64,  64,   tag="chunk after 1 blk")
    run(32,  200,  tag="chunk mid-seq")

    print("=== 非标准 head_dim (MLA-like) ===")
    run(1,   128,  D=192, Dv=128, tag="decode MLA-like")
    run(64,  0,    D=192, Dv=128, tag="prefill MLA-like")

    print("\n所有 max_err 应在 fp32 下 < 1e-5")