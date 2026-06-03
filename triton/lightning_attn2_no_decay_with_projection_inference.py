# lightning_attn2_no_decay_with_projection_inference.py
#
# 相对上一版本的核心变化（低秩 Cache 重构）：
#
#   上一版本 Cache 存储：
#     key_cache:   [B, H, T, 192]  ← 展开后的完整K，随T线性增长，显存大
#     value_cache: [B, H, T, 128]  ← 展开后的完整V，随T线性增长，显存大
#
#   本版本 Cache 存储：
#     c_kv_norm_cache: [B, T, 512]  ← kv_a_norm(c_kv) 压缩态，所有head共用
#     k_pe_cache:      [B, T, 64]   ← 已施加RoPE的k_pe，MQA单头，所有head共用
#     kv_state:        [B, H, 192, 128]  ← 线性递推状态，固定大小（不变）
#     block_delta_cache:[B, H, 192, 128] ← 当前块累积delta，固定大小（不变）
#
#   显存节省：
#     原版：T × 32 × (192+128) × 2bytes = T × 20480 bytes
#     新版：T × (512+64) × 2bytes       = T × 1152 bytes
#     节省比例约 18x
#
#   代价：
#     intra top-k 路径每步需要对被选中块的 token 执行 kv_b_proj 展开，
#     但只展开 topk×BLOCK = 2×64 = 128 个 token，不随 T 增长。
#
#   关键细节（RoPE 正确性）：
#     k_pe_cache 存储的是各 token 被生成时已用其自身绝对位置旋转过的 k_pe。
#     RoPE 的性质：q(t)·k(s) = q0 · R_{t-s} · k0，
#     因此直接存旋转后的 k_pe 参与后续 attention 计算是正确的，
#     不需要在每次 attention 时重新施加 RoPE。

import math
import torch
import torch.nn as nn
from typing import Optional, Tuple, List


# ═══════════════════════════════════════════════════════════════════════════════
# Part 1: 推理专用 KV Cache 容器（低秩压缩版）
# ═══════════════════════════════════════════════════════════════════════════════

class LightningAttnMLACache:
    """
    推理阶段专用 Cache 容器（低秩压缩版）。

    存储内容（每层独立）：
      c_kv_norm_cache[layer_idx]: [B, T, kv_lora_rank=512]
            kv_a_norm(c_kv) 的压缩态，所有 head 共用，用于按需展开 K_nope 和 V。
      k_pe_cache[layer_idx]:      [B, T, qk_rope_head_dim=64]
            已施加 RoPE 的 k_pe（MQA 单头），各 token 存储各自位置的旋转结果。
      kv_state[layer_idx]:        [B, H, d_k, d_v]
            线性递推状态 ∑ k^T v，只含已完成整块的贡献，固定大小（float32）。
      block_delta_cache[layer_idx]:[B, H, d_k, d_v]
            当前块内未刷入 kv_state 的累积 delta，块满时通过 flush_block_delta() 合并。

    注意：不再存储 key_full 和 value_full。
          需要 K/V 时，从 c_kv_norm_cache 通过 kv_b_proj 按需展开。
    """

    BLOCK = 64

    def __init__(self, num_layers: int):
        self.num_layers = num_layers
        # ── 低秩压缩态 cache（替代原 key_cache / value_cache）──────────────
        self.c_kv_norm_cache: List[Optional[torch.Tensor]] = [None] * num_layers
        # k_pe_cache 存储已施加 RoPE 的 k_pe，MQA 单头，维度 64
        self.k_pe_cache:      List[Optional[torch.Tensor]] = [None] * num_layers
        # ── 线性递推相关（与上一版本相同）────────────────────────────────────
        self.kv_state:         List[Optional[torch.Tensor]] = [None] * num_layers
        self.block_delta_cache:List[Optional[torch.Tensor]] = [None] * num_layers

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if self.c_kv_norm_cache[layer_idx] is None:
            return 0
        return self.c_kv_norm_cache[layer_idx].shape[1]

    def update(
        self,
        layer_idx: int,
        c_kv_norm_new: torch.Tensor,  # [B, N_new, 512]  kv_a_norm(c_kv)
        k_pe_new: torch.Tensor,       # [B, N_new, 64]   已施加RoPE的k_pe（单头）
        key_new: torch.Tensor,        # [B, H, N_new, 192] 展开后的完整K，用于更新 kv_state
        value_new: torch.Tensor,      # [B, H, N_new, 128] 展开后的完整V，用于更新 kv_state
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        """
        追加新 token 的压缩态到 cache，并更新线性递推 delta。

        与上一版本的接口差异：
          上一版本：update(layer_idx, key_new, value_new) → (key_full, value_full, kv_state, block_delta)
          本版本：  update(layer_idx, c_kv_norm_new, k_pe_new, key_new, value_new)
                            → (c_kv_norm_full, k_pe_full, kv_state, block_delta_cache)

        其中 key_new / value_new 仍需传入，用于 kv_state 的线性递推更新（inter 路径），
        但不存入 cache（只用于当步计算）。

        Returns:
            c_kv_norm_full:  [B, T, 512]   完整历史压缩态（含本步）
            k_pe_full:       [B, T, 64]    完整历史 k_pe（含本步，已RoPE）
            kv_state:        [B, H, 192, 128] 或 None（第一个block未完成时）
            block_delta_cache:[B, H, 192, 128] 当前块已累积的 delta（含本步）
        """
        B, N_new, _ = c_kv_norm_new.shape
        H = key_new.shape[1]
        d_k = key_new.shape[-1]   # 192
        d_v = value_new.shape[-1] # 128

        # ── 拼接压缩态 cache ──────────────────────────────────────────────────
        if self.c_kv_norm_cache[layer_idx] is None:
            self.c_kv_norm_cache[layer_idx] = c_kv_norm_new
            self.k_pe_cache[layer_idx]      = k_pe_new
        else:
            self.c_kv_norm_cache[layer_idx] = torch.cat(
                [self.c_kv_norm_cache[layer_idx], c_kv_norm_new], dim=1
            )
            self.k_pe_cache[layer_idx] = torch.cat(
                [self.k_pe_cache[layer_idx], k_pe_new], dim=1
            )

        c_kv_norm_full = self.c_kv_norm_cache[layer_idx]  # [B, T, 512]
        k_pe_full      = self.k_pe_cache[layer_idx]        # [B, T, 64]

        # ── 更新 block_delta_cache（与上一版本逻辑相同）──────────────────────
        # delta = k_new^T @ v_new，累积到 block_delta_cache，不直接写 kv_state
        key_flat   = key_new.reshape(B * H, N_new, d_k).float()
        value_flat = value_new.reshape(B * H, N_new, d_v).float()
        delta = torch.bmm(key_flat.transpose(1, 2), value_flat)  # [B*H, d_k, d_v]
        delta = delta.reshape(B, H, d_k, d_v)

        if self.block_delta_cache[layer_idx] is None:
            self.block_delta_cache[layer_idx] = delta
        else:
            self.block_delta_cache[layer_idx] = self.block_delta_cache[layer_idx] + delta

        return c_kv_norm_full, k_pe_full, self.kv_state[layer_idx], self.block_delta_cache[layer_idx]

    def flush_block_delta(self, layer_idx: int) -> None:
        """
        将当前块累积的 block_delta_cache 合并到 kv_state，清空 block_delta_cache。
        （与上一版本完全相同）
        """
        if self.block_delta_cache[layer_idx] is None:
            return
        if self.kv_state[layer_idx] is None:
            self.kv_state[layer_idx] = self.block_delta_cache[layer_idx]
        else:
            self.kv_state[layer_idx] = self.kv_state[layer_idx] + self.block_delta_cache[layer_idx]
        self.block_delta_cache[layer_idx] = None

    def expand_block_kv_single_bh(self, layer_idx, block_idx, b_idx, h_idx,
                                  kv_b_proj, num_heads, qk_nope_head_dim, v_head_dim):
        """只展开单个 (b, h) 的指定 block"""
        BLOCK = self.BLOCK
        blk_start = block_idx * BLOCK

        # [blk_len, 512]
        c_kv_norm_blk = self.c_kv_norm_cache[layer_idx][b_idx, blk_start:blk_start + BLOCK, :]
        blk_len = c_kv_norm_blk.shape[0]

        # 取 kv_b_proj 权重中第 h_idx 个 head 对应的切片
        head_dim = qk_nope_head_dim + v_head_dim
        w_start = h_idx * head_dim
        w_end = w_start + head_dim
        # kv_b_proj.weight: [H*head_dim, 512]，取第 h_idx 个 head 的行
        W_h = kv_b_proj.weight[w_start:w_end, :]  # [head_dim, 512]
        # bias（如果有的话）
        bias_h = kv_b_proj.bias[w_start:w_end] if kv_b_proj.bias is not None else None

        # 手动矩阵乘：[blk_len, 512] @ [512, head_dim] → [blk_len, head_dim]
        kv_h = torch.nn.functional.linear(c_kv_norm_blk, W_h, bias_h)

        k_nope = kv_h[:, :qk_nope_head_dim]  # [blk_len, 128]
        v = kv_h[:, qk_nope_head_dim:]  # [blk_len, 128]

        # k_pe
        k_pe_blk = self.k_pe_cache[layer_idx][b_idx, blk_start:blk_start + BLOCK, :]  # [blk_len, 64]
        k = torch.cat([k_nope, k_pe_blk], dim=-1)  # [blk_len, 192]

        return k, v  # [blk_len, 192], [blk_len, 128]

    def to_legacy_cache(self):
        return self


# ═══════════════════════════════════════════════════════════════════════════════
# Part 2: 推理专用 top-k 块 softmax（低秩版）
# ═══════════════════════════════════════════════════════════════════════════════

def _compute_topk_block_scores_single(
    q: torch.Tensor,               # [B, H, 1, 192]
    cache: LightningAttnMLACache,
    layer_idx: int,
    kv_b_proj: nn.Linear,
    num_heads: int,
    qk_nope_head_dim: int,
    v_head_dim: int,
    BLOCK: int,
    topk: int,
) -> torch.Tensor:
    """
    对单个 query token，对所有历史块（不含当前块）打分，返回 top-k 块索引。

    与上一版本的接口差异：
      上一版本：接收 key_full [B,H,T,d_k]，直接从中切片取代表 token
      本版本：  接收 cache 对象，对每个历史块调用 expand_block_kv() 获取代表 token 的 K

    代表 token 位置：每块中间位置 BLOCK//2（与训练版 _compute_topk_scores_kernel 一致）。

    Returns:
        topk_block_indices: [B, H, topk]，值为块编号（0-indexed），-1 表示无效
    """
    T = cache.get_seq_length(layer_idx)
    T_blocks = (T + BLOCK - 1) // BLOCK
    num_history_blocks = T_blocks - 1  # 不含当前块

    B, H = q.shape[0], q.shape[1]
    d_k = q.shape[-1]  # 192

    if num_history_blocks == 0:
        return torch.full((B, H, topk), -1, dtype=torch.long, device=q.device)

    rep_offset = BLOCK // 2

    # ── 逐历史块取代表 token 的 K，打分 ─────────────────────────────────────
    # 与上一版本不同：上一版本直接 key_full[:, :, rep_indices_t, :]
    # 本版本：对每个历史块调用 expand_block_kv 展开，只取代表 token 那一行
    #
    # 优化：先批量展开所有历史块的代表 token，而不是逐块展开整块
    # 代表 token 的全局位置：[b * BLOCK + rep_offset for b in range(num_history_blocks)]
    rep_global_positions = [b * BLOCK + rep_offset for b in range(num_history_blocks)]
    rep_pos_t = torch.tensor(rep_global_positions, device=q.device, dtype=torch.long)

    # 从 c_kv_norm_cache 取代表 token 的压缩态：[B, num_history_blocks, 512]
    c_kv_norm_reps = cache.c_kv_norm_cache[layer_idx][:, rep_pos_t, :]

    # 展开代表 token 的 K_nope + V（V此处不用，但接口一起返回）
    # [B, num_history_blocks, H*(nope+v_dim)]
    kv_expanded_reps = kv_b_proj(c_kv_norm_reps)
    kv_expanded_reps = kv_expanded_reps.view(
        B, num_history_blocks, num_heads, qk_nope_head_dim + v_head_dim
    ).transpose(1, 2)
    # [B, H, num_history_blocks, nope+v_dim]

    k_nope_reps, _ = torch.split(kv_expanded_reps, [qk_nope_head_dim, v_head_dim], dim=-1)
    # k_nope_reps: [B, H, num_history_blocks, 128]

    # 取代表 token 的 k_pe（已RoPE，MQA单头）
    k_pe_reps = cache.k_pe_cache[layer_idx][:, rep_pos_t, :]  # [B, num_history_blocks, 64]
    k_pe_reps = k_pe_reps.unsqueeze(1).expand(B, num_heads, num_history_blocks, -1)
    # [B, H, num_history_blocks, 64]

    # 拼接完整代表 K：[B, H, num_history_blocks, 192]
    k_reps = torch.cat([k_nope_reps, k_pe_reps], dim=-1)

    # 打分：[B, H, num_history_blocks]
    scores = torch.matmul(q, k_reps.transpose(-1, -2)).squeeze(-2)
    scores = scores / math.sqrt(d_k)

    actual_topk = min(topk, num_history_blocks)
    _, topk_indices = torch.topk(scores, k=actual_topk, dim=-1)  # [B, H, actual_topk]

    if actual_topk < topk:
        pad = torch.full(
            (B, H, topk - actual_topk), -1, dtype=torch.long, device=q.device
        )
        topk_indices = torch.cat([topk_indices, pad], dim=-1)

    return topk_indices  # [B, H, topk]


def _topk_softmax_attention_single(
    q: torch.Tensor,                        # [B, H, 1, 192]
    cache: LightningAttnMLACache,
    layer_idx: int,
    topk_block_indices: torch.Tensor,       # [B, H, topk]，块编号，-1 无效
    kv_b_proj: nn.Linear,
    num_heads: int,
    qk_nope_head_dim: int,
    v_head_dim: int,
    BLOCK: int,
    current_token_pos: int,
) -> torch.Tensor:
    """
    对单个 query token，在当前块（因果）+ top-k 历史块上做 softmax attention。

    与上一版本的接口差异：
      上一版本：接收 key_full [B,H,T,d_k] 和 value_full [B,H,T,d_v]，直接切片
      本版本：  接收 cache 对象，通过 expand_block_kv() 按需展开被选中的块
               当前块从 c_kv_norm_cache 展开 + k_pe_cache 拼接
               top-k 历史块同理，但调用 cache.expand_block_kv()

    Returns:
        o_intra: [B, H, 1, d_v]
    """
    B, H, _, d_k = q.shape
    topk = topk_block_indices.shape[-1]

    # ── Step 1: 当前块内因果 softmax ──────────────────────────────────────────
    # 与上一版本的逻辑相同，但 K/V 来自按需展开而非直接切片
    blk_start = (current_token_pos // BLOCK) * BLOCK
    blk_len = current_token_pos - blk_start + 1  # 当前块内已有 token 数

    # 展开当前块的 K_nope 和 V
    # c_kv_norm_cur: [B, blk_len, 512]
    c_kv_norm_cur = cache.c_kv_norm_cache[layer_idx][:, blk_start:current_token_pos + 1, :]
    kv_expanded_cur = kv_b_proj(c_kv_norm_cur)
    kv_expanded_cur = kv_expanded_cur.view(
        B, blk_len, num_heads, qk_nope_head_dim + v_head_dim
    ).transpose(1, 2)
    # [B, H, blk_len, nope+v_dim]

    k_nope_cur, v_cur = torch.split(kv_expanded_cur, [qk_nope_head_dim, v_head_dim], dim=-1)
    # k_nope_cur: [B, H, blk_len, 128]
    # v_cur:      [B, H, blk_len, 128]

    # 取当前块的 k_pe（已RoPE）
    k_pe_cur = cache.k_pe_cache[layer_idx][:, blk_start:current_token_pos + 1, :]
    # [B, blk_len, 64]
    k_pe_cur = k_pe_cur.unsqueeze(1).expand(B, H, blk_len, -1)
    # [B, H, blk_len, 64]

    # 拼接完整 K_cur：[B, H, blk_len, 192]
    K_cur = torch.cat([k_nope_cur, k_pe_cur], dim=-1)

    # 块内因果 softmax（与上一版本逻辑完全相同）
    qk_cur = torch.matmul(q, K_cur.transpose(-1, -2)).squeeze(-2)  # [B, H, blk_len]
    qk_cur = qk_cur / math.sqrt(d_k)

    cur_max    = qk_cur.max(dim=-1).values                         # [B, H]
    cur_exp    = torch.exp(qk_cur - cur_max.unsqueeze(-1))         # [B, H, blk_len]
    cur_expsum = cur_exp.sum(dim=-1)                               # [B, H]

    o_accum = torch.matmul(cur_exp.unsqueeze(-2), v_cur).squeeze(-2)  # [B, H, d_v]

    running_max    = cur_max
    running_expsum = cur_expsum

    # ── Step 2: top-k 历史块，逐块展开 + online softmax ──────────────────────
    # 与上一版本的在线 softmax 逻辑相同，但 K/V 来自按需展开
    for ki in range(topk):
        blk_idx = topk_block_indices[:, :, ki]
        for b in range(B):
            for h in range(H):
                bi = int(blk_idx[b, h].item())
                if bi < 0:
                    continue
                K_blk, V_blk = cache.expand_block_kv_single_bh(
                    layer_idx, bi, b, h, kv_b_proj, num_heads, qk_nope_head_dim, v_head_dim
                )

                q_bh = q[b, h, 0, :]  # [192]

                qk_blk = (q_bh.unsqueeze(0) * K_blk).sum(-1) / math.sqrt(d_k)  # [blk_len]

                blk_max    = qk_blk.max()
                blk_expsum = torch.exp(qk_blk - blk_max).sum()

                old_max    = running_max[b, h]
                old_expsum = running_expsum[b, h]

                new_max    = torch.maximum(old_max, blk_max)
                new_expsum = (old_expsum * torch.exp(old_max - new_max)
                              + blk_expsum * torch.exp(blk_max - new_max))

                rescale = torch.exp(old_max - new_max)
                o_accum[b, h] = o_accum[b, h] * rescale

                exp_blk = torch.exp(qk_blk - new_max)
                o_accum[b, h] = o_accum[b, h] + (exp_blk.unsqueeze(-1) * V_blk).sum(0)

                running_max[b, h]    = new_max
                running_expsum[b, h] = new_expsum

    # ── Step 3: 归一化（与上一版本相同）──────────────────────────────────────
    o_intra = o_accum / running_expsum.unsqueeze(-1)  # [B, H, d_v]
    return o_intra.unsqueeze(2)                        # [B, H, 1, d_v]