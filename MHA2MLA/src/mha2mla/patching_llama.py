"""
patching_llama.py — MHA2MLA + Lightning Attention (推理 forward)

本文件相对原版的唯一实质性改动：
  custom_LlamaAttention_forward 内部的 attention 计算部分,
  从 eager / sdpa 稠密 softmax 替换为 lightning_attn2_infer 稀疏 softmax,
  与训练 kernel (lightning_attn2, BLOCK*WIN_BLOCKS=64) 的稀疏 mask 完全对齐。

不改动:
  - patch_model (patching_model_load.py) 的结构改造与权重加载流程
  - kv_proj 的 API: 仍然用 mha_forward(x) 一步返回 (key_c, value)
  - q_proj 的重排约定 (前 num_q_heads * rope_dim 维是 rope, 后面是 nope)
  - apply_rotary_pos_emb 的 monkey-patch
  - past_key_value (HF Cache) 的更新协议: 缓存完整 K, V

关键事实(来自训练 kernel):
  TRAIN_BLOCK = BLOCK * WIN_BLOCKS = 32 * 2 = 64
  推理 kernel 的稀疏 mask stride 必须与之相等。
"""

import inspect
from typing import Callable, Optional, Tuple

import torch
from transformers import Cache
from transformers.utils import logging
from transformers.processing_utils import Unpack
from transformers.modeling_flash_attention_utils import FlashAttentionKwargs
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.llama import modeling_llama
from transformers.models.llama.modeling_llama import (
    rotate_half,
    LlamaAttention,
    eager_attention_forward,
    repeat_kv,
)

# ── Lightning Attention 推理 kernel ─────────────────────────────────────
# 这里的导入路径要和你工程里实际放置位置一致
import sys
sys.path.insert(0, "/root/autodl-tmp/lightning-attention")
from lightning_attn.ops.triton.sparse_with_mla_inference_192 import (
    lightning_attn2_infer,
)


logger = logging.get_logger(__name__)


# =====================================================================
# RoPE patch (与原版完全一致,未改动)
# =====================================================================
def create_custom_apply_rotary_pos_emb(q_r_indices, k_r_indices):
    def custom_apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
        frame = inspect.currentframe().f_back
        attention_module = frame.f_locals["self"]
        layer_idx = attention_module.layer_idx

        q_idx = q_r_indices[layer_idx].to(q.device)
        cos_q = cos.repeat(1, 1, q.size(1)).index_select(-1, q_idx)
        sin_q = sin.repeat(1, 1, q.size(1)).index_select(-1, q_idx)
        cos_q = cos_q.reshape(cos_q.size(0), q.size(2), q.size(1), -1).transpose(1, 2)
        sin_q = sin_q.reshape(sin_q.size(0), q.size(2), q.size(1), -1).transpose(1, 2)

        k_idx = k_r_indices[layer_idx].to(k.device)
        cos_k = cos.repeat(1, 1, k.size(1)).index_select(-1, k_idx)
        sin_k = sin.repeat(1, 1, k.size(1)).index_select(-1, k_idx)
        cos_k = cos_k.reshape(cos_k.size(0), k.size(2), k.size(1), -1).transpose(1, 2)
        sin_k = sin_k.reshape(sin_k.size(0), k.size(2), k.size(1), -1).transpose(1, 2)

        q_embed = (q * cos_q) + (rotate_half(q) * sin_q)
        k_embed = (k * cos_k) + (rotate_half(k) * sin_k)
        return q_embed, k_embed

    return custom_apply_rotary_pos_emb


# =====================================================================
# 自定义 attention forward
# =====================================================================
def custom_LlamaAttention_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: Tuple[torch.Tensor, torch.Tensor],
    attention_mask: Optional[torch.Tensor],
    past_key_value: Optional[Cache] = None,
    cache_position: Optional[torch.LongTensor] = None,
    **kwargs: Unpack[FlashAttentionKwargs],
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
    """
    流程 (与原版前半段完全相同, 只在 attention_interface 那一步换实现):

      1) kv_proj.mha_forward(x) → (key_c, value)             [一步上投影]
      2) q_proj(x), k_r_proj(x)
      3) 切分 query rope/nope, reshape 到 (B, H, N, *)
      4) RoPE: query_r, key_r = apply_rotary_pos_emb(...)
      5) 拼回完整 query/key
      6) past_key_value.update(...) 更新 KV cache
      7) ★ 用 lightning_attn2_infer 替代 eager/sdpa
      8) o_proj
    """
    input_shape = hidden_states.shape[:-1]                  # (B, N)
    B, N = input_shape
    num_q_heads = self.config.num_attention_heads
    num_kv_heads = self.config.num_key_value_heads
    kv_shape = (*input_shape, num_kv_heads, -1)
    q_shape = (*input_shape, num_q_heads, -1)

    # ---------- 1) MLA 上投影 (沿用 patch_model 生成的 kv_proj.mha_forward) ----------
    key_c_states, value_states = self.kv_proj.mha_forward(hidden_states)

    # ---------- 2) Q / K_r 投影 ----------
    query_states = self.q_proj(hidden_states)
    key_r_states = self.k_r_proj(hidden_states).view(kv_shape).transpose(1, 2)
    key_c_states = key_c_states.view(kv_shape).transpose(1, 2)
    value_states = value_states.view(kv_shape).transpose(1, 2)

    # ---------- 3) 切分 q 的 rope / nope ----------
    rope_dim = key_r_states.size(-1)
    query_r_states = query_states[..., : num_q_heads * rope_dim]
    query_c_states = query_states[..., num_q_heads * rope_dim:]
    query_r_states = query_r_states.view(q_shape).transpose(1, 2)
    query_c_states = query_c_states.view(q_shape).transpose(1, 2)

    # ---------- 4) RoPE ----------
    cos, sin = position_embeddings
    query_r_states, key_r_states = modeling_llama.apply_rotary_pos_emb(
        query_r_states, key_r_states, cos, sin
    )

    # ---------- 5) 拼回完整 Q / K ----------
    query_states = torch.cat([query_r_states, query_c_states], dim=-1)   # [B, H_q, N,    head_dim]
    key_states   = torch.cat([key_r_states,   key_c_states],   dim=-1)   # [B, H_kv, N,   head_dim]

    # ---------- 6) KV cache 更新 (HF Cache 协议, 不变) ----------
    if past_key_value is not None:
        cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
        key_states, value_states = past_key_value.update(
            key_states, value_states, self.layer_idx, cache_kwargs
        )
        # 更新后 N_kv 可能 > N (decode/chunked prefill)

    # ---------- 7) ★ Lightning Attention (稀疏 softmax) 替换稠密 softmax ----------
    # GQA: lightning_attn2_infer 内部假设 q/k/v 的 head 维相同, 所以这里手动 repeat_kv
    if num_kv_heads < num_q_heads:
        repeat_n = num_q_heads // num_kv_heads
        key_states_full   = repeat_kv(key_states,   repeat_n)
        value_states_full = repeat_kv(value_states, repeat_n)
    else:
        key_states_full   = key_states
        value_states_full = value_states

    # past_len = 缓存中 query 之外的 key 数 (即历史长度)
    past_len = key_states_full.shape[2] - query_states.shape[2]
    assert past_len >= 0, f"past_len={past_len} < 0, key_len={key_states_full.shape[2]}, query_len={query_states.shape[2]}"

    # lightning_attn2_infer 在 fp32 下数值最稳, bf16 在 CUDA 上速度最佳
    # 训练 kernel 也是 fp32 内部累加, 这里保持一致
    attn_dtype = torch.bfloat16 if hidden_states.device.type == "cuda" else torch.float32
    q_la = query_states.to(attn_dtype).contiguous()
    k_la = key_states_full.to(attn_dtype).contiguous()
    v_la = value_states_full.to(attn_dtype).contiguous()

    attn_output = lightning_attn2_infer(q_la, k_la, v_la, past_len)
    # attn_output: [B, H_q, N, head_dim]

    attn_output = attn_output.to(hidden_states.dtype)
    attn_output = attn_output.transpose(1, 2).contiguous()         # [B, N, H_q, head_dim]
    attn_output = attn_output.reshape(*input_shape, -1).contiguous()  # [B, N, H_q*head_dim]

    # ---------- 8) o_proj ----------
    attn_output = self.o_proj(attn_output)

    # 第二个返回值 (attn_weights) 给 None: lightning kernel 不暴露 attention 矩阵
    return attn_output, None


def mha2mla_llama(q_idx, k_idx):
    LlamaAttention.forward = custom_LlamaAttention_forward
    modeling_llama.apply_rotary_pos_emb = create_custom_apply_rotary_pos_emb(
        q_idx, k_idx
    )