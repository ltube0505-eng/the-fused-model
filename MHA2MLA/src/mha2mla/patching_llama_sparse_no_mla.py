"""
patching_llama_sparse_only.py — 仅稀疏化(无 MLA 改造)的 Lightning Attention patch

适用对象:
  从 SmolLM-135M-base 直接持续预训练得到的 ckpt, 没有做 MLA 低秩压缩,
  权重张量保持标准 Llama 形态 (q_proj / k_proj / v_proj / o_proj),
  但训练时 attention 走稀疏 sliding-window + stride-block 路径。

本文件相对 patching_llama.py 的差别:
  * 不需要 kv_proj.mha_forward, 不需要 k_r_proj
  * 不需要 partial RoPE 重排, 用标准 RoPE
  * forward 流程退化为标准 Q/K/V 投影 + RoPE + KV cache + 稀疏 attention
  * 所以也不需要 patch_model 做结构改造, AutoModelForCausalLM.from_pretrained
    直接加载即可

attention 内核:
  使用 sparse_with_mla_inference_2.lightning_attn2_infer
  (稀疏: intra-block sliding-window + inter-block stride, TRAIN_BLOCK=64)
  与训练 kernel 的稀疏 mask 完全对齐。
"""

import sys
from typing import Optional, Tuple

import torch
from transformers import Cache
from transformers.utils import logging
from transformers.processing_utils import Unpack
from transformers.modeling_flash_attention_utils import FlashAttentionKwargs
from transformers.models.llama import modeling_llama
from transformers.models.llama.modeling_llama import (
    LlamaAttention,
    apply_rotary_pos_emb,
    repeat_kv,
)

# ── 稀疏版 Lightning Attention 推理 kernel ──────────────────────────────
sys.path.insert(0, "/root/autodl-tmp/lightning-attention")
from lightning_attn.ops.triton.sparse_with_mla_inference import (
    lightning_attn2_infer,
)


logger = logging.get_logger(__name__)


# =====================================================================
# 自定义 attention forward (稀疏 attention, 无 MLA)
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
    标准 Llama attention 流程 + 稀疏 Lightning kernel:
      1) Q / K / V 投影
      2) reshape 到 (B, H, N, head_dim)
      3) RoPE (标准全维度)
      4) KV cache 更新
      5) GQA repeat_kv → 稀疏 lightning_attn2_infer
      6) o_proj
    """
    input_shape = hidden_states.shape[:-1]                          # (B, N)
    num_q_heads  = self.config.num_attention_heads
    num_kv_heads = self.config.num_key_value_heads
    head_dim     = getattr(self.config, "head_dim", None) or \
                   (self.config.hidden_size // num_q_heads)
    q_shape  = (*input_shape, num_q_heads,  head_dim)
    kv_shape = (*input_shape, num_kv_heads, head_dim)

    # ---------- 1) Q / K / V 投影 ----------
    query_states = self.q_proj(hidden_states).view(q_shape).transpose(1, 2)
    key_states   = self.k_proj(hidden_states).view(kv_shape).transpose(1, 2)
    value_states = self.v_proj(hidden_states).view(kv_shape).transpose(1, 2)

    # ---------- 2) RoPE ----------
    cos, sin = position_embeddings
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

    # ---------- 3) KV cache 更新 ----------
    if past_key_value is not None:
        cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
        key_states, value_states = past_key_value.update(
            key_states, value_states, self.layer_idx, cache_kwargs
        )

    # ---------- 4) GQA repeat ----------
    if num_kv_heads < num_q_heads:
        repeat_n = num_q_heads // num_kv_heads
        key_states_full   = repeat_kv(key_states,   repeat_n)
        value_states_full = repeat_kv(value_states, repeat_n)
    else:
        key_states_full   = key_states
        value_states_full = value_states

    past_len = key_states_full.shape[2] - query_states.shape[2]
    assert past_len >= 0, (
        f"past_len={past_len} < 0, "
        f"key_len={key_states_full.shape[2]}, query_len={query_states.shape[2]}"
    )

    # ---------- 5) 稀疏 attention ----------
    attn_dtype = torch.bfloat16 if hidden_states.device.type == "cuda" else torch.float32
    q_la = query_states.to(attn_dtype).contiguous()
    k_la = key_states_full.to(attn_dtype).contiguous()
    v_la = value_states_full.to(attn_dtype).contiguous()

    attn_output = lightning_attn2_infer(q_la, k_la, v_la, past_len)
    # [B, H_q, N, head_dim]

    attn_output = attn_output.to(hidden_states.dtype)
    attn_output = attn_output.transpose(1, 2).contiguous()              # [B, N, H_q, head_dim]
    attn_output = attn_output.reshape(*input_shape, -1).contiguous()    # [B, N, H_q*head_dim]

    # ---------- 6) o_proj ----------
    attn_output = self.o_proj(attn_output)

    return attn_output, None


def patch_llama_sparse_only():
    """全局替换 LlamaAttention.forward 为稀疏 attention 版本。"""
    LlamaAttention.forward = custom_LlamaAttention_forward