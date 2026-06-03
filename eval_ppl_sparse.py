"""
eval_ppl.py — Sparse-MLA 的 PPL 评测
"""
import json
import math
import os
import sys
import types
from pathlib import Path

import torch
from datasets import load_dataset
from safetensors.torch import load_file
from tqdm import tqdm
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers.models.llama import LlamaForCausalLM


# ════════════════════════════════════════════════════════════
# 把 MHA2MLA/src/mha2mla 加到 import 路径
# ════════════════════════════════════════════════════════════
MHA2MLA_SRC = "/root/autodl-tmp/MHA2MLA/src/mha2mla"
sys.path.insert(0, MHA2MLA_SRC)

from patching_model_load import patch_model           # noqa: E402
from patching_llama import mha2mla_llama              # noqa: E402


# ════════════════════════════════════════════════════════════
# 配置
# ════════════════════════════════════════════════════════════
DEVICE     = "cuda"
DTYPE      = torch.bfloat16
MAX_LEN    = 2048
STRIDE     = 1024
SEED       = 42

MODEL_NAME = "comparison2"
CKPT_PATH  = "/root/autodl-tmp/models/SmolLM-135M-base-to-mla_1"

OUT_DIR = Path("/root/autodl-tmp/results")
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ════════════════════════════════════════════════════════════
# 加载并 patch Sparse-MLA checkpoint
# ════════════════════════════════════════════════════════════
def load_sparse_mla_model(ckpt_path: str):
    print(f"  [load] {ckpt_path}")

    model_config = AutoConfig.from_pretrained(ckpt_path)
    assert hasattr(model_config, "mha2mla"), \
        f"config.json 缺少 mha2mla 字段: {ckpt_path}"
    assert not model_config.mha2mla.get("is_baseline", False), \
        "is_baseline=True 的 ckpt 不需要走 MLA patch 流程"
    mha2mla_args = types.SimpleNamespace(**model_config.mha2mla)

    mha_model = AutoModelForCausalLM.from_config(model_config, trust_remote_code=False)
    assert isinstance(mha_model, LlamaForCausalLM), \
        f"目前只支持 LlamaForCausalLM, got {type(mha_model)}"

    mla_model, q_idx, k_idx = patch_model(mha_model, model_config, mha2mla_args)
    mha2mla_llama(q_idx, k_idx)

    safetensor_path = os.path.join(ckpt_path, "model.safetensors")
    assert os.path.exists(safetensor_path), \
        f"未找到 model.safetensors: {safetensor_path}"
    state_dict = load_file(safetensor_path)
    rename_map = {
        "W_k_r":     "k_r_proj",
        "W_down_k":  "kv_proj.down_kv",
        "W_up_k":    "kv_proj.up_k",
        "W_up_v":    "kv_proj.up_v",
    }
    new_sd = {}
    for k, v in state_dict.items():
        new_k = k
        for old, new in rename_map.items():
            if f".self_attn.{old}." in k:
                new_k = k.replace(f".self_attn.{old}.", f".self_attn.{new}.")
                break
        new_sd[new_k] = v

    missing, unexpected = mla_model.load_state_dict(new_sd, strict=False)
    print(f"  [load_state_dict] missing={len(missing)}, unexpected={len(unexpected)}")
    if missing:
        print(f"    first 5 missing: {missing[:5]}")
    if unexpected:
        print(f"    first 5 unexpected: {unexpected[:5]}")

    mla_model.tie_weights()
    mla_model = mla_model.to(dtype=DTYPE).to(DEVICE).eval()

    tokenizer = AutoTokenizer.from_pretrained(ckpt_path)
    return mla_model, tokenizer


# ════════════════════════════════════════════════════════════
# 滑动窗口 PPL
# ════════════════════════════════════════════════════════════
@torch.no_grad()
def compute_ppl(model, tokenizer, text, max_length=MAX_LEN, stride=STRIDE):
    enc       = tokenizer(text, return_tensors="pt")
    input_ids = enc.input_ids.to(DEVICE)
    seq_len   = input_ids.size(1)

    nll_sum  = 0.0
    n_tokens = 0
    prev_end = 0

    pbar = tqdm(range(0, seq_len, stride), desc="  windows", leave=False)
    for begin in pbar:
        end     = min(begin + max_length, seq_len)
        trg_len = end - prev_end

        ids        = input_ids[:, begin:end]
        target_ids = ids.clone()
        target_ids[:, :-trg_len] = -100

        out = model(ids, labels=target_ids)
        nll_sum  += out.loss.float().item() * trg_len
        n_tokens += trg_len

        prev_end = end
        pbar.set_postfix(ppl=f"{math.exp(nll_sum / n_tokens):.3f}")
        if end == seq_len:
            break

    return {
        "ppl":      math.exp(nll_sum / n_tokens),
        "nll":      nll_sum / n_tokens,
        "n_tokens": n_tokens,
    }


# ════════════════════════════════════════════════════════════
# 数据
# ════════════════════════════════════════════════════════════
def load_wikitext2():
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(line for line in ds["text"] if line.strip())
    return text


# ════════════════════════════════════════════════════════════
# Sanity check
# ════════════════════════════════════════════════════════════
def sanity_check(model, tokenizer):
    text = "The quick brown fox jumps over the lazy dog. " * 16
    ids = tokenizer(text, return_tensors="pt").input_ids.to(DEVICE)
    with torch.no_grad():
        out = model(ids, labels=ids)
    loss = out.loss.float().item()
    assert math.isfinite(loss), f"Non-finite loss: {loss}"
    print(f"  [sanity] forward OK,loss={loss:.4f}")


# ════════════════════════════════════════════════════════════
# LaTeX 表
# ════════════════════════════════════════════════════════════
def write_latex_table(results, corpora, path):
    cols = "l " + "c " * len(corpora)
    head = "\\textbf{配置} & " + " & ".join(rf"\textbf{{{c}}}" for c in corpora) + r" \\"
    body = []
    for m, rs in results.items():
        row_vals = " & ".join(f"{rs[c]['ppl']:.3f}" for c in corpora)
        body.append(f"{m} & {row_vals} \\\\")

    tex = "\n".join([
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{6pt}",
        r"\renewcommand{\arraystretch}{1.15}",
        rf"\begin{{tabular}}{{@{{}}{cols}@{{}}}}",
        r"\toprule",
        head,
        r"\midrule",
        *body,
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{WikiText-2 raw test 上的语言建模困惑度"
        r"(序列长度 2048,滑动窗口 stride=1024,bf16 推理)。}",
        r"\label{tab:ppl}",
        r"\end{table}",
    ])
    path.write_text(tex, encoding="utf-8")


# ════════════════════════════════════════════════════════════
# 主流程
# ════════════════════════════════════════════════════════════
def main():
    torch.manual_seed(SEED)

    print("=" * 64)
    print("加载评测语料")
    print("=" * 64)
    corpora = {
        "WikiText-2": load_wikitext2(),
    }
    for name, text in corpora.items():
        print(f"  {name:<28s} {len(text):>14,d} chars")

    print()
    print("=" * 64)
    print(f">>> {MODEL_NAME}")
    print("=" * 64)
    model, tok = load_sparse_mla_model(CKPT_PATH)
    sanity_check(model, tok)

    results = {MODEL_NAME: {}}
    for corpus_name, text in corpora.items():
        print(f"\n  [{corpus_name}]")
        r = compute_ppl(model, tok, text)
        results[MODEL_NAME][corpus_name] = r
        print(f"    PPL      = {r['ppl']:.3f}")
        print(f"    avg NLL  = {r['nll']:.4f}")
        print(f"    tokens   = {r['n_tokens']:,}")

    del model
    torch.cuda.empty_cache()

    # 用 ckpt 目录名作为输出文件名后缀,避免覆盖之前的结果
    ckpt_tag = Path(CKPT_PATH).name
    json_path = OUT_DIR / f"ppl_results_{ckpt_tag}.json"
    tex_path  = OUT_DIR / f"ppl_table_{ckpt_tag}.tex"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print()
    print("=" * 64)
    print("汇总")
    print("=" * 64)
    header = f"{'Model':<28s}" + "".join(f"  {c:>14s}" for c in corpora)
    print(header)
    print("-" * len(header))
    for m, rs in results.items():
        row = f"{m:<28s}"
        for c in corpora:
            row += f"  {rs[c]['ppl']:>14.3f}"
        print(row)

    write_latex_table(results, corpora, tex_path)
    print(f"\nLaTeX 表已写入 {tex_path}")
    print(f"原始结果已写入 {json_path}")


if __name__ == "__main__":
    main()