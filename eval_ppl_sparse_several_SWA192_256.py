"""
eval_ppl_sparse.py — Sparse-MLA 多 checkpoint PPL 评测
对应 bash 脚本: SmolLM-135M-base-to-mla-train_SWA128 的 checkpoint 19000/18000/16000/14000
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

MHA2MLA_SRC = "/root/autodl-tmp/MHA2MLA/src/mha2mla"
sys.path.insert(0, MHA2MLA_SRC)

from patching_model_load import patch_model           # noqa: E402
from patching_llama import mha2mla_llama              # noqa: E402


# ════════════════════════════════════════════════════════════
# 配置
# ════════════════════════════════════════════════════════════
DEVICE  = "cuda"
DTYPE   = torch.bfloat16
MAX_LEN = 2048
# ⚠️ 最严格评测:stride=1 表示每次窗口只前进 1 个 token,
# 每个被评的 token 都拥有 max_length-1 = 2047 个 token 的前文。
# 计算量 ≈ stride=1024 的 1024 倍,单个 ckpt 预计 8-15 小时(SmolLM-135M, A100, bf16)。
# 如果想省时间但保留"几乎最准",可以改成 stride=128 或 256。
STRIDE  = 1
SEED    = 42

# 要评测的多个 checkpoint:(显示名, 路径)
# 对应 bash 脚本里的 CHECKPOINTS=(19000 18000 16000 14000)
BASE_DIR = "/root/autodl-tmp/models/SmolLM-135M-base-to-mla-train_SWA192"
CHECKPOINT_STEPS = [16000, 14000]

CKPTS = [
    (f"SWA192-ckpt-{step}", f"{BASE_DIR}/checkpoint-{step}")
    for step in CHECKPOINT_STEPS
]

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

    # stride=1 时窗口数 ≈ seq_len,进度条更新太频繁会拖慢速度
    # 这里每 1000 步刷新一次 postfix
    log_interval = max(1, 1000 // max(stride, 1))

    pbar = tqdm(range(0, seq_len, stride), desc="  windows", leave=False)
    for step_i, begin in enumerate(pbar):
        end     = min(begin + max_length, seq_len)
        trg_len = end - prev_end

        ids        = input_ids[:, begin:end]
        target_ids = ids.clone()
        target_ids[:, :-trg_len] = -100

        out = model(ids, labels=target_ids)
        nll_sum  += out.loss.float().item() * trg_len
        n_tokens += trg_len

        prev_end = end
        if step_i % log_interval == 0:
            pbar.set_postfix(ppl=f"{math.exp(nll_sum / n_tokens):.3f}",
                             tok=f"{n_tokens}")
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
def write_latex_table(results, corpora, path, caption_suffix=""):
    cols = "l " + "c " * len(corpora)
    head = "\\textbf{配置} & " + " & ".join(rf"\textbf{{{c}}}" for c in corpora) + r" \\"
    body = []
    for m, rs in results.items():
        row_vals = " & ".join(f"{rs[c]['ppl']:.3f}" for c in corpora)
        body.append(f"{m} & {row_vals} \\\\")

    caption = (r"WikiText-2 raw test 上的语言建模困惑度"
               r"(序列长度 2048,滑动窗口 stride=1 最严格评测,bf16 推理)" + caption_suffix + "。")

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
        rf"\caption{{{caption}}}",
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
    print(f"待评测 checkpoint 列表 (共 {len(CKPTS)} 个):")
    for name, path in CKPTS:
        print(f"  - {name:<28s} {path}")
    print("=" * 64)

    # 汇总所有 ckpt 的结果(用于最后写一张总表)
    all_results = {}

    for model_name, ckpt_path in CKPTS:
        print()
        print("=" * 64)
        print(f">>> {model_name}")
        print(f">>> {ckpt_path}")
        print("=" * 64)

        # 用 ckpt 目录名作为输出文件名后缀,避免覆盖
        # e.g. SmolLM-135M-base-to-mla-train_SWA128_checkpoint-19000
        ckpt_tag = f"{Path(ckpt_path).parent.name}_{Path(ckpt_path).name}"

        model = None
        tok = None
        try:
            model, tok = load_sparse_mla_model(ckpt_path)
            sanity_check(model, tok)

            results = {model_name: {}}
            for corpus_name, text in corpora.items():
                print(f"\n  [{corpus_name}]")
                r = compute_ppl(model, tok, text)
                results[model_name][corpus_name] = r
                print(f"    PPL      = {r['ppl']:.3f}")
                print(f"    avg NLL  = {r['nll']:.4f}")
                print(f"    tokens   = {r['n_tokens']:,}")

            # ─── 单 ckpt 持久化 ──────────────────────────────
            json_path = OUT_DIR / f"ppl_results_strict_{ckpt_tag}.json"
            tex_path  = OUT_DIR / f"ppl_table_strict_{ckpt_tag}.tex"
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            write_latex_table(results, corpora, tex_path,
                              caption_suffix=f",ckpt={ckpt_tag}")
            print(f"\n  ✓ 已写入 {json_path}")
            print(f"  ✓ 已写入 {tex_path}")

            all_results.update(results)

        except Exception as e:
            print(f"\n  ✗ {model_name} 评测失败: {e}")
            import traceback
            traceback.print_exc()

        finally:
            # 无论成功失败都释放显存,避免影响下一个 ckpt
            if model is not None:
                del model
            if tok is not None:
                del tok
            torch.cuda.empty_cache()

    # ─── 汇总输出 ───────────────────────────────────────────
    print()
    print("=" * 64)
    print("全部 checkpoint 汇总")
    print("=" * 64)
    header = f"{'Model':<28s}" + "".join(f"  {c:>14s}" for c in corpora)
    print(header)
    print("-" * len(header))
    for m, rs in all_results.items():
        row = f"{m:<28s}"
        for c in corpora:
            row += f"  {rs[c]['ppl']:>14.3f}"
        print(row)

    summary_json = OUT_DIR / "ppl_results_strict_SWA192_all.json"
    summary_tex  = OUT_DIR / "ppl_table_strict_SWA192_all.tex"
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    write_latex_table(all_results, corpora, summary_tex,
                      caption_suffix=",SWA192 多 checkpoint 对比")
    print(f"\n汇总 JSON: {summary_json}")
    print(f"汇总 LaTeX: {summary_tex}")


if __name__ == "__main__":
    main()