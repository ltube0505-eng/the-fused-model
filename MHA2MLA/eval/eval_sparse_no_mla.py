import argparse
import os, sys

from lighteval.models.utils import _get_dtype, _simplify_name, batched
from lighteval.pipeline import (
    EnvConfig,
)
import transformers
from lighteval.parsers import (
    parser_accelerate,
)
from lighteval.models.model_config import BaseModelConfig
from transformers import (
    AutoModelForCausalLM,
    AutoConfig,
)
from lighteval.models.model_loader import BaseModel

current_file_path = os.path.abspath(__file__)
target_directory = os.path.join(
    os.path.dirname(os.path.dirname(current_file_path)), "src", "mha2mla"
)
sys.path.append(str(target_directory))

# === 修改点: 导入纯稀疏 (无 MLA) 版本的 patch ===
# patch_llama_sparse_only 只替换 LlamaAttention.forward 为稀疏 kernel,
# 不做任何 MLA 结构改造, 不需要 q_idx/k_idx, 不需要权重 remap.
from patching_llama_sparse_no_mla import patch_llama_sparse_only


def create_load_func():
    """
    无 MLA 路径: ckpt 保持标准 Llama 形态 (q_proj/k_proj/v_proj/o_proj),
    可以直接 AutoModelForCausalLM.from_pretrained 加载.
    我们只在加载完后让 LlamaAttention.forward 走稀疏 lightning kernel.
    """
    def _create_auto_model(
        self, config: BaseModelConfig, env_config: EnvConfig
    ) -> transformers.PreTrainedModel:
        config.model_parallel, max_memory, device_map = self.init_model_parallel(
            config.model_parallel
        )
        torch_dtype = _get_dtype(config.dtype, self._config)
        ckpt_path = config.pretrained

        model = AutoModelForCausalLM.from_pretrained(
            ckpt_path,
            revision=config.revision
            + (f"/{config.subfolder}" if config.subfolder is not None else ""),
            max_memory=max_memory,
            device_map=device_map,
            torch_dtype=torch_dtype,
            trust_remote_code=config.trust_remote_code,
            cache_dir=env_config.cache_dir,
            offload_folder=env_config.cache_dir,
            token=env_config.token,
            quantization_config=config.quantization_config,
        )

        # tie_weights 是 from_pretrained 内部已做的, 这里只是显式确认一下
        model.tie_weights()
        return model

    return _create_auto_model


# copied from lighteval.main
def cli_evaluate():  # noqa: C901
    parser = argparse.ArgumentParser(
        description="CLI tool for lighteval (sparse-only, no MLA)"
    )

    subparsers = parser.add_subparsers(help="help for subcommand", dest="subcommand")

    parser_a = subparsers.add_parser(
        "accelerate", help="use accelerate and transformers as backend for evaluation."
    )
    parser_accelerate(parser_a)

    args = parser.parse_args()
    model_args = args.model_args
    model_args = {
        k.split("=")[0]: k.split("=")[1] if "=" in k else True
        for k in model_args.split(",")
    }
    ckpt_path = model_args["pretrained"]
    model_config = AutoConfig.from_pretrained(ckpt_path)

    # === 关键: 全局替换 LlamaAttention.forward 为稀疏版本 ===
    # 必须在 BaseModel._create_auto_model 真正构造模型之前完成 monkey-patch,
    # 这样 from_pretrained 创建出的 LlamaAttention 实例 forward 就已经是稀疏 kernel 了.
    # (Python 的方法查找是动态的, 即便对象已经实例化, 后续替换类方法也会生效;
    #  这里在更早的阶段 patch 是为了确保万无一失.)
    patch_llama_sparse_only()

    # 这条路径不需要 mha2mla 改造, 但保留了 _create_auto_model 的覆盖,
    # 方便统一管控加载流程 (例如 dtype, device_map, tie_weights).
    BaseModel._create_auto_model = create_load_func()

    if args.subcommand == "accelerate":
        from lighteval.main_accelerate import main as original_main_accelerate
        original_main_accelerate(args)
    else:
        print("You need to set the subcommand to 'accelerate'.")


if __name__ == "__main__":
    cli_evaluate()