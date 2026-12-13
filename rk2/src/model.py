from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from common import MODEL, REVISION


def load_base(adapter, backend, local_base=None, *, training=False):
    tokenizer = AutoTokenizer.from_pretrained(adapter)
    model_source = local_base or MODEL
    options = dict(revision=REVISION, dtype=torch.float16, attn_implementation="sdpa")
    if local_base:
        from safetensors import safe_open

        # Support the unmodified two-shard Hugging Face snapshot for offline execution.
        paths = sorted(Path(local_base).glob("model-*-of-*.safetensors"))
        if len(paths) != 2:
            raise ValueError(f"Incomplete Qwen snapshot at {local_base}")
        for path in paths:
            with safe_open(path, framework="pt") as weights:
                if not weights.keys():
                    raise ValueError(f"Empty shard: {path}")
    if backend == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable in this session")
        options.update(
            device_map={"": 0},
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
            ),
        )
    elif backend == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("Metal is unavailable in this session")
        options.update(device_map={"": "mps"})
    else:
        raise ValueError(f"Unsupported backend: {backend}")
    model = AutoModelForCausalLM.from_pretrained(model_source, **options)
    if training and backend == "cuda":
        from peft import prepare_model_for_kbit_training

        model = prepare_model_for_kbit_training(
            model, gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    return model, tokenizer
