"""Generate batched responses on Apple Silicon with the same PEFT safetensors used in Colab."""

import argparse
import json
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten
from mlx_lm.generate import BatchGenerator
from mlx_lm.sample_utils import make_sampler
from mlx_lm.utils import load_model
from transformers import AutoTokenizer

from common import (
    DATA,
    MODEL,
    REVISION,
    generation_messages,
    rows,
    save,
    verify_adapter,
)


def fused_model(base_path, adapter):
    model, _ = load_model(base_path, lazy=True)
    model.set_dtype(mx.float16)
    config = json.loads((adapter / "adapter_config.json").read_text())
    parts = mx.load(str(adapter / "adapter_model.safetensors"))
    base = dict(tree_flatten(model.parameters()))
    modules = {
        k.removeprefix("base_model.model.").removesuffix(".lora_A.weight")
        for k in parts
        if k.endswith(".lora_A.weight")
    }
    if len(modules) != len(model.layers) * len(config["target_modules"]) or len(
        parts
    ) != 2 * len(modules):
        raise ValueError("Incomplete/unrecognized LoRA projection set")
    scale = config["lora_alpha"] / config["r"]
    for name in sorted(modules):
        prefix = "base_model.model." + name
        a, b = parts[prefix + ".lora_A.weight"], parts[prefix + ".lora_B.weight"]
        weight = base[name + ".weight"]
        if weight.shape != (b.shape[0], a.shape[1]) or a.shape[0] != b.shape[1]:
            raise ValueError(f"LoRA shape mismatch for {name}")
        fused = (
            weight.astype(mx.float32)
            + scale * (b.astype(mx.float32) @ a.astype(mx.float32))
        ).astype(mx.float16)
        mx.eval(fused)
        model.load_weights([(name + ".weight", fused)], strict=False)
        del base[name + ".weight"]
    mx.eval(model.parameters())
    mx.clear_cache()
    return model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--local-base", type=Path, required=True)
    p.add_argument("--adapter", type=Path, required=True)
    p.add_argument("--questions", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--mode",
        choices=["sample", "sample-guided", "eval-sft", "eval-dpo"],
        required=True,
    )
    p.add_argument("--batch-size", type=int, default=6)
    args = p.parse_args()
    sampled = args.mode in {"sample", "sample-guided"}
    guided = args.mode == "sample-guided"
    refs = (
        {
            r["id"]: r["reference"]
            for r in rows(DATA / "judge_guidance.jsonl")
            if "reference" in r
        }
        if guided
        else {}
    )
    qs = rows(args.questions)
    if (
        not qs
        or len({q["id"] for q in qs}) != len(qs)
        or (sampled and any(q["split"] == "test" for q in qs))
    ):
        raise ValueError("Invalid questions")
    sha = verify_adapter(args.adapter, sft=args.mode != "eval-dpo")
    tokenizer = AutoTokenizer.from_pretrained(args.adapter)
    model = fused_model(args.local_base, args.adapter)
    limit, count = (256, 1 if guided else 3) if sampled else (512, 1)
    opts = {
        "max_new_tokens": limit,
        "do_sample": sampled,
        "num_return_sequences": count,
        "num_beams": 1,
        "repetition_penalty": 1.0,
    }
    if sampled:
        opts.update(temperature=0.8, top_p=0.92, top_k=50)
    config = {
        "model": MODEL,
        "revision": REVISION,
        "mode": args.mode,
        "adapter_sha256": sha,
        "backend": "mlx",
        "base_precision": "fp16, fused LoRA",
        "generation": opts,
        "seed_scheme": "42 + first question number in each fixed batch",
        "batch_size": args.batch_size,
    }
    dest = args.output
    cfg_path = dest / "settings.json"
    if cfg_path.exists() and json.loads(cfg_path.read_text()) != config:
        raise ValueError("Settings differ from an existing generation run")
    save(cfg_path, config)
    eos = set(
        json.loads((args.local_base / "generation_config.json").read_text())[
            "eos_token_id"
        ]
    )
    sampler = make_sampler(temp=0.8, top_p=0.92, top_k=50) if sampled else None
    for i in range(0, len(qs), args.batch_size):
        group = qs[i : i + args.batch_size]
        files = [dest / (q["id"] + ".json") for q in group]
        if all(f.exists() for f in files):
            if all(
                json.loads(f.read_text())["question"] == q
                for f, q in zip(files, group, strict=True)
            ):
                continue
            raise ValueError("Saved prompts changed")
        seed = 42 + int(group[0]["id"].rsplit("_", 1)[1])
        mx.random.seed(seed)
        batch_size = len(group) * count
        gen = BatchGenerator(
            model,
            stop_tokens=eos,
            sampler=sampler,
            completion_batch_size=batch_size,
            prefill_batch_size=min(batch_size, 4),
        )
        tokens = [
            tokenizer.apply_chat_template(
                generation_messages(q, refs[q["id"]] if guided else None),
                tokenize=True,
                add_generation_prompt=True,
            )
            for q in group
        ]
        uids = gen.insert([t for t in tokens for _ in range(count)], max_tokens=limit)
        outputs = {u: [] for u in uids}
        stopped = {}
        while responses := gen.next():
            for r in responses:
                outputs[r.uid].append(r.token)
                if r.finish_reason:
                    stopped[r.uid] = r.finish_reason == "stop"
        for j, (q, f) in enumerate(zip(group, files, strict=True)):
            answers = []
            for uid in uids[j * count : (j + 1) * count]:
                ids = outputs[uid]
                answers.append(
                    {
                        "text": tokenizer.decode(ids, skip_special_tokens=True).strip(),
                        "tokens": len(ids),
                        "ended_with_eos": stopped[uid],
                    }
                )
            save(f, {"question": q, "answers": answers, "seed": seed})
        print("Completed", group[-1]["id"], flush=True)
        mx.clear_cache()


if __name__ == "__main__":
    main()
