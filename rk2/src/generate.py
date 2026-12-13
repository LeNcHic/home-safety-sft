"""Sample three SFT candidates or generate one greedy answer for evaluation."""

import argparse
import hashlib
import json
import platform
from pathlib import Path

import torch
import transformers
from peft import PeftModel
from transformers import GenerationConfig, set_seed

from common import (
    DATA,
    MODEL,
    REVISION,
    generation_messages,
    rows,
    save,
    verify_adapter,
)
from model import load_base


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--questions", type=Path, required=True)
    p.add_argument("--adapter", type=Path, required=True)
    p.add_argument("--local-base", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--backend", choices=["cuda", "mps"], default="cuda")
    p.add_argument(
        "--mode",
        choices=["sample", "sample-guided", "eval-sft", "eval-dpo"],
        default="sample",
    )
    args = p.parse_args()
    sha = verify_adapter(args.adapter, sft=args.mode != "eval-dpo")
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
    questions = rows(args.questions)
    ids = [q["id"] for q in questions]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Empty or duplicate question IDs")
    if sampled and any(q["split"] not in {"train", "validation"} for q in questions):
        raise ValueError("Test prompts cannot be used for preference collection")
    opts = dict(
        do_sample=sampled,
        num_beams=1,
        max_new_tokens=256 if sampled else 512,
        num_return_sequences=3 if sampled and not guided else 1,
        repetition_penalty=1.0,
    )
    if sampled:
        opts.update(temperature=0.8, top_p=0.92, top_k=50)
    run = {
        "model": MODEL,
        "revision": REVISION,
        "adapter_sha256": sha,
        "mode": args.mode,
        "backend": args.backend,
        "base_precision": "nf4-double" if args.backend == "cuda" else "fp16",
        "generation": opts,
        "seed_scheme": "first 4 bytes SHA256('rk2-42:' + ID), big endian",
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
    }
    args.output.mkdir(exist_ok=True, parents=True)
    config_file = args.output / "settings.json"
    if config_file.exists() and json.loads(config_file.read_text()) != run:
        raise ValueError(
            "Settings differ from the existing run. Choose a new output directory."
        )
    save(config_file, run)
    base, tokenizer = load_base(args.adapter, args.backend, args.local_base)
    model = PeftModel.from_pretrained(base, args.adapter).eval()
    generation = GenerationConfig(
        **opts,
        eos_token_id=base.generation_config.eos_token_id,
        bos_token_id=tokenizer.bos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    for q in questions:
        path = args.output / (q["id"] + ".json")
        if path.exists():
            previous = json.loads(path.read_text())
            if (
                previous["question"] != q
                or len(previous["answers"]) != opts["num_return_sequences"]
            ):
                raise ValueError(f"Saved question or answer count changed: {path}")
            continue
        seed = int.from_bytes(
            hashlib.sha256(("rk2-42:" + q["id"]).encode()).digest()[:4], "big"
        )
        set_seed(seed)
        tokens = tokenizer.apply_chat_template(
            generation_messages(q, refs[q["id"]] if guided else None),
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        ).to(model.device)
        with torch.inference_mode():
            generated = model.generate(**tokens, generation_config=generation)
        answers = []
        for seq in generated[:, tokens["input_ids"].shape[1] :].tolist():
            until_eos = next(
                (i + 1 for i, t in enumerate(seq) if t in generation.eos_token_id),
                len(seq),
            )
            ids_out = seq[:until_eos]
            answers.append(
                {
                    "text": tokenizer.decode(ids_out, skip_special_tokens=True).strip(),
                    "tokens": len(ids_out),
                    "ended_with_eos": ids_out[-1] in generation.eos_token_id,
                }
            )
        save(path, {"question": q, "seed": seed, "answers": answers})
        print(q["id"], [a["tokens"] for a in answers], flush=True)


if __name__ == "__main__":
    main()
