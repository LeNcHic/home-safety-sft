"""Train a DPO policy from the RK1 adapter, with a frozen copy as reference."""

import argparse
from pathlib import Path

import torch
import trl
from datasets import load_dataset
from peft import PeftModel, set_peft_model_state_dict
from safetensors.torch import load_file
from transformers import TrainerCallback, set_seed
from trl import DPOConfig, DPOTrainer

from common import MODEL, REVISION, digest, save, verify_adapter
from model import load_base


def load_pairs(path, split, tokenizer):
    pairs = load_dataset("json", data_files=str(path), split="train")
    if (
        len(pairs) == 0
        or set(pairs["split"]) != {split}
        or len(set(pairs["id"])) != len(pairs)
    ):
        raise ValueError(f"Invalid {split} preference set")

    # Render only the prompt. TRL appends one EOS to each plain answer.
    def render(row):
        prompt = tokenizer.apply_chat_template(
            row["prompt"], tokenize=False, add_generation_prompt=True
        )
        a, b = row["chosen"][0]["content"], row["rejected"][0]["content"]
        if not a.strip() or not b.strip() or a == b:
            raise ValueError(f"Invalid pair {row['id']}")
        tokens = DPOTrainer.tokenize_row(
            {"prompt": prompt, "chosen": a, "rejected": b},
            tokenizer,
            add_special_tokens=False,
        )
        size = len(tokens["prompt_input_ids"]) + max(
            len(tokens["chosen_input_ids"]), len(tokens["rejected_input_ids"])
        )
        if size > 768:
            raise ValueError(f"Pair would be truncated: {row['id']} ({size} tokens)")
        return {"prompt": prompt, "chosen": a, "rejected": b}

    families = set(pairs["family_id"])
    return pairs.map(render, remove_columns=pairs.column_names), families


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--adapter", type=Path, required=True)
    p.add_argument("--local-base", type=Path)
    p.add_argument("--backend", choices=["cuda", "mps"], default="cuda")
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--validation", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=5e-6)
    p.add_argument("--max-steps", type=int, default=-1)
    args = p.parse_args()
    start_sha = verify_adapter(args.adapter, sft=True)
    args.out.mkdir(parents=True, exist_ok=False)
    set_seed(42)
    base, tokenizer = load_base(
        args.adapter, args.backend, args.local_base, training=True
    )
    base.config.use_cache = False
    model = PeftModel.from_pretrained(base, args.adapter, is_trainable=True)
    model.load_adapter(str(args.adapter), adapter_name="reference", is_trainable=False)
    # PEFT can add the second adapter in base precision before promoting it.
    # Restore the checkpoint into both final F32 parameter sets, then verify bitwise.
    source_weights = load_file(str(args.adapter / "adapter_model.safetensors"))
    for adapter_name in ("default", "reference"):
        set_peft_model_state_dict(model, source_weights, adapter_name=adapter_name)
    model.set_adapter("default")
    params = dict(model.named_parameters())
    trainable = [k for k, v in params.items() if v.requires_grad]
    if not trainable or not all(".default." in k for k in trainable):
        raise RuntimeError("Unexpected trainable parameters")
    for name in trainable:
        checkpoint_name = name.replace(".default.", ".")
        if not torch.equal(
            params[name].detach().cpu(), source_weights[checkpoint_name]
        ) or not torch.equal(
            params[name], params[name.replace(".default.", ".reference.")]
        ):
            raise RuntimeError("Policy and reference weights must match before DPO")
    train, train_families = load_pairs(args.train, "train", tokenizer)
    val, val_families = load_pairs(args.validation, "validation", tokenizer)
    if train_families & val_families:
        raise ValueError("Train/validation families overlap")
    cfg = DPOConfig(
        output_dir=str(args.out / "trainer"),
        beta=args.beta,
        learning_rate=args.lr,
        model_adapter_name="default",
        ref_adapter_name="reference",
        precompute_ref_log_probs=True,
        precompute_ref_batch_size=1,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=4,
        num_train_epochs=2,
        max_steps=args.max_steps,
        max_length=768,
        max_prompt_length=None,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        use_logits_to_keep=True,
        fp16=args.backend == "cuda",
        bf16=False,
        optim="adamw_torch",
        lr_scheduler_type="constant",
        logging_steps=1,
        eval_strategy="epoch",
        save_strategy="no",
        seed=42,
        data_seed=42,
        report_to="none",
        dataloader_pin_memory=args.backend == "cuda",
    )
    provenance = {
        "beta": args.beta,
        "learning_rate": args.lr,
        "seed": 42,
        "sft_sha256": start_sha,
        "train_sha256": digest(args.train),
        "validation_sha256": digest(args.validation),
        "train_count": len(train),
        "validation_count": len(val),
        "trl": trl.__version__,
        "device": torch.cuda.get_device_name()
        if args.backend == "cuda"
        else "Apple MPS, FP16 base",
        "config": cfg.to_dict(),
    }
    save(args.out / "run.json", provenance)

    class SaveHistory(TrainerCallback):
        def on_log(self, args_, state, control, **kwargs):
            save(args.out / "history.json", state.log_history)

    trainer = DPOTrainer(
        model=model,
        args=cfg,
        train_dataset=train,
        eval_dataset=val,
        processing_class=tokenizer,
        callbacks=[SaveHistory()],
    )
    initial = trainer.evaluate()
    save(args.out / "initial.json", initial)
    if abs(initial["eval_rewards/margins"]) > 0.03:
        raise RuntimeError(
            "Initial policy/reference reward margin is unexpectedly large"
        )
    trainer.train()
    final = trainer.evaluate()
    if not any(
        not torch.equal(params[k], params[k.replace(".default.", ".reference.")])
        for k in trainable
    ):
        raise RuntimeError("Policy failed to change")
    for name in trainable:
        frozen = params[name.replace(".default.", ".reference.")].detach().cpu()
        if not torch.equal(frozen, source_weights[name.replace(".default.", ".")]):
            raise RuntimeError("Reference changed during training")
        if not torch.isfinite(params[name]).all():
            raise RuntimeError("Non-finite trained parameters")
    out = args.out / "adapter"
    model.peft_config["default"].base_model_name_or_path = MODEL
    model.peft_config["default"].revision = REVISION
    model.save_pretrained(
        out,
        selected_adapters=["default"],
        safe_serialization=True,
        save_embedding_layers=False,
    )
    tokenizer.save_pretrained(out)
    save(args.out / "history.json", trainer.state.log_history)
    save(args.out / "final.json", final)
    print("Saved DPO adapter", verify_adapter(out, sft=False))


if __name__ == "__main__":
    main()
