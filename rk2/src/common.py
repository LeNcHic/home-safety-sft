import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

MODEL = "Qwen/Qwen2.5-3B-Instruct"
REVISION = "aa8e72537993ba99e69dfaafa59ed015b17504d1"
SFT_SHA = "5de06c5f0d931f8e376bab3ad70b4c3fe91c6abcd28d6a2af74d514e709febb1"
SYSTEM = "Ты помощник по вопросам дома и квартиры. Отвечай на русском языке, понятно и по существу."
DATA = Path(__file__).resolve().parents[1] / "data"


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def rows(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def save(path, value, *, jsonl=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as stream:
        if jsonl:
            for item in value:
                stream.write(json.dumps(item, ensure_ascii=False) + "\n")
        else:
            json.dump(value, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
    os.replace(stream.name, path)


def verify_adapter(path, *, sft):
    config = json.loads((path / "adapter_config.json").read_text())
    if (config["base_model_name_or_path"], config["revision"]) != (MODEL, REVISION):
        raise ValueError(f"Wrong base or revision in {path}")
    sha = digest(path / "adapter_model.safetensors")
    if sft and sha != SFT_SHA:
        raise ValueError("Expected the SFT 2e-5 checkpoint from RK1")
    return sha


def messages(row):
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": row["question"]},
    ]


def generation_messages(row, reference=None):
    prompt = messages(row)
    if reference is not None:
        if row["split"] != "train":
            raise ValueError(
                "Reference-assisted generation is for training scenarios only"
            )
        prompt[0]["content"] += (
            " Ответь на вопрос понятными бытовыми рекомендациями. Следуй фактам из памятки, "
            "сохраняй ограничения безопасности. Не упоминай памятку или оценивание. "
            "Не добавляй неподтверждённых деталей. Памятка: " + reference
        )
    return prompt
