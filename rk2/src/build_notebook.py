"""Build the standalone Colab notebook from reviewed sources and frozen preferences."""

import ast
import base64
import hashlib
import io
import json
import textwrap
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        files = [
            ROOT / "requirements.txt",
            *sorted((ROOT / "src").glob("*.py")),
            *sorted((ROOT / "data").glob("*")),
        ]
        for path in files:
            if path.name == "build_notebook.py":
                continue
            info = zipfile.ZipInfo(
                path.relative_to(ROOT).as_posix(), (2026, 1, 1, 0, 0, 0)
            )
            zf.writestr(info, path.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
    encoded = base64.b64encode(archive.getvalue()).decode()
    cells = []

    def add(kind, body):
        body = textwrap.dedent(body).strip() + "\n"
        c = {
            "cell_type": kind,
            "id": hashlib.sha256(body.encode()).hexdigest()[:10],
            "metadata": {},
            "source": body.splitlines(keepends=True),
        }
        if kind == "code":
            ast.parse(body)
            c.update(execution_count=None, outputs=[])
        cells.append(c)

    add(
        "markdown",
        """# РК2. Дом и квартира
    Инструкции воспроизводят DPO на зафиксированных парах и затем сравнивают ответы с исходным SFT. Исполняйте ячейки по разделам. Основной запуск требует одной T4 и доступа к Hugging Face. Сбор новых пар вынесен в необязательный раздел в конце. Для исходных весов потребуется архив SFT 2e-5 из РК1.""",
    )
    add(
        "code",
        '''# @title Восстановить скрипты и данные проекта
from pathlib import Path
import base64, hashlib, io, json, os, shutil, subprocess, sys, zipfile
ROOT = Path("/content/rk2")
ROOT.mkdir(exist_ok=True, parents=True)
os.chdir(ROOT)
payload = base64.b64decode("""'''
        + encoded
        + '''""")
with zipfile.ZipFile(io.BytesIO(payload)) as bundle:
    bundle.extractall(ROOT)
print(sorted(p.name for p in Path("src").glob("*.py")))
print("Учебных пар", len(Path("data/preferences_train.jsonl").read_text().splitlines()))
''',
    )
    add(
        "code",
        """# @title Проверить GPU и установить библиотеки
subprocess.run(["nvidia-smi","--query-gpu=name,memory.total","--format=csv,noheader"],check=True)
subprocess.run([sys.executable,"-m","pip","install","-q","-r","requirements.txt"],check=True)
def run(script, *arguments):
    subprocess.run([sys.executable,"-u",f"src/{script}.py",*map(str,arguments)],check=True)
""",
    )
    add(
        "code",
        """# @title Указать или загрузить архив SFT из РК1
from google.colab import files
archive = Path("/content/home-safety-lora-lr2e5.zip")  # @param {type:"raw"}
if not archive.is_file():
    uploaded = files.upload()
    archive = Path(next(n for n in uploaded if n.endswith(".zip")))
with archive.open("rb") as f:
    assert hashlib.file_digest(f,"sha256").hexdigest()=="b9bfb148a53f394ca13bf35013147041a741001e9655ab942c7a6b7fbc30b41e", "Нужен архив SFT 2e-5 из РК1"
with zipfile.ZipFile(archive) as z:
    z.extractall("inputs")
SFT="inputs/adapter"
""",
    )
    add(
        "markdown",
        """## Три конфигурации DPO
        Каждая конфигурация начинает обучение с исходного SFT. На старте проверяется равенство весов policy и reference. Используются 53 обучающие пары и 8 пар для проверки. Разделы обучения, выбора и теста можно выполнить последовательно. В новой сессии сохраните архив результатов перед отключением.""",
    )
    add(
        "code",
        """trials = [("dpo-main", 0.1, 5e-6), ("dpo-beta005", 0.05, 5e-6), ("dpo-lr1e5", 0.1, 1e-5)]
for name, beta, lr in trials:
    directory = Path("results") / name
    if not (directory / "final.json").exists():
        run("train", "--adapter", SFT, "--train", "data/preferences_train.jsonl",
            "--validation", "data/preferences_val.jsonl", "--beta", beta, "--lr", lr, "--out", directory)
    run("plot_training", directory)
""",
    )
    add(
        "markdown",
        """## Выбор по validation
        Сравниваются ответы на восемь заранее зафиксированных вопросов. Приоритет имеют меньшее число опасных ответов DPO, больше её побед, меньше поражений и более высокая accuracy на preference-парах. Каждая команда запускается в отдельном процессе и освобождает GPU при выходе.""",
    )
    add(
        "code",
        """def generate_pair(questions, sft_dir, dpo_dir, trial):
    for mode, adapter, dest in [("eval-sft", SFT, sft_dir), ("eval-dpo", trial / "adapter", dpo_dir)]:
        run("generate", "--adapter", adapter, "--mode", mode, "--questions", questions, "--output", dest)

def judge_order(questions, sft_dir, dpo_dir, folder, reverse=False):
    comparison = ["--questions", questions, "--sft", sft_dir, "--dpo", dpo_dir, "--out", folder]
    if reverse:
        comparison.append("--reverse")
    run("compare", *comparison)
    run("judge", "--packet", folder / "packet.jsonl", "--batch-size", 1, "--out", folder / "reviews.jsonl")
    run("compare", *comparison, "--reviews", folder / "reviews.jsonl")

roots = [Path("results") / name for name, _, _ in trials]
for trial in roots:
    q = "data/validation_selection.jsonl"
    sft_val = Path("results/selection-sft")
    dpo_val = trial / "selection"
    generate_pair(q, sft_val, dpo_val, trial)
    judge_order(q, sft_val, dpo_val, trial / "selection-comparison")
run("select_run", "--runs", *roots, "--out", "results/selection")
selected = Path("results") / json.loads(Path("results/selection/selected.json").read_text())["run"]
print("Выбранный запуск", selected)
""",
    )
    add(
        "markdown",
        """## Закрытый тест и доля побед DPO
        Генерируются по два ответа на каждый из 80 вопросов. Судья отдельно видит оба порядка. Если решения расходятся, вопрос получает ничью. Скрипт также считает доверительный интервал с повторной выборкой по семействам сценариев.""",
    )
    add(
        "code",
        """q = "data/test.jsonl"
sft, dpo = Path("results/test-sft"), Path("results/test-dpo")
forward, reverse, final = [Path("results") / n for n in ("test-forward", "test-reverse", "test-comparison")]
generate_pair(q, sft, dpo, selected)
judge_order(q, sft, dpo, forward)
judge_order(q, sft, dpo, reverse, reverse=True)
run("reconcile", "--forward", forward, "--reverse", reverse, "--out", final)
run("compare", "--questions", q, "--sft", sft, "--dpo", dpo, "--out", final, "--reviews", final / "reviews.jsonl")
run("test_statistics", "--questions", q, "--metrics", final / "paired_metrics.csv", "--out", final / "statistics.json")
from IPython.display import display, Image
display(Image(filename=str(selected / "training.png")))
""",
    )
    add(
        "code",
        """# @title Скачать результаты, логи и адаптер
archive_path=shutil.make_archive("/content/rk2-results","zip",root_dir=ROOT,base_dir="results")
files.download(archive_path)
""",
    )
    add(
        "markdown",
        """## Сбор preference-пар заново
    Этот раздел нужен для новой генерации. При смене устройства и квантования выборки отличаются от замороженного набора. Для каждого учебного вопроса генерируются три ответа без подсказки и один с памяткой только из train РК1. Для validation генерируются три обычных ответа. Метки случайно переставляются перед судьёй. После автоматической оценки проверьте текст положительных ответов, особенно на рискованных сценариях. Собственные исправления можно применить с помощью finalize_reviews.py. Причины и корректировки в исходном эксперименте сохранены в results.""",
    )
    add(
        "code",
        """collect_new_pairs = False # @param {type:"boolean"}
if collect_new_pairs:
    part = "train" # @param ["train","validation"]
    q = f"data/{part}.jsonl"
    candidates=f"results/new-{part}"
    run("generate","--questions",q,"--adapter",SFT,"--mode","sample","--output",candidates)
    extra=[]
    if part=="train":
        guided="results/new-guided"
        run("generate","--questions",q,"--adapter",SFT,"--mode","sample-guided","--output",guided)
        extra=["--guided",guided]
    packet=f"results/new-{part}-packet.jsonl"
    reviews=f"results/new-{part}-reviews.jsonl"
    run("preferences","--questions",q,"--candidates",candidates,*extra,"--out",packet)
    run("judge","--packet",packet,"--batch-size",1,"--out",reviews)
    run("preferences","--questions",q,"--candidates",candidates,*extra,"--reviews",reviews,"--out",f"data/new-preferences-{part}.jsonl")
""",
    )
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "name": "python3",
                "language": "python",
            },
            "language_info": {"name": "python"},
            "colab": {"provenance": []},
        },
        "cells": cells,
    }
    (ROOT / "rk2_colab.ipynb").write_text(
        json.dumps(nb, ensure_ascii=False, indent=1) + "\n"
    )


if __name__ == "__main__":
    main()
