"""Export the selected adapter, tokenizer and verified training provenance."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from common import MODEL, REVISION, digest, verify_adapter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument(
        "--out", type=Path, default=Path("artifacts/home-safety-dpo.zip")
    )
    args = parser.parse_args()
    selection = json.loads((args.results / "selection/selected.json").read_text())
    trial = args.results / selection["run"]
    adapter = trial / "adapter"
    run = json.loads((trial / "run.json").read_text())
    provenance = {
        "base": MODEL,
        "revision": REVISION,
        "selected_on_validation": selection,
        "adapter_sha256": verify_adapter(adapter, sft=False),
        **{
            k: run[k]
            for k in (
                "sft_sha256",
                "train_sha256",
                "validation_sha256",
                "trl",
                "device",
                "seed",
            )
        },
    }
    files = sorted(
        p for p in adapter.iterdir() if p.is_file() and p.name != "README.md"
    )
    manifest = (json.dumps(provenance, indent=2, ensure_ascii=False) + "\n").encode()
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(dir=args.out.parent, suffix=".zip", delete=False) as f:
        temp = Path(f.name)
    try:
        with ZipFile(temp, "w") as archive:
            for path in files:
                info = ZipInfo("adapter/" + path.name, (2026, 1, 1, 0, 0, 0))
                archive.writestr(info, path.read_bytes(), compress_type=ZIP_DEFLATED)
            archive.writestr(
                ZipInfo("manifest.json"), manifest, compress_type=ZIP_DEFLATED
            )
        with ZipFile(temp) as archive:
            if archive.testzip() is not None:
                raise ValueError("Archive CRC verification failed")

            with archive.open("adapter/adapter_model.safetensors") as weights:
                if (
                    hashlib.file_digest(weights, "sha256").hexdigest()
                    != provenance["adapter_sha256"]
                ):
                    raise ValueError(
                        "Exported weights differ from the selected adapter"
                    )
        temp.replace(args.out)
    finally:
        temp.unlink(missing_ok=True)
    print(digest(args.out), args.out)


if __name__ == "__main__":
    main()
