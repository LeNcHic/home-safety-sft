"""Apply documented adjudications to model judgments; require one decision for every prompt."""

import argparse
from pathlib import Path
from common import rows, save


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("packet", "reviews", "audit", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    args = p.parse_args()
    packet = {e["id"]: e for e in rows(args.packet)}
    decisions = {}
    for path in (args.reviews, args.audit):
        seen = set()
        for r in rows(path):
            ident = r["id"]
            if ident in seen or r["packet_sha256"] != packet[ident]["packet_sha256"]:
                raise ValueError(f"Stale or duplicate review {ident} in {path}")
            seen.add(ident)
            decisions[ident] = r
    if set(decisions) != set(packet):
        raise ValueError(f"Missing decisions: {set(packet) - set(decisions)}")
    save(args.out, [decisions[i] for i in packet], jsonl=True)


if __name__ == "__main__":
    main()
