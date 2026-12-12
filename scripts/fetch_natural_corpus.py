"""
Download a compact (~8 MB / ~2M-token) natural-English corpus shard from
HuggingFaceFW/fineweb-edu (streaming) into `smol-tasks/data/natural_corpus.jsonl`.

Provides genuinely non-repeating, multi-domain natural prose for `1k -> 1m`
filler and `delta_ppl` with zero template memorization.
"""

from __future__ import annotations

import argparse
import json
import os


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-mb", type=float, default=8.0, help="Target corpus size in MB (~2M tokens at 8MB)")
    parser.add_argument(
        "--out",
        type=str,
        default=os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "natural_corpus.jsonl")),
    )
    args = parser.parse_args()

    from datasets import load_dataset

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    target_bytes = int(args.target_mb * 1024 * 1024)
    written_bytes = 0
    n_docs = 0

    print(f"[CORPUS] Streaming HuggingFaceFW/fineweb-edu (sample-10BT) -> {args.out} (target={args.target_mb} MB)")
    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)

    with open(args.out, "w", encoding="utf-8") as f:
        for row in ds:
            text = (row.get("text") or "").strip()
            # Prefer clean, long, multi-paragraph prose documents
            if len(text) < 2500 or text.count("\n") < 4:
                continue
            rec = json.dumps({"id": n_docs, "text": text}, ensure_ascii=False) + "\n"
            f.write(rec)
            written_bytes += len(rec.encode("utf-8"))
            n_docs += 1
            if written_bytes >= target_bytes:
                break

    print(f"[CORPUS] Done! Saved {n_docs} long natural documents ({written_bytes / (1024*1024):.2f} MB)")


if __name__ == "__main__":
    main()
