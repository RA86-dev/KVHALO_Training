"""
Convert text datasets to the flat uint16 .bin format expected by the KVHalo dataloader.

Supported input formats:
  .jsonl   — one JSON object per line, reads a text field (default: "text")
  .json    — JSON array of strings, or array of objects with a text field
  .txt     — plain text file, treated as one large document
  .csv     — CSV file, reads a text column (default: "text")
  .parquet — Parquet file, reads a text column (default: "text")

Usage:
  python convert.py input.jsonl output.bin
  python convert.py input.jsonl output.bin --tokenizer mistralai/Mistral-7B-Instruct-v0.3
  python convert.py input.csv output.bin --field content
  python convert.py input.parquet output.bin --field body --tokenizer gpt2
"""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

# Default tokenizer matches the teacher model in training_configuration.yaml
DEFAULT_TOKENIZER = "mistralai/Mistral-7B-Instruct-v0.3"


def iter_texts_jsonl(path: Path, field: str):
    with open(path, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"  ⚠️  Skipping malformed line {lineno}: {e}", file=sys.stderr)
                continue
            if isinstance(obj, str):
                yield obj
            elif isinstance(obj, dict):
                if field not in obj:
                    raise KeyError(f"Field '{field}' not found in line {lineno}. Available keys: {list(obj.keys())}")
                yield str(obj[field])
            else:
                print(f"  ⚠️  Skipping line {lineno}: unexpected type {type(obj)}", file=sys.stderr)


def iter_texts_json(path: Path, field: str):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("JSON file must contain a top-level array.")
    for i, item in enumerate(data):
        if isinstance(item, str):
            yield item
        elif isinstance(item, dict):
            if field not in item:
                raise KeyError(f"Field '{field}' not found in item {i}. Available keys: {list(item.keys())}")
            yield str(item[field])
        else:
            print(f"  ⚠️  Skipping item {i}: unexpected type {type(item)}", file=sys.stderr)


def iter_texts_txt(path: Path, **_):
    with open(path, "r", encoding="utf-8") as f:
        yield f.read()


def iter_texts_csv(path: Path, field: str):
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError("CSV file appears to be empty.")
        if field not in reader.fieldnames:
            raise KeyError(f"Field '{field}' not found. Available columns: {reader.fieldnames}")
        for row in reader:
            text = row[field].strip()
            if text:
                yield text


def iter_texts_parquet(path: Path, field: str):
    try:
        import pandas as pd
    except ImportError:
        raise ImportError("Install pandas and pyarrow to read Parquet files: pip install pandas pyarrow")
    df = pd.read_parquet(path)
    if field not in df.columns:
        raise KeyError(f"Field '{field}' not found. Available columns: {list(df.columns)}")
    for text in df[field].dropna().astype(str):
        text = text.strip()
        if text:
            yield text


READERS = {
    ".jsonl": iter_texts_jsonl,
    ".json":  iter_texts_json,
    ".txt":   iter_texts_txt,
    ".csv":   iter_texts_csv,
    ".parquet": iter_texts_parquet,
}


def convert(input_path: Path, output_path: Path, tokenizer_id: str, field: str, chunk: int = 50_000):
    suffix = input_path.suffix.lower()
    if suffix not in READERS:
        raise ValueError(f"Unsupported file type '{suffix}'. Supported: {', '.join(READERS)}")

    print(f"📖 Loading tokenizer: {tokenizer_id}")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_id)

    reader = READERS[suffix]
    token_buffer = []
    doc_count = 0
    total_tokens = 0

    print(f"🔄 Converting {input_path} → {output_path} ...")

    for text in reader(input_path, field=field):
        ids = tokenizer.encode(text, add_special_tokens=False)
        token_buffer.extend(ids)
        doc_count += 1
        total_tokens += len(ids)

        if doc_count % chunk == 0:
            print(f"   Processed {doc_count:,} documents | {total_tokens:,} tokens so far...")

    if not token_buffer:
        raise ValueError("No tokens were produced. Check that the input file has content.")

    # Clip any token IDs that don't fit in uint16 (vocab > 65535 is uncommon but possible)
    max_id = max(token_buffer)
    if max_id > 65535:
        raise ValueError(
            f"Token ID {max_id} exceeds uint16 range (65535). "
            "Use a tokenizer with vocab size ≤ 65536."
        )

    arr = np.array(token_buffer, dtype=np.uint16)
    arr.tofile(output_path)

    size_mb = output_path.stat().st_size / 1024 / 1024
    print(f"\n✅ Done!")
    print(f"   Documents : {doc_count:,}")
    print(f"   Tokens    : {total_tokens:,}")
    print(f"   Output    : {output_path} ({size_mb:.1f} MB)")


def main():
    parser = argparse.ArgumentParser(
        description="Convert text datasets to the flat uint16 .bin format for KVHalo training.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("input",  type=Path, help="Input file (.jsonl, .json, .txt, .csv, .parquet)")
    parser.add_argument("output", type=Path, help="Output .bin file")
    parser.add_argument(
        "--tokenizer", default=DEFAULT_TOKENIZER, metavar="MODEL_ID",
        help=f"Hugging Face tokenizer to use (default: {DEFAULT_TOKENIZER})"
    )
    parser.add_argument(
        "--field", default="text", metavar="FIELD",
        help="Text field name for JSONL/JSON/CSV/Parquet inputs (default: 'text')"
    )
    args = parser.parse_args()

    if not args.input.exists():
        print(f"❌ Input file not found: {args.input}", file=sys.stderr)
        sys.exit(1)

    if args.output.suffix.lower() != ".bin":
        print(f"⚠️  Output path does not end in .bin: {args.output}", file=sys.stderr)

    try:
        convert(args.input, args.output, args.tokenizer, args.field)
    except (KeyError, ValueError, ImportError) as e:
        print(f"❌ {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
