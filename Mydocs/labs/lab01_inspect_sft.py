"""Lab01: inspect real SFT template and unshifted labels, without training.

Uses the project's SFTDataset helpers. Deliberately skips the random system
insertion and empty-thinking removal in __getitem__, so this example is stable.
"""

import argparse
import os
import sys
from pathlib import Path

os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

# Match the repository's import order for Windows pyarrow/torch compatibility.
import datasets
from transformers import AutoTokenizer
from dataset.lm_dataset import SFTDataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "lab01_dialogue.jsonl")
    parser.add_argument("--max-length", type=int, default=48)
    args = parser.parse_args()
    if args.max_length < 1:
        parser.error("--max-length must be positive")

    datasets.disable_progress_bars()
    tokenizer = AutoTokenizer.from_pretrained(str(ROOT / "model"), local_files_only=True)
    dataset = SFTDataset(str(args.data), tokenizer, max_length=args.max_length)
    messages = dataset.samples[0]["conversations"]

    # Call the real helpers directly to keep random preprocessing out of this lab.
    rendered = dataset.create_chat_prompt(messages)
    token_ids = tokenizer(rendered).input_ids
    original_length = len(token_ids)
    token_ids = token_ids[:dataset.max_length]
    padding_count = dataset.max_length - len(token_ids)
    token_ids += [tokenizer.pad_token_id] * (dataset.max_length - len(token_ids))
    labels = dataset.generate_labels(token_ids)

    print("=== Chat template text BEFORE truncation ===")
    print(rendered)
    print(f"Original tokens: {original_length}; max_length: {dataset.max_length}; padding added: {padding_count}")
    print("=== Token and label table BEFORE shift ===")
    print(f"{'pos':>3} {'token_id':>8} {'label':>7}  token_text")
    for position, (token_id, label) in enumerate(zip(token_ids, labels)):
        piece = tokenizer.decode([token_id], skip_special_tokens=False)
        print(f"{position:3d} {token_id:8d} {label:7d}  {piece!r}")
    effective_targets = sum(label != -100 for label in labels[1:])
    print(f"\nEffective targets AFTER shift: {effective_targets}")
    print("\nEach label describes the token in the SAME row.")
    print("During CE, target label at position j pairs with logits at position j-1.")
    print("No model weights were loaded; no training was performed.")


if __name__ == "__main__":
    main()
