"""Find identical Agent RL inputs with different sets of ground-truth targets."""

import argparse
import hashlib
import json
from pathlib import Path


def check_targets(lines, examples=5):
    groups = {}
    rows = labeled = 0
    for line_number, line in enumerate(lines, 1):
        try:
            row = json.loads(line)
            messages, targets = row["conversations"], row["gt"]
            if not isinstance(messages, list) or not messages or not isinstance(targets, list):
                raise ValueError("expected a nonempty conversations list and a gt list")
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"line {line_number}: {error}") from error
        rows += 1
        if not targets:
            continue
        labeled += 1
        # AgentRLDataset drops the last turn. Keep all preceding messages, including tool schemas and order.
        serialized = json.dumps(messages[:-1], ensure_ascii=False, separators=(",", ":"))
        key = hashlib.sha256(serialized.encode("utf-8")).digest()
        variants = groups.setdefault(key, {})
        # calculate_rewards checks individual targets and divides by len(gt). Order is immaterial, multiplicity is not.
        signature = tuple(sorted(json.dumps(value, ensure_ascii=False) for value in targets))
        if signature not in variants:
            variants[signature] = {"first_line": line_number, "rows": 0}
        variants[signature]["rows"] += 1

    conflicts = [variants for variants in groups.values() if len(variants) > 1]
    counts = [(sum(v["rows"] for v in group.values()), group) for group in conflicts]
    counts.sort(key=lambda entry: -entry[0])  # Equal-size groups keep their file order.
    return {
        "rows": rows,
        "labeled_rows": labeled,
        "distinct_labeled_inputs": len(groups),
        "inputs_with_different_targets": len(conflicts),
        "rows_in_these_inputs": sum(count for count, _ in counts),
        "examples": [
            {"rows": count, "variants": [
                {"gt": [json.loads(value) for value in signature], **location}
                for signature, location in variants.items()
            ]}
            for count, variants in counts[:examples]
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Agent RL JSONL file")
    parser.add_argument("--examples", type=int, default=5, help="number of groups to show, largest first")
    args = parser.parse_args()
    if args.examples < 0:
        parser.error("--examples must be nonnegative")
    try:
        with args.dataset.open(encoding="utf-8") as lines:
            report = check_targets(lines, args.examples)
    except (OSError, ValueError) as error:
        parser.exit(2, f"{args.dataset}: {error}\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return int(report["inputs_with_different_targets"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
