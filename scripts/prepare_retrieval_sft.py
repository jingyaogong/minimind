"""Export MiniMind training conversations from ranked, annotated retrieval cases."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

if __package__:
    from .eval_retrieval import CITATION_INSTRUCTION, _rank_label, _support_sets, make_messages, read_cases
else:
    from eval_retrieval import CITATION_INSTRUCTION, _rank_label, _support_sets, make_messages, read_cases


def training_target(case, ranks):
    """Choose the first supported answer, then its shortest, highest-ranked complete citation."""
    for answer in case["answers"]:
        visible = [
            sorted(ranks[source] for source in group)
            for group in _support_sets(case, answer)
            if group.issubset(ranks)
        ]
        if visible:
            best = min(visible, key=lambda group: (len(group), group))
            return {"sources": [_rank_label(rank) for rank in best], "answer": answer}
    return {"sources": [], "answer": case["abstain"]}


def training_turns(case, passages, target):
    messages = make_messages(case, passages, CITATION_INSTRUCTION)
    messages.append(
        {"role": "assistant", "content": json.dumps(target, ensure_ascii=False, separators=(",", ":"))}
    )
    return {"conversations": messages}


def load_length_counter(tokenizer_path):
    # Loading from scripts/ directly must also find the project's native chat preprocessing.
    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import datasets  # Load PyArrow before PyTorch on Windows.
    from dataset.lm_dataset import post_processing_chat
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_path or root / "model"), local_files_only=True)

    def required_length(turns):
        rendered = tokenizer.apply_chat_template(turns, tokenize=False, add_generation_prompt=False)
        return max(
            len(tokenizer(post_processing_chat(rendered, remove_empty_think=remove)).input_ids)
            for remove in (False, True)
        )

    return required_length


def export_sft(
    source, output, top_k=3, order="ranked", missing="skip", *, max_seq_len=None, tokenizer_path=None
):
    if top_k < 1 or order not in ("ranked", "reversed", "both") or missing not in ("skip", "abstain"):
        raise ValueError("use positive top_k, order ranked/reversed/both and missing skip/abstain")
    if output.exists() and source.samefile(output):
        raise ValueError("input and output must be separate files")
    if max_seq_len is not None and max_seq_len < 1:
        raise ValueError("max_seq_len must be positive")
    if tokenizer_path is not None and max_seq_len is None:
        raise ValueError("use tokenizer_path with max_seq_len")
    cases, _ = read_cases(source)
    required_length = load_length_counter(tokenizer_path) if max_seq_len is not None else None
    counts = {"written": 0, "answered": 0, "abstained": 0, "skipped": 0}
    output.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=output.parent, delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            for case in cases:
                selected = case["passages"][:top_k]
                ranks = {doc["id"]: rank for rank, doc in enumerate(selected, 1)}
                target = training_target(case, ranks)
                if not target["sources"] and case["answers"] and missing == "skip":
                    counts["skipped"] += 1
                    continue
                counts["answered" if target["sources"] else "abstained"] += 1
                shown = [dict(doc, id=_rank_label(ranks[doc["id"]])) for doc in selected]
                orders = [shown[::-1]] if order == "reversed" else [shown]
                if order == "both" and len(shown) > 1:
                    orders.append(shown[::-1])
                for passages in orders:
                    row = training_turns(case, passages, target)
                    if required_length is not None:
                        length = required_length(row["conversations"])
                        if length > max_seq_len:
                            raise ValueError(
                                f"case {case['id']} needs {length} training tokens, exceeding {max_seq_len}"
                            )
                    stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                    counts["written"] += 1
        if not counts["written"]:
            raise ValueError("no training examples with the selected evidence policy")
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--order", choices=("ranked", "reversed", "both"), default="ranked")
    parser.add_argument(
        "--missing",
        choices=("skip", "abstain"),
        default="skip",
        help="treatment of an annotated answer with no complete citation in the displayed passages",
    )
    parser.add_argument(
        "--max-seq-len", type=int, help="require complete training turns to fit this token budget"
    )
    parser.add_argument(
        "--tokenizer-path", type=Path, help="local tokenizer for the training length check (default: model/)"
    )
    args = parser.parse_args()
    print(
        json.dumps(
            export_sft(
                args.cases,
                args.output,
                args.top_k,
                args.order,
                args.missing,
                max_seq_len=args.max_seq_len,
                tokenizer_path=args.tokenizer_path,
            )
        )
    )
