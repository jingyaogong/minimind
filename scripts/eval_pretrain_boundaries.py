"""Measure premature EOS on unfinished documents and EOS likelihood at real endings."""
import argparse
from itertools import islice
import json
from pathlib import Path
import sys

import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM


def documents(path):
    with path.open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}, line {line_number}: invalid JSON") from exc
            if not isinstance(row, dict) or not isinstance(row.get("text"), str):
                raise ValueError(f"{path}, line {line_number}: expected a string in the text field")
            yield row["text"]


@torch.inference_mode()
def evaluate(model, tokenizer, texts, prefix_lengths, horizon, batch_size=8, end_max_tokens=None):
    lengths = list(dict.fromkeys(prefix_lengths))
    if not lengths or min(lengths) < 1 or horizon < 1 or batch_size < 1:
        raise ValueError("prefix lengths, horizon and batch size must be positive")
    end_limit = max(lengths) if end_max_tokens is None else end_max_tokens
    capacity = model.config.max_position_embeddings
    if not 1 <= end_limit <= capacity or max(lengths) + horizon - 1 > capacity:
        raise ValueError("requested contexts exceed the model capacity or the ending limit is invalid")

    device = model.device
    eos = tokenizer.eos_token_id
    bos = tokenizer.bos_token_id
    if eos is None or bos is None:
        raise ValueError("the tokenizer must define BOS and EOS")
    markers = {bos, eos, tokenizer.pad_token_id}
    summaries = {length: {"prefix_tokens": length, "documents": 0, "early_eos": 0,
                          "first_eos_by_step": [0] * horizon, "gold_context_eos_top1_by_step": [0] * horizon,
                          "gold_nll_sum": 0.0} for length in lengths}
    read = skipped = true_ends = eos_correct = 0
    end_nll = 0.0
    texts = iter(texts)
    model.eval()
    while batch := list(islice(texts, batch_size)):
        read += len(batch)
        sequences = []
        for text in batch:
            ids = tokenizer.encode(text, add_special_tokens=False)
            if not markers.isdisjoint(ids):
                skipped += 1
                continue
            seq = [bos, *ids]
            sequences.append(seq)
            if len(seq) <= end_limit:
                inp = torch.tensor([seq], device=device)
                logits = model(inp, logits_to_keep=1).logits[0, -1].float()
                end_nll -= logits.log_softmax(-1)[eos].item()
                eos_correct += int(logits.argmax().item() == eos)
                true_ends += 1

        for length, result in summaries.items():
            eligible = [seq[:length + horizon] for seq in sequences if len(seq) >= length + horizon]
            if not eligible:
                continue
            data = torch.tensor(eligible, device=device)
            # The last logit predicts the last real reference token. BOS is included in length.
            logits = model(data[:, :-1], logits_to_keep=horizon).logits.float()
            gold = data[:, length:]
            logp = logits.log_softmax(-1)
            result["gold_nll_sum"] -= logp.gather(-1, gold.unsqueeze(-1)).double().sum().item()
            top_eos = logits.argmax(-1).eq(eos).sum(0).tolist()
            for i, count in enumerate(top_eos):
                result["gold_context_eos_top1_by_step"][i] += count
            generated = model.generate(inputs=data[:, :length], max_new_tokens=horizon,
                                       do_sample=False, eos_token_id=eos, use_cache=True)
            for reply in generated[:, length:].tolist():
                if eos in reply:
                    result["early_eos"] += 1
                    result["first_eos_by_step"][reply.index(eos)] += 1
            result["documents"] += len(eligible)

    for result in summaries.values():
        total = result.pop("gold_nll_sum")
        tokens = result["documents"] * horizon
        result["gold_tokens"] = tokens
        result["mean_gold_nll"] = total / tokens if tokens else None
    return {"documents_read": read, "rows_with_boundary_markers_skipped": skipped, "horizon": horizon,
            "natural_end": {"max_prompt_tokens": end_limit, "documents": true_ends, "eos_top1": eos_correct,
                            "mean_eos_nll": end_nll / true_ends if true_ends else None},
            "prefixes": list(summaries.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_path", type=Path, required=True, help="JSONL with one complete document in each text field")
    parser.add_argument("--weight_path", type=Path, default=ROOT / "out/pretrain_768.pth")
    parser.add_argument("--tokenizer_path", type=Path, default=ROOT / "model")
    parser.add_argument("--hidden_size", type=int, default=768)
    parser.add_argument("--num_hidden_layers", type=int, default=8)
    parser.add_argument("--use_moe", type=int, choices=(0, 1), default=0)
    parser.add_argument("--prefix_lengths", type=int, nargs="+", default=[128, 256, 339], help="input lengths including BOS")
    parser.add_argument("--horizon", type=int, default=16, help="number of genuine continuation tokens required")
    parser.add_argument("--end_max_tokens", type=int, help="largest complete prompt for natural EOS scoring, defaults to longest prefix")
    parser.add_argument("--max_docs", type=int, default=128, help="maximum JSONL documents to examine")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, help="write JSON to a file, defaults to stdout")
    args = parser.parse_args()
    if args.max_docs < 1:
        parser.error("--max_docs must be positive")
    config = MiniMindConfig(hidden_size=args.hidden_size, num_hidden_layers=args.num_hidden_layers, use_moe=bool(args.use_moe))
    model = MiniMindForCausalLM(config)
    model.load_state_dict(torch.load(args.weight_path, map_location="cpu", weights_only=True), strict=True)
    tokenizer = AutoTokenizer.from_pretrained(str(args.tokenizer_path))
    rows = islice(documents(args.data_path), args.max_docs)
    result = evaluate(model.to(args.device), tokenizer, rows, args.prefix_lengths, args.horizon, args.batch_size, args.end_max_tokens)
    data = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    if args.output:
        args.output.write_text(data, encoding="utf-8")
    else:
        sys.stdout.write(data)


if __name__ == "__main__":
    main()
