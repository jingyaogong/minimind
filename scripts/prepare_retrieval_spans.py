"""Convert source offsets and evidence quotes into MiniMind retrieval evaluation cases."""
import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote

if __package__:
    from .eval_retrieval import _unique_keys, read_cases
else:
    from eval_retrieval import _unique_keys, read_cases


def interval(record):
    source = record["source_id"]
    start = record["start"]
    text = record["text"]
    if not isinstance(source, str) or not source.strip() or source != source.strip():
        raise ValueError("source_id must be a nonempty identifier without surrounding whitespace")
    if type(start) is not int or start < 0:
        raise ValueError("start must be a nonnegative Unicode character offset")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must contain a non-whitespace character")
    return source, start + len(text) - len(text.lstrip()), text.strip()


def chunk_id(span):
    source, start, text = span
    return f"{quote(source, safe='/')}@{start}-{start + len(text)}"


def resolve_support(annotations, passages):
    groups = {}
    for answer, spans in annotations.items():
        sources = set()
        for gold in spans:
            parent, begin, evidence = gold
            end = begin + len(evidence)
            covered = []
            for chunk in passages:
                source, start, text = chunk
                if source != parent:
                    continue
                left, right = max(begin, start), min(end, start + len(text))
                if left < right and evidence[left-begin:right-begin] != text[left-start:right-start]:
                    raise ValueError(f"source {source} disagrees with the annotated text at [{left}, {right})")
                if start <= begin and end <= start + len(text):
                    covered.append(chunk_id(chunk))
            sources.update(covered or [chunk_id(gold)])
        groups[answer] = [[source] for source in sorted(sources)]
    return groups


def convert(rows):
    cases = []
    paired = {}
    for number, row in rows:
        try:
            if any(key in row for key in ("support_ids", "support_sets", "answer_support_sets")):
                raise ValueError("answer_spans already defines the supporting sources")
            declared = row["answer_spans"]
            if not isinstance(declared, dict):
                raise ValueError("answer_spans must map answers to evidence quotes")
            annotations = {}
            for answer, records in declared.items():
                if not isinstance(records, list) or not records:
                    raise ValueError("provide at least one evidence quote for each answer")
                spans = [interval(record) for record in records]
                if len(set(spans)) != len(spans):
                    raise ValueError("duplicate evidence quote")
                annotations[answer] = frozenset(spans)
            if not isinstance(row["passages"], list):
                raise ValueError("passages must be a ranked list")
            chunks = [interval(record) for record in row["passages"]]
            case = {k: v for k, v in row.items() if k not in ("passages", "answer_spans")}
            case["passages"] = [{"id": chunk_id(chunk), "text": chunk[2]} for chunk in chunks]
            if annotations:
                case["answer_support_sets"] = resolve_support(annotations, chunks)
            else:
                case["support_ids"] = []
                case.setdefault("answers", [])
            cases.append(case)
            if "sufficiency_pair_id" in case:
                paired.setdefault(case["sufficiency_pair_id"], []).append((case, annotations, chunks))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"line {number}: {exc}") from exc
    for key, pair in paired.items():
        if len(pair) != 2 or pair[0][1] != pair[1][1]:
            raise ValueError(f"sufficiency pair {key} needs two cases with identical evidence annotations")
        (_, annotations, left), (_, _, right) = pair
        if not annotations:
            raise ValueError(f"sufficiency pair {key} requires an annotated answer")
        support = resolve_support(annotations, left + right)
        for case, _, _ in pair:
            case["answer_support_sets"] = support
    return cases


def prepare(source, output):
    if output.exists() and source.samefile(output):
        raise ValueError("input and output must be separate files")

    def rows():
        with source.open(encoding="utf-8-sig") as stream:
            for number, line in enumerate(stream, 1):
                if line.strip():
                    try:
                        yield number, json.loads(line, object_pairs_hook=_unique_keys)
                    except ValueError as exc:
                        raise ValueError(f"line {number}: {exc}") from exc
    cases = convert(rows())
    output.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=output.parent, delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            for case in cases:
                stream.write(json.dumps(case, ensure_ascii=False, separators=(",", ":")) + "\n")
        read_cases(temporary)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ranked_spans", type=Path)
    parser.add_argument("evaluation_cases", type=Path)
    args = parser.parse_args()
    prepare(args.ranked_spans, args.evaluation_cases)
