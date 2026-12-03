"""Convert source offsets and evidence quotes into MiniMind retrieval evaluation cases."""
import argparse
from itertools import groupby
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


def read_annotations(row):
    if ("answer_spans" in row) == ("answer_span_sets" in row):
        raise ValueError("provide exactly one of answer_spans or answer_span_sets")
    grouped = "answer_span_sets" in row
    field = "answer_span_sets" if grouped else "answer_spans"
    if not isinstance(row[field], dict):
        raise ValueError(f"{field} must map answers to evidence quotes")
    annotations = {}
    for answer, alternatives in row[field].items():
        if not isinstance(alternatives, list) or not alternatives:
            raise ValueError("provide at least one evidence quote for each answer")
        groups = set()
        evidence_sets = alternatives if grouped else ([record] for record in alternatives)
        for records in evidence_sets:
            if not isinstance(records, list) or not records:
                raise ValueError("an evidence set must be a nonempty list of quotes")
            group = frozenset(interval(record) for record in records)
            if len(group) != len(records) or group in groups:
                raise ValueError("duplicate evidence quote or evidence set")
            groups.add(group)
        annotations[answer] = groups
    return annotations


def covering_sources(gold, passages):
    parent, begin, evidence = gold
    end = begin + len(evidence)
    covered = set()
    for chunk in passages:
        source, start, text = chunk
        if source != parent:
            continue
        left, right = max(begin, start), min(end, start + len(text))
        if left < right and evidence[left-begin:right-begin] != text[left-start:right-start]:
            raise ValueError(f"source {source} disagrees with the annotated text at [{left}, {right})")
        if start <= begin and end <= start + len(text):
            covered.add(chunk_id(chunk))
    return covered or {chunk_id(gold)}


def minimal_sets(options):
    kept = []
    for _, group in groupby(sorted(options, key=len), key=len):
        minimal = [option for option in group if not any(smaller < option for smaller in kept)]
        kept.extend(minimal)
    return kept


def resolve_support(annotations, passages):
    quotes = {quote for groups in annotations.values() for group in groups for quote in group}
    coverage = {quote: covering_sources(quote, passages) for quote in quotes}
    resolved = {}
    for answer, alternatives in annotations.items():
        options = set()
        for group in alternatives:
            citations = [frozenset()]
            for quote in sorted(group):
                candidates = {cited | {source} for cited in citations for source in coverage[quote]}
                citations = minimal_sets(candidates)
            options.update(citations)
        resolved[answer] = sorted((sorted(sources) for sources in minimal_sets(options)), key=lambda s: (len(s), s))
    return resolved


def convert(rows):
    cases = []
    paired = {}
    for number, row in rows:
        try:
            if any(key in row for key in ("support_ids", "support_sets", "answer_support_sets")):
                raise ValueError("evidence annotations already define the supporting sources")
            annotations = read_annotations(row)
            if not isinstance(row["passages"], list):
                raise ValueError("passages must be a ranked list")
            chunks = [interval(record) for record in row["passages"]]
            case = {k: v for k, v in row.items() if k not in ("passages", "answer_spans", "answer_span_sets")}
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

    def rows(stream):
        for number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    parsed = json.loads(line, object_pairs_hook=_unique_keys)
                except ValueError as exc:
                    raise ValueError(f"line {number}: {exc}") from exc
                yield number, parsed

    with source.open(encoding="utf-8-sig") as stream:
        cases = convert(rows(stream))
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
