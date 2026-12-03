import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.eval_retrieval import evaluate, read_cases
from scripts.prepare_retrieval_spans import prepare


def span(start, text, source="文献/1"):
    return {"source_id": source, "start": start, "text": text}


def write_rows(path, rows):
    path.write_bytes(b"".join((json.dumps(row, ensure_ascii=False) + "\n").encode() for row in rows))


def reply(answer, sources):
    return {"answer": json.dumps({"answer": answer, "sources": sources}, ensure_ascii=False), "finish": "eos"}


class RetrievalSpanTests(unittest.TestCase):
    def convert(self, *rows):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "ranked.jsonl"
            output = Path(directory) / "cases.jsonl"
            write_rows(source, rows)
            prepare(source, output)
            for raw in output.read_text(encoding="utf-8").splitlines():
                self.assertTrue({"answer_spans", "answer_span_sets"}.isdisjoint(json.loads(raw)))
            return read_cases(output)[0]

    def test_repeated_value_in_one_document_needs_annotated_occurrence(self):
        # The west and east counters have the same value. Only the east record answers the question.
        row = {"id": "east", "question": "东馆的柜号？", "answer_spans": {"四号": [span(9, "东馆四号")]},
               "passages": [span(0, "西馆四号")]}
        case, = self.convert(row)
        answer = lambda _: reply("四号", ["A"])
        scored = evaluate([case], 1, answer, local_labels=True)
        ranked = scored["cases"][0]["runs"]["ranked"]
        self.assertTrue(ranked["exact_answer"])
        self.assertFalse(ranked["answer_and_sources_exact"])
        self.assertEqual(scored["summary"]["retrieval"]["complete_cases"], 0)
        self.assertEqual(scored["cases"][0]["runs"]["without_support"]["source_ids"], ranked["source_ids"])

    def test_joint_quotes_need_both_documents_in_evaluation_and_training(self):
        from scripts.prepare_retrieval_sft import training_target

        link = span(4, "东馆用蓝表", "索引")
        value = span(8, "蓝表柜号四", "登记")
        base = {"question": "东馆的柜号？", "answer_span_sets": {"四": [[link, value]]},
                "sufficiency_pair_id": "east"}
        full, partial = self.convert(dict(base, id="both", passages=[link, value]),
                                     dict(base, id="value-only", passages=[span(20, "西馆用绿表", "索引"), value]))
        for case, expected in ((full, {"sources": ["A", "B"], "answer": "四"}),
                               (partial, {"sources": [], "answer": full["abstain"]})):
            ranks = {p["id"]: i for i, p in enumerate(case["passages"], 1)}
            self.assertEqual(training_target(case, ranks), expected)
        data = evaluate([full, partial], 2, lambda _: reply("四", ["B"]), local_labels=True)
        self.assertEqual(data["summary"]["retrieval"]["complete_cases"], 1)
        self.assertFalse(any(row["runs"]["ranked"]["answer_and_sources_exact"] for row in data["cases"]))

    def test_one_chunk_can_supply_two_quotes_and_separate_chunks_can_also_supply_them(self):
        left, right = span(0, "甲乙"), span(2, "丙丁")
        whole = span(0, "甲乙丙丁")
        row = {"id": "q", "question": "哪一项？", "answer_span_sets": {"乙": [[right, left]]},
               "passages": [whole, left, right]}
        case, = self.convert(row)
        a, b, c = [p["id"] for p in case["passages"]]
        self.assertEqual(case["answer_support_sets"]["乙"], [[a], sorted([b, c])])

    def test_alternative_joint_explanations_and_other_answers_stay_distinct(self):
        a, b, c, d = [span(0, t, t) for t in "甲乙丙丁"]
        row = {"id": "q", "question": "哪一项？", "passages": [a, b, c, d],
               "answer_span_sets": {"一": [[a, b], [c]], "二": [[a, d]]}}
        case, = self.convert(row)
        ids = [p["id"] for p in case["passages"]]
        self.assertEqual(case["answer_support_sets"]["一"], [[ids[2]], sorted(ids[:2])])
        self.assertEqual(case["answer_support_sets"]["二"], [sorted([ids[0], ids[3]])])
        scored = evaluate([case], 4, lambda _: reply("二", ["A", "B"]), local_labels=True)
        self.assertFalse(scored["cases"][0]["runs"]["ranked"]["answer_and_sources_exact"])

    def test_invalid_groups_preserve_the_existing_output(self):
        a, b = span(0, "甲"), span(1, "乙")
        base = {"id": "q", "question": "哪一项？", "passages": [a, b]}
        with TemporaryDirectory() as directory:
            source, output = (Path(directory) / k for k in ("in", "out"))
            output.write_bytes(b"old")
            for spec in ({"answer_span_sets": {"一": [[]]}}, {"answer_span_sets": {"一": [[a, a]]}},
                         {"answer_span_sets": {"一": [[a, b], [b, a]]}},
                         {"answer_span_sets": {}, "answer_spans": {}}, {"answer_span_sets": {"一": [a]}}):
                with self.subTest(spec=spec):
                    write_rows(source, [dict(base, **spec)])
                    with self.assertRaisesRegex(ValueError, "line 1"):
                        prepare(source, output)
                    self.assertEqual(output.read_bytes(), b"old")

    def test_alternate_overlapping_chunks_and_answer_specific_groups(self):
        row = {"id": "r", "question": "哪个馆？",
               "answer_spans": {"东馆": [span(2, "东馆")], "西馆": [span(6, "西馆")]},
               "passages": [span(0, "甲乙东馆丙"), span(1, "乙东馆丙丁"), span(5, "丁西馆")]}
        case, = self.convert(row)
        for answer, label, expected in (("东馆", "A", True), ("东馆", "B", True), ("东馆", "C", False), ("西馆", "C", True)):
            with self.subTest(answer=answer, label=label):
                data = evaluate([case], 3, lambda _: reply(answer, [label]), local_labels=True)
                self.assertEqual(data["cases"][0]["runs"]["ranked"]["answer_and_sources_exact"], expected)
                self.assertEqual(data["cases"][0]["runs"]["reversed"]["answer_and_sources_exact"], expected)

    def test_sufficiency_pair_preserves_the_same_labels_across_clipping(self):
        base = {"question": "哪个馆？", "sufficiency_pair_id": "pair", "answer_spans": {"西馆": [span(6, "西馆")]}}
        yes = dict(base, id="kept", passages=[span(4, "丙丁西馆")])
        no = dict(base, id="cut", passages=[span(0, "甲乙")])
        cases = self.convert(yes, no)
        self.assertEqual(cases[0]["answer_support_sets"], cases[1]["answer_support_sets"])
        def respond(messages):
            if "丙丁西馆" in messages[-1]["content"]:
                return reply("西馆", ["A"])
            return reply("资料不足", [])
        results = evaluate(cases, 1, respond, local_labels=True)["summary"]["sufficiency_pairs"]
        self.assertEqual(results["eligible_pairs"], 1)
        self.assertEqual(results["by_passage_count"][1]["grounded_answer_and_empty_refusal"], 1)

    def test_offsets_count_unicode_characters_and_keep_parent_ids_distinct(self):
        row = {"id": "emoji", "question": "哪一个？", "answer_spans": {"乙": [span(3, "乙", "书@1/页")]},
               "passages": [span(0, " 𠀀甲乙 ", "书@1/页"), span(0, " 𠀀甲乙 ", "书%401/页")]}
        case, = self.convert(row)
        ids = [p["id"] for p in case["passages"]]
        self.assertNotEqual(ids[0], ids[1])
        self.assertTrue(ids[0].endswith("@1-4"))
        self.assertEqual(case["answer_support_sets"], {"乙": [[ids[0]]]})

    def test_answerable_and_unanswerable_rows_in_a_bom_export(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "input.jsonl"
            output = Path(directory) / "cases.jsonl"
            kept = {"id": "east", "question": "东馆的柜号？", "passages": [span(0, "东馆四号")],
                    "answer_spans": {"四号": [span(0, "东馆四号")]}}
            empty = {"id": "unanswerable", "question": "开放日期？", "passages": [span(0, "东馆四号")], "answer_spans": {}}
            write_rows(source, [kept, empty])
            source.write_bytes(b"\xef\xbb\xbf" + source.read_bytes())
            prepare(source, output)
            cases, _ = read_cases(output)
            self.assertEqual(cases[1]["support_ids"], [])
            self.assertEqual(cases[1]["answers"], [])
            data = evaluate(cases, 1, lambda _: reply("资料不足", []), local_labels=True)
            self.assertEqual(data["summary"]["unanswerable"], {"cases":1, "ranked_abstained":1})
            self.assertEqual(data["summary"]["retrieval"]["complete_cases"], 1)

    def test_overlapping_mismatches_and_malformed_offsets_leave_output_intact(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "in"
            output = Path(directory) / "out"
            output.write_bytes(b"prior result")
            row = {"id": "bad", "question": "哪？", "answer_spans": {"原文": [span(1, "原文")]}}
            for bad, message in ((span(1, "改字"), "disagrees"), (span(True, "原文"), "nonnegative"),
                                 (span(-1, "原文"), "nonnegative")):
                with self.subTest(bad=bad):
                    write_rows(source, [dict(row, passages=[bad])])
                    with self.assertRaisesRegex(ValueError, message):
                        prepare(source, output)
                    self.assertEqual(output.read_bytes(), b"prior result")
            with self.assertRaisesRegex(ValueError, "separate"):
                prepare(source, source)
            write_rows(source, [dict(row, passages=[span(1, "原文"), span(1, "原文")])])
            with self.assertRaisesRegex(ValueError, "duplicate passage ID"):
                prepare(source, output)
            self.assertEqual({p.name for p in Path(directory).iterdir()}, {"in", "out"})
