import json
import tempfile
from pathlib import Path
import unittest

from scripts.eval_retrieval import evaluate, read_cases
from scripts.prepare_retrieval_sft import export_sft, load_length_counter


class RetrievalTrainingTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.source = Path(folder.name) / "ranked.jsonl"
        self.output = Path(folder.name) / "train.jsonl"

    def write(self, *rows):
        self.source.write_bytes(
            b"".join((json.dumps(row, ensure_ascii=False) + "\n").encode() for row in rows)
        )

    def entries(self):
        return [json.loads(row)["conversations"] for row in self.output.read_bytes().splitlines()]

    def test_targets_follow_visible_answer_and_group_across_orders(self):
        self.write(
            {
                "id": "q",
                "question": "哪条河？",
                "answers": ["牡丹江", "乌苏里江"],
                "answer_support_sets": {"牡丹江": [["outside"]], "乌苏里江": [["q1", "q3"], ["q2"], ["q3"]]},
                "passages": [
                    {"id": "q1", "text": "记录一"},
                    {"id": "q2", "text": "记录二"},
                    {"id": "q3", "text": "记录三"},
                ],
            }
        )
        report = export_sft(self.source, self.output, top_k=3, order="both")
        self.assertEqual(report, {"written": 2, "answered": 1, "abstained": 0, "skipped": 0})
        turns = self.entries()
        self.assertTrue(
            all(json.loads(item[-1]["content"]) == {"sources": ["B"], "answer": "乌苏里江"} for item in turns)
        )
        replies = {item[-2]["content"]: item[-1]["content"] for item in turns}
        (case,) = read_cases(self.source)[0]

        def respond(messages):
            raw = replies.get(messages[-1]["content"], '{"sources":[],"answer":"资料不足"}')
            return {"answer": raw, "finish": "eos", "prompt": messages}

        runs = evaluate([case], 3, respond, local_labels=True)["cases"][0]["runs"]
        self.assertTrue(
            runs["ranked"]["answer_and_sources_exact"] and runs["reversed"]["answer_and_sources_exact"]
        )
        self.assertTrue(runs["without_support"]["empty_source_abstention"])
        self.assertEqual(turns[0][:-1], runs["ranked"]["prompt"])
        self.assertEqual(turns[1][:-1], runs["reversed"]["prompt"])

    def test_missing_annotation_and_explicit_unanswerable_have_distinct_defaults(self):
        a = {
            "id": "missing",
            "question": "甲？",
            "answers": ["一"],
            "support_ids": ["outside"],
            "passages": [{"id": "b", "text": "另一个对象"}],
        }
        b = {
            "id": "no",
            "question": "乙？",
            "answers": [],
            "support_ids": [],
            "passages": [],
            "abstain": "不知道",
        }
        self.write(a, b)
        self.assertEqual(
            export_sft(self.source, self.output, order="both"),
            {"written": 1, "answered": 0, "abstained": 1, "skipped": 1},
        )
        self.assertEqual(json.loads(self.entries()[0][-1]["content"]), {"sources": [], "answer": "不知道"})
        self.assertEqual(export_sft(self.source, self.output, missing="abstain")["written"], 2)
        self.assertEqual(json.loads(self.entries()[0][-1]["content"]), {"sources": [], "answer": "资料不足"})

    def test_multi_source_answer_needs_all_sources_inside_top_k(self):
        self.write(
            {
                "id": "q",
                "question": "值？",
                "answers": ["甲"],
                "support_sets": [["r26", "r0"]],
                "passages": [{"id": f"r{i}", "text": f"第{i}条"} for i in range(27)],
            }
        )
        export_sft(self.source, self.output, top_k=27, order="reversed")
        (turns,) = self.entries()
        self.assertEqual(json.loads(turns[-1]["content"]), {"sources": ["A", "AA"], "answer": "甲"})
        self.assertIn("[AA] 第26条\n[Z] 第25条", turns[-2]["content"])
        original = self.output.read_bytes()
        with self.assertRaisesRegex(ValueError, "no training examples"):
            export_sft(self.source, self.output, top_k=26)
        self.assertEqual(self.output.read_bytes(), original)

    def test_errors_preserve_input_and_previous_export(self):
        row = {"id": "q", "question": "问", "support_ids": [], "answers": [], "passages": []}
        self.write(row)
        for kwargs in (dict(top_k=0), dict(missing="x"), dict(order="x")):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                export_sft(self.source, self.output, **kwargs)
        with self.assertRaisesRegex(ValueError, "separate"):
            export_sft(self.source, self.source)
        self.write(row, row)
        self.output.write_text("previous", encoding="utf8")
        with self.assertRaises(ValueError):
            export_sft(self.source, self.output)
        self.assertEqual(self.output.read_text(encoding="utf8"), "previous")

    def test_complete_assistant_target_fits_the_native_dataset(self):
        import datasets
        from dataset.lm_dataset import SFTDataset, post_processing_chat
        from transformers import AutoTokenizer
        from unittest.mock import patch

        model = Path(__file__).resolve().parents[1] / "model"
        self.write(
            {
                "id": "budget",
                "question": "东馆？",
                "answers": ["四号"],
                "support_ids": ["r"],
                "passages": [{"id": "r", "text": "东馆是四号。"}],
            }
        )
        export_sft(self.source, self.output)
        (turns,) = self.entries()
        width = load_length_counter(model)(turns)
        export_sft(self.source, self.output, max_seq_len=width, tokenizer_path=model)
        original = self.output.read_bytes()
        with self.assertRaisesRegex(ValueError, rf"budget needs {width} training tokens"):
            export_sft(self.source, self.output, max_seq_len=width - 1, tokenizer_path=model)
        self.assertEqual(self.output.read_bytes(), original)
        tok = AutoTokenizer.from_pretrained(str(model), local_files_only=True)
        ds = SFTDataset(str(self.output), tok, max_length=width)
        for remove in (False, True):
            with patch(
                "dataset.lm_dataset.post_processing_chat",
                side_effect=lambda s: post_processing_chat(s, remove_empty_think=remove),
            ):
                inputs, labels = ds[0]
            tokens = labels[labels != -100].tolist()
            self.assertEqual(tokens[-len(ds.eos_id) :], ds.eos_id)
            self.assertIn(turns[-1]["content"], tok.decode(tokens))
