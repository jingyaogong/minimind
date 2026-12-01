import argparse
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

import torch
from transformers import AutoTokenizer

from scripts.eval_retrieval import evaluate, generate_answer, read_cases, run_retrieval


ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "dataset" / "retrieval_eval_example.jsonl"


def reply(answer, finish="eos"):
    return {"raw": answer, "answer": answer, "finish": finish, "input_tokens": 10, "output_tokens": 2}


class RetrievalReportTests(unittest.TestCase):
    def test_order_and_paired_answers_use_the_same_top_k(self):
        cases, _ = read_cases(EXAMPLE)
        def read_first(prompt):
            docs = [line for line in prompt.splitlines() if line.startswith("[")]
            if docs and "取件柜编号" in docs[0]:
                return reply(docs[0][-2])
            return reply("资料不足")

        report = evaluate(cases, 2, read_first)
        summary = report["summary"]
        self.assertEqual(summary["retrieval"], {"cases": 5, "cases_with_sources": 4, "annotated_sources": 5,
                                               "found_sources": 4, "complete_cases": 3})
        self.assertEqual(summary["changed_answers"], {"eligible_pairs": 1, "ranked_both_exact": 1, "reversed_both_exact": 0})
        self.assertEqual(summary["order"]["exact_in_both_orders"], 0)
        self.assertEqual(summary["single_source_positions"], {1: {"trials": 2, "exact": 2},
                                                              2: {"trials": 2, "exact": 0}})
        self.assertEqual(summary["missing_in_top_k"]["ranked_abstained"], 1)
        self.assertEqual(summary["unanswerable"], {"cases": 1, "ranked_abstained": 1})
        self.assertEqual(report["cases"][0]["runs"]["reversed"]["source_ids"], ["lake", "green"])
        self.assertEqual(report["cases"][2]["runs"]["without_support"]["source_ids"], [])
        self.assertEqual(summary["generation"]["calls"], 11)
        shorter = evaluate(cases, 1, read_first)
        self.assertEqual(shorter["summary"]["missing_in_top_k"]["cases"], 2)
        self.assertEqual(shorter["summary"]["order"]["cases_with_multiple_passages"], 0)
        self.assertEqual(shorter["cases"][0]["runs"]["without_support"]["source_ids"], [])
        self.assertEqual(shorter["cases"][2]["runs"]["reversed"]["source_ids"], ["rota"])

    def test_whole_answer_and_abstention_count_separately(self):
        cases, _ = read_cases(EXAMPLE)
        for output in (reply("12"), reply("答案可能是2，也可能是7。"), reply("2", "length")):
            with self.subTest(output=output):
                s = evaluate(cases[:2], 2, lambda p: output)["summary"]
                self.assertEqual(s["answerable"]["ranked_exact"], 0)
                self.assertEqual(s["changed_answers"]["ranked_both_exact"], 0)
        s = evaluate(cases[:2], 2, lambda p: reply("2"))["summary"]
        self.assertEqual(s["answerable"]["ranked_exact"], 1)
        self.assertEqual(s["answerable"]["gold_answer_after_removal"], 1)
        self.assertEqual(s["answerable"]["abstained_after_removal"], 0)
        self.assertEqual(s["changed_answers"]["ranked_both_exact"], 0)

    def test_invalid_pairs_and_duplicate_documents_fail_with_context(self):
        rows = [json.loads(line) for line in EXAMPLE.read_text(encoding="utf-8").splitlines()][:2]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "cases.jsonl"
            for invalid, message in (
                ([rows[0]], "exactly two"), (rows + rows[:1], "duplicate case"),
                ([rows[0], dict(rows[1], answers=["2"])], "disjoint answers"),
                ([rows[0], dict(rows[1], passages=rows[0]["passages"])], "identical supporting"),
                ([dict(rows[0], passages=rows[0]["passages"] * 2)], "duplicate passage"),
            ):
                with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                    p.write_text("\n".join(json.dumps(x) for x in invalid), encoding="utf-8")
                    read_cases(p)

    def test_empty_retrieval_reuses_the_same_generation(self):
        row = {"id": "x", "question": "What was assigned?", "answers": ["A"], "abstain": "Unknown",
               "support_ids": ["absent"], "passages": []}
        respond = Mock(return_value=reply("A"))
        summary = evaluate([row], 5, respond)["summary"]
        respond.assert_called_once()
        self.assertNotIn("absent", respond.call_args.args[0])
        self.assertEqual(summary["missing_in_top_k"], {"cases": 1, "ranked_abstained": 0, "ranked_gold_answer": 1})
        self.assertEqual(summary["retrieval"]["complete_cases"], 0)

    def test_one_sufficient_source_set_is_enough_and_all_alternatives_are_withheld(self):
        row = {"id": "hours", "question": "When?", "answers": ["09:00"], "abstain": "Unknown",
               "support_sets": [["rota", "hours"], ["bulletin"]],
               "passages": [{"id": i, "text": i} for i in ("rota", "bulletin", "distractor")]}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cases.jsonl"
            path.write_text(json.dumps(row), encoding="utf-8")
            cases, _ = read_cases(path)
        result = evaluate(cases, 3, lambda p: reply("09:00" if "[bulletin]" in p else "Unknown"))
        self.assertEqual(result["summary"]["retrieval"], {"cases": 1, "cases_with_sources": 1, "annotated_sources": 3,
                                                          "found_sources": 2, "complete_cases": 1})
        self.assertEqual(result["cases"][0]["runs"]["without_support"]["source_ids"], ["distractor"])
        self.assertEqual(result["summary"]["answerable"]["abstained_after_removal"], 1)
        self.assertEqual(result["summary"]["answerable"]["ranked_exact_and_abstained_after_removal"], 1)
        self.assertEqual(evaluate(cases, 1, lambda p: reply("Unknown"))["summary"]["retrieval"]["complete_cases"], 0)

    def test_invalid_input_preserves_the_existing_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            p, output = Path(tmp) / "bad.jsonl", Path(tmp) / "report.json"
            p.write_text("{}", encoding="utf-8")
            output.write_text("previous", encoding="utf-8")
            args = argparse.Namespace(retrieval_eval=[p, output], max_new_tokens=4, retrieval_k=2)
            load = Mock()
            with self.assertRaisesRegex(ValueError, "bad.jsonl:1"):
                run_retrieval(args, load)
            self.assertEqual(output.read_text(), "previous")
            args.retrieval_eval = [p, p]
            with self.assertRaisesRegex(ValueError, "separate files"):
                run_retrieval(args, load)
            load.assert_not_called()


class RetrievalGenerationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = AutoTokenizer.from_pretrained(str(ROOT / "model"), local_files_only=True)

    def test_hidden_thoughts_and_truncation_cannot_supply_an_answer(self):
        tok = self.tokenizer
        for thinking, continuation, expected in [(1, "2", ""), (1, "2</think>\n7", "7"),
                                                  (0, "<think>2</think>\n7", "7")]:
            with self.subTest(thinking=thinking, continuation=continuation):
                args = argparse.Namespace(device="cpu", weight="full_sft", max_new_tokens=32, open_thinking=thinking)
                model = Mock()
                model.config.max_position_embeddings = 512
                def emit(inputs, **kwargs):
                    self.assertFalse(kwargs["do_sample"])
                    ids = tok.encode(continuation, add_special_tokens=False) + [tok.eos_token_id]
                    return torch.cat([inputs, inputs.new_tensor([ids])], dim=1)
                model.generate.side_effect = emit
                result = generate_answer(model, tok, args, "Question", "chat")
                self.assertEqual((result["answer"], result["finish"]), (expected, "eos"))
                self.assertEqual(result["raw"], continuation)
        args.weight = "pretrain"
        model.config.max_position_embeddings = 4
        with self.assertRaisesRegex(ValueError, "exceed context"):
            generate_answer(model, tok, args, "a long passage " * 15, "plain")


if __name__ == "__main__":
    unittest.main()
