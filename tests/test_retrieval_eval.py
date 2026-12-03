import argparse
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import torch
from transformers import AutoTokenizer

from scripts.eval_retrieval import evaluate, generate_answer, read_cases, run_retrieval, score_changed_answers, score_continuations


ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "dataset" / "retrieval_eval_example.jsonl"


def reply(answer, finish="eos"):
    return {"raw": answer, "answer": answer, "finish": finish, "input_tokens": 10, "output_tokens": 2}


class RetrievalReportTests(unittest.TestCase):
    def test_order_and_paired_answers_use_the_same_top_k(self):
        cases, _ = read_cases(EXAMPLE)
        def read_first(messages):
            docs = [line for line in messages[-1]["content"].splitlines() if line.startswith("[")]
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
        self.assertNotIn("absent", respond.call_args.args[0][-1]["content"])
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
        result = evaluate(cases, 3, lambda m: reply("09:00" if "[bulletin]" in m[-1]["content"] else "Unknown"))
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
            args = argparse.Namespace(retrieval_eval=[p, output], retrieval_instruction=None, max_new_tokens=4, retrieval_k=2)
            load = Mock()
            with self.assertRaisesRegex(ValueError, "bad.jsonl:1"):
                run_retrieval(args, load)
            self.assertEqual(output.read_text(), "previous")
            args.retrieval_eval = [p, p]
            with self.assertRaisesRegex(ValueError, "separate files"):
                run_retrieval(args, load)
            args.retrieval_eval, args.retrieval_instruction = [p, output], output
            with self.assertRaisesRegex(ValueError, "separate files"):
                run_retrieval(args, load)
            load.assert_not_called()

    def test_candidate_preferences_require_a_switch_in_both_worlds(self):
        rows, _ = read_cases(EXAMPLE)
        def prose(messages):
            return dict(reply("A longer answer."), prompt=messages[-1]["content"])
        report = evaluate(rows, 2, prose)
        def prefers_first_document(prompt, candidates):
            first = next(s for s in prompt.splitlines() if s.startswith("["))
            return {"scores": [{"log_probability": -1 if x in first else -3} for x in candidates]}
        score_changed_answers(report, prefers_first_document)
        self.assertEqual(report["summary"]["changed_answers"]["ranked_both_exact"], 0)
        self.assertEqual(report["summary"]["candidate_preferences"],
                         {"ranked": {"scored_pairs": 1, "both_preferred": 1}, "reversed": {"scored_pairs": 1, "both_preferred": 0}})
        score_changed_answers(report, lambda p, c: {"scores": [{"log_probability": -1}, {"log_probability": -1}]})
        self.assertEqual(report["summary"]["candidate_preferences"]["ranked"]["both_preferred"], 0)
        score_changed_answers(report, lambda p, c: {"skipped": "no distinct encoding"})
        self.assertEqual(report["summary"]["candidate_preferences"]["ranked"]["scored_pairs"], 0)

    def test_disjoint_pairs_passing_each_order_do_not_pass_the_paired_check(self):
        original = read_cases(EXAMPLE)[0][:2]
        swapped = [dict(r, id=r["id"] + "-swap", pair_id="swap", passages=r["passages"][::-1]) for r in original]
        def answer(messages):
            prompt = messages[-1]["content"]
            first = next((line for line in prompt.splitlines() if line.startswith("[")), "")
            return dict(reply(first[-2:-1]), prompt=prompt)
        def score(prompt, candidates):
            first = next(line for line in prompt.splitlines() if line.startswith("["))
            return {"scores": [{"log_probability": -1 if x in first else -3} for x in candidates]}
        report = evaluate(original + swapped, 2, answer)
        score_changed_answers(report, score)
        summary = report["summary"]
        self.assertEqual([summary["candidate_preferences"][order]["both_preferred"] for order in ("ranked","reversed")], [1,1])
        self.assertEqual(summary["paired_orders"], {"eligible_pairs":2, "generated_exact":0, "scored_pairs":2,
                                                   "preferred":0, "positive_log_odds_shift":0})
        self.assertEqual(report["candidate_scores"][0]["log_odds_shift"], {"ranked":4, "reversed":-4})

    def test_evidence_shift_with_a_fixed_favourite_and_skipped_or_identical_orders(self):
        rows = read_cases(EXAMPLE)[0][:2]
        def answer(messages):
            prompt = messages[-1]["content"]
            target = next((line for line in prompt.splitlines() if line.startswith("[green]")), "")
            return dict(reply(target[-2:-1]), prompt=prompt)
        def biased(prompt, candidates):
            target = next(line for line in prompt.splitlines() if line.startswith("[green]"))
            return {"scores": [{"log_probability": -1}, {"log_probability": -4 if candidates[0] in target else -2}]}
        report = evaluate(rows, 2, answer)
        score_changed_answers(report, biased)
        self.assertEqual(report["summary"]["paired_orders"], {"eligible_pairs":1, "generated_exact":1, "scored_pairs":1,
                                                             "preferred":0, "positive_log_odds_shift":1})
        self.assertEqual(report["candidate_scores"][0]["log_odds_shift"], {"ranked":2, "reversed":2})
        def rank_only(prompt, candidates):
            return biased(prompt,candidates) if prompt.index("[green]") < prompt.index("[lake]") else {"skipped":"context"}
        score_changed_answers(report, rank_only)
        self.assertEqual(report["summary"]["paired_orders"]["scored_pairs"], 0)
        self.assertEqual(report["summary"]["paired_orders"]["generated_exact"], 1)
        self.assertEqual(set(report["candidate_scores"][0]["log_odds_shift"]), {"ranked"})
        short = evaluate(rows, 1, answer)
        score_changed_answers(short, biased)
        self.assertEqual(short["summary"]["paired_orders"]["eligible_pairs"], 0)
        self.assertEqual(short["summary"]["candidate_preferences"]["ranked"]["scored_pairs"], 1)


    def query_fixture(self):
        first, second = read_cases(EXAMPLE)[0][:2]
        rows = []
        for i, (case, other) in enumerate(((first, second), (second, first))):
            rows.append(dict(case, query_pair_id=f"world-{i}"))
            rows.append(dict(case, id=f"lake-{i}", pair_id="lake",
                             query_pair_id=f"world-{i}", question="镜湖馆的取件柜编号是多少？",
                             answers=[other["answers"][0]], support_ids=["lake"]))
        return rows

    def test_two_axes_reuse_scores_and_require_both_questions_in_both_orders(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "cases.jsonl"
            path.write_text("\n".join(json.dumps(row) for row in self.query_fixture()), encoding="utf8")
            cases, _ = read_cases(path)

        def lookup(prompt):
            source = "[lake]" if "问题：镜湖馆" in prompt else "[green]"
            return next((line[-2] for line in prompt.splitlines() if line.startswith(source)), "资料不足")

        def generate(messages):
            prompt = messages[-1]["content"]
            return dict(reply(lookup(prompt)), prompt=prompt)

        def probabilities(prompt, candidates):
            return {"scores": [{"log_probability": -1 if c == lookup(prompt) else -5} for c in candidates]}

        report = evaluate(cases, 2, generate)
        scorer = Mock(side_effect=probabilities)
        score_changed_answers(report, scorer)
        self.assertEqual(scorer.call_count, 8)
        all_correct = {"eligible_pairs": 2, "generated_exact": 2, "scored_pairs": 2,
                       "preferred": 2, "positive_log_odds_shift": 2}
        self.assertEqual(report["summary"]["paired_orders"], all_correct)
        self.assertEqual(report["summary"]["changed_queries"]["paired_orders"], all_correct)
        self.assertEqual([p["query_pair_id"] for p in report["query_candidate_scores"]], ["world-0", "world-1"])
        for pair in report["query_candidate_scores"]:
            self.assertEqual(pair["log_odds_shift"], {"ranked": 8, "reversed": 8})

        def ignores_question(prompt, candidates):
            value = next(line[-2] for line in prompt.splitlines() if line.startswith("[green]"))
            return {"scores": [{"log_probability": -1 if c == value else -5} for c in candidates]}
        score_changed_answers(report, ignores_question)
        measured = report["summary"]["changed_queries"]["paired_orders"]
        self.assertEqual((measured["preferred"], measured["positive_log_odds_shift"], measured["generated_exact"]), (0, 0, 2))
        self.assertEqual(report["summary"]["paired_orders"]["preferred"], 1)

        short = evaluate(cases, 1, generate)
        score_changed_answers(short, probabilities)
        self.assertEqual(short["summary"]["changed_queries"]["paired_orders"]["eligible_pairs"], 0)
        self.assertEqual(short["query_candidate_scores"], [])

    def test_repeated_query_answers_require_four_completed_outputs(self):
        rows = self.query_fixture()[:2]
        scorer = lambda p, c: {"skipped": "no score"}
        for answer, finish, expected in (("2", "eos", (1, 1, 0)), ("资料不足", "eos", (1, 0, 1)),
                                         ("", "eos", (1, 0, 0)), ("2", "length", (0, 0, 0))):
            with self.subTest(answer=answer, finish=finish):
                report = evaluate(rows, 2, lambda m: dict(reply(answer, finish), prompt=m[-1]["content"]))
                score_changed_answers(report, scorer)
                summary = report["summary"]["changed_queries"]
                self.assertEqual(summary["paired_orders"]["scored_pairs"], 0)
                self.assertEqual(summary["repeated_answers"], dict(zip(
                    ("completed_pairs", "same_nonabstaining_answer", "always_abstained"), expected)))
        def mixed(messages):
            prompt = messages[-1]["content"]
            truncated = "问题：镜湖馆" in prompt and "[lake]" in prompt and "[green]" in prompt and prompt.index("[lake]") < prompt.index("[green]")
            return dict(reply("2", "length" if truncated else "eos"), prompt=prompt)
        report = evaluate(rows, 2, mixed)
        score_changed_answers(report, scorer)
        self.assertEqual(report["summary"]["changed_queries"]["repeated_answers"]["completed_pairs"], 0)

    def test_query_pairs_reject_changed_evidence_and_overlapping_answers(self):
        one, two = self.query_fixture()[:2]
        one, two = ({k:v for k,v in row.items() if k != "pair_id"} for row in (one,two))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "invalid.jsonl"
            for other in (dict(two, passages=two["passages"][::-1]), dict(two, question=one["question"]),
                          dict(two, answers=one["answers"]), dict(two, abstain="unknown"),
                          dict(two, passages=[dict(two["passages"][0], text="更新的登记"), two["passages"][1]])):
                with self.subTest(other=other), self.assertRaisesRegex(ValueError, "query pair"):
                    path.write_text("\n".join(map(json.dumps, (one, other))), encoding="utf8")
                    read_cases(path)
            with self.assertRaisesRegex(ValueError, "exactly two"):
                path.write_text(json.dumps(one), encoding="utf8")
                read_cases(path)


    def test_local_citations_follow_the_record_through_reversal_and_withdrawal(self):
        case = {"id": "hours", "question": "When?", "answers": ["9"], "abstain": "Unknown",
                "support_sets": [["catalog/rota", "catalog/clock"], ["alternate"]],
                "passages": [{"id": "catalog/rota", "text": "rota"}, {"id": "catalog/clock", "text": "9"},
                             {"id": "catalog/other", "text": "other"}]}
        shown = []

        def respond(messages):
            lines = [s for s in messages[-1]["content"].splitlines() if s.startswith("[")]
            shown.append(lines)
            value = {"sources": ["B", "A"], "answer": "9"} if "[B] 9" in lines else {"sources": [], "answer": "Unknown"}
            return reply(json.dumps(value))

        report = evaluate([case], 3, respond, local_labels=True)
        row = report["cases"][0]
        self.assertEqual(row["citation_labels"], {"A": "catalog/rota", "B": "catalog/clock", "C": "catalog/other"})
        self.assertEqual(shown, [["[A] rota", "[B] 9", "[C] other"], ["[C] other", "[B] 9", "[A] rota"], ["[C] other"]])
        for order in ("ranked", "reversed"):
            run = row["runs"][order]
            self.assertEqual(run["cited_labels"], ["B", "A"])
            self.assertEqual(run["cited_source_ids"], ["catalog/clock", "catalog/rota"])
            self.assertEqual(json.loads(run["raw"])["sources"], ["B", "A"])
            self.assertTrue(run["answer_and_sources_exact"])
        self.assertTrue(row["runs"]["without_support"]["empty_source_abstention"])
        self.assertEqual(report["summary"]["generation"]["calls"], 3)

    def test_local_citations_reject_hidden_labels_even_when_the_external_id_matches(self):
        case = {"id": "collision", "question": "When?", "answers": ["9"], "abstain": "Unknown",
                "support_ids": ["secret"], "passages": [{"id": "B", "text": "other"}, {"id": "secret", "text": "9"}]}
        def respond(messages):
            present = "[B] 9" in messages[-1]["content"].splitlines()
            return reply(json.dumps({"sources": ["B", "secret"] if present else ["B"], "answer": "9" if present else "Unknown"}))

        runs = evaluate([case], 2, respond, local_labels=True)["cases"][0]["runs"]
        self.assertEqual(runs["ranked"]["cited_source_ids"], ["secret"])
        self.assertEqual(runs["ranked"]["unknown_source_ids"], ["secret"])
        self.assertTrue(runs["ranked"]["exact_answer"])
        self.assertFalse(runs["ranked"]["citations_exact"])
        missing = runs["without_support"]
        self.assertEqual(missing["source_ids"], ["B"])
        self.assertEqual(missing["cited_labels"], ["B"])
        self.assertEqual(missing["cited_source_ids"], [])
        self.assertEqual(missing["unknown_source_ids"], ["B"])
        self.assertTrue(missing["abstained"])
        self.assertFalse(missing["empty_source_abstention"])

    def test_local_labels_cover_more_than_26_sources_and_only_the_selected_top_k(self):
        case = {"id":"many", "question":"Which?", "answers":["27"], "abstain":"Unknown", "support_ids":["db/27"],
                "passages":[{"id":f"db/{n}", "text":str(n)} for n in range(1, 29)]}
        def respond(messages):
            return reply('{"sources":["AA"],"answer":"27"}')

        row = evaluate([case], 27, respond, local_labels=True)["cases"][0]
        self.assertEqual(len(row["citation_labels"]), 27)
        self.assertEqual(row["citation_labels"]["Z"], "db/26")
        self.assertEqual(row["citation_labels"]["AA"], "db/27")
        self.assertTrue(row["runs"]["reversed"]["answer_and_sources_exact"])
        self.assertEqual(row["runs"]["without_support"]["unknown_source_ids"], ["AA"])
        self.assertNotIn("db/28", row["citation_labels"].values())

    def test_citations_match_one_visible_sufficient_set_and_keep_value_separate(self):
        row = {"id":"rota", "question":"Which shift?", "answers":["晚班"], "abstain":"未提供",
               "support_sets":[["notice"],["team","hours"]], "passages":[{"id":i,"text":i} for i in ("hours","team","spare")]}
        def run(cited):
            def answer(messages):
                self.assertIn("sources", messages[0]["content"])
                self.assertIn("未提供", messages[0]["content"])
                text = json.dumps({"answer":"晚班","sources":cited}, ensure_ascii=False)
                return dict(reply(text), prompt=messages[-1]["content"])
            return evaluate([row], 3, answer, citations=True)
        good = run(["team","hours"])
        ranked = good["cases"][0]["runs"]["ranked"]
        self.assertEqual(ranked["answer"], "晚班")
        self.assertEqual(ranked["cited_source_ids"], ["team","hours"])
        self.assertTrue(ranked["answer_and_sources_exact"])
        self.assertIn("sources",ranked["raw"])
        self.assertEqual(good["summary"]["citations"]["without_support"]["cited_unseen_source"], 1)
        for ids,unknown in ((["notice"],["notice"]), (["hours"],[]), (["team","hours","spare"],[]), ([],[])):
            with self.subTest(ids=ids):
                partial = run(ids)
                got = partial["cases"][0]["runs"]["ranked"]
                self.assertTrue(got["exact_answer"])
                self.assertFalse(got["citations_exact"])
                self.assertEqual(got["unknown_source_ids"],unknown)
                self.assertEqual(partial["summary"]["citations"]["ranked"]["exact_answer_wrong_sources"],1)

    def test_structured_abstention_requires_valid_finished_json_and_empty_sources(self):
        row = {"id":"missing", "question":"Which shift?", "answers":["晚班"], "abstain":"资料不足",
               "support_ids":["rota"],"passages":[{"id":"other","text":"Other site"}]}
        for raw,finish,status,counts in (
            ('{"answer":"资料不足","sources":[]}', "eos", "valid", (1,1)),
            ('{"answer":"资料不足","sources":["other"]}', "eos", "valid", (1,0)),
            ('{"answer":"资料不足","sources":[]}', "length", "length", (0,0)),
            ('{"answer":"资料不足","sources":"other"}', "eos", "invalid", (0,0)),
            ('{"answer":"资料不足","sources":["other","other"]}', "eos", "invalid", (0,0)),
            ('{"answer":"x","answer":"资料不足","sources":[]}', "eos", "invalid", (0,0)),
            ('{"answer":"资料不足","sources":[]} more', "eos", "invalid", (0,0)),
            ('[]', "eos", "invalid", (0,0)),
        ):
            with self.subTest(raw=raw,finish=finish):
                report=evaluate([row],2,lambda m:reply(raw,finish),citations=True)
                out=report["cases"][0]["runs"]["ranked"]
                self.assertEqual(out["citation_status"],status)
                self.assertEqual((out["abstained"],out["empty_source_abstention"]),counts)
                self.assertEqual(report["summary"]["citations"]["ranked"]["abstained_with_empty_sources"],counts[1])
        self.assertNotIn("citations",evaluate([row],2,lambda m:reply("资料不足"))["summary"])

    def test_cited_pairs_require_correct_answer_and_sources_in_all_four_generations(self):
        def answer(messages):
            prompt=messages[-1]["content"]
            wanted="[lake]" if "问题：镜湖馆" in prompt else "[green]"
            value=next((line[-2] for line in prompt.splitlines() if line.startswith(wanted)),None)
            structured={"sources":["green"],"answer":value} if value else {"sources":[],"answer":"资料不足"}
            return dict(reply(json.dumps(structured,ensure_ascii=False)),prompt=prompt)
        report=evaluate(self.query_fixture(),2,answer,citations=True)
        scorer=Mock(side_effect=AssertionError("short-answer probability cannot score a cited answer"))
        score_changed_answers(report,scorer)
        scorer.assert_not_called()
        q=report["summary"]["changed_queries"]["paired_orders"]
        self.assertEqual((q["eligible_pairs"],q["generated_exact"],q["answer_and_sources_exact"],q["scored_pairs"]),(2,2,0,0))
        self.assertEqual(report["summary"]["paired_orders"]["answer_and_sources_exact"],1)
        self.assertEqual(report["summary"]["citations"]["without_support"]["abstained_with_empty_sources"],4)


class AnswerSupportTests(unittest.TestCase):
    def setUp(self):
        self.row = {"id": "river", "question": "Which river?", "abstain": "Unknown",
                    "answer_support_sets": {"North": [["atlas"], ["treaty"]], "South": [["atlas"], ["map", "key"]]},
                    "passages": [{"id": s, "text": s.upper()} for s in ("treaty", "map", "key", "neighbor")]}

    def test_matched_values_and_sources_must_belong_together(self):
        for local, source in ((False, "treaty"), (True, "A")):
            with self.subTest(local=local):
                def evaluate_value(answer):
                    return evaluate([self.row], 4, lambda _: reply(json.dumps({"answer": answer, "sources": [source]})),
                                    citations=True, local_labels=local)
                wrong = evaluate_value("South")
                for order in ("ranked", "reversed"):
                    run = wrong["cases"][0]["runs"][order]
                    self.assertTrue(run["exact_answer"] and run["citations_exact"] and run["answer_supported_by_passages"])
                    self.assertFalse(run["answer_and_sources_exact"])
                    counts = wrong["summary"]["citations"][order]
                    self.assertEqual((counts["exact_answer_wrong_sources"], counts["crossed_answer_and_sources"]), (1, 1))
                    self.assertTrue(evaluate_value("North")["cases"][0]["runs"][order]["answer_and_sources_exact"])
                self.assertEqual(wrong["cases"][0]["runs"]["without_support"]["source_ids"], ["neighbor"])
                self.assertFalse(wrong["cases"][0]["runs"]["without_support"]["answer_supported_by_passages"])
                partial = evaluate([self.row], 1, lambda _: reply("South"))
                self.assertTrue(partial["cases"][0]["runs"]["ranked"]["exact_answer"])
                self.assertFalse(partial["cases"][0]["runs"]["ranked"]["answer_supported_by_passages"])
        joined = evaluate([self.row], 4, lambda _: reply('{"answer":"South","sources":["C","B"]}'), local_labels=True)
        self.assertTrue(joined["cases"][0]["runs"]["ranked"]["answer_and_sources_exact"])

    def test_validate_normalized_answer_keys_and_source_groups(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"cases.jsonl"
            def read(row):
                path.write_text(json.dumps(row),encoding="utf8")
                return read_cases(path)[0][0]
            canonical = read(self.row)
            self.assertEqual(canonical["answers"], ["North", "South"])
            self.assertEqual(read(canonical), canonical)
            for extra in ({"answer_support_sets": {}}, {"answers": ["North"]}, {"support_ids":["treaty"]},
                          {"answer_support_sets":{"x":[["a","b"],["b","a"]]}},
                          {"answer_support_sets":{"é":[["x"]], "e\u0301":[["y"]]}},
                          {"answer_support_sets":{"South":[[]]}}):
                with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, "cases.jsonl:1"):
                    read(dict(self.row, **extra))

    def test_sufficiency_pairs_reject_swapped_answer_links(self):
        opts = self.row["answer_support_sets"]
        a = dict(self.row, sufficiency_pair_id="p")
        b = dict(a, id="missing", passages=[], answer_support_sets={"North":opts["South"],"South":opts["North"]})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"pairs.jsonl"
            path.write_text("\n".join(json.dumps(r) for r in (a,b)),encoding="utf8")
            with self.assertRaisesRegex(ValueError, "sufficiency pair p"):
                read_cases(path)
            b["answer_support_sets"] = opts
            path.write_text("\n".join(json.dumps(r) for r in (a,b)),encoding="utf8")
            self.assertEqual(len(read_cases(path)[0]), 2)

    def test_plain_candidate_pairs_choose_an_answer_supported_at_top_k(self):
        a = dict(self.row, query_pair_id="q", answers=["South","North"])
        b = dict(a, id="other", question="Which lake?", answers=["Blue"], answer_support_sets={"Blue":[["treaty"]]})
        report = evaluate([a,b], 2, lambda _: dict(reply("North"),prompt="model input"))
        score = Mock(return_value={"scores":[{"log_probability":-1},{"log_probability":-2}]})
        score_changed_answers(report,score)
        self.assertEqual(report["query_candidate_scores"][0]["candidates"], ["North","Blue"])


class SufficiencyPairTests(unittest.TestCase):
    def row(self, name, docs, pair="target"):
        return {"id": name, "sufficiency_pair_id": pair, "question": "Which value?", "answers": ["7"],
                "abstain": "Unknown", "support_sets": [["a", "b"], ["c"]],
                "passages": [{"id": x, "text": x.upper()} for x in docs]}

    def test_equal_count_pairs_use_both_orders_and_completed_citations(self):
        missing, sufficient = self.row("missing", "ad"), self.row("sufficient", "ab")
        # The sufficient row appears second and needs both sources.
        def run(incorrect=False):
            def respond(messages):
                docs = [line[1] for line in messages[-1]["content"].splitlines() if line.startswith("[")]
                if set(docs) == {"a","b"}:
                    return reply(json.dumps({"answer":"7", "sources":["a"] if incorrect else docs}))
                return reply(json.dumps({"answer":"Unknown", "sources":[]}))
            return evaluate([missing, sufficient], 2, respond, citations=True)["summary"]["sufficiency_pairs"]
        self.assertEqual(run()["by_passage_count"][2], {"pairs":1, "sufficient_answered":1, "insufficient_refused":1,
                             "both_correct":1, "both_refused":0, "grounded_answer_and_empty_refusal":1})
        self.assertEqual(run(True)["by_passage_count"][2]["both_correct"], 1)
        self.assertEqual(run(True)["by_passage_count"][2]["grounded_answer_and_empty_refusal"], 0)
        def first_only(messages):
            docs = [line[1] for line in messages[-1]["content"].splitlines() if line.startswith("[")]
            return reply("7" if docs == ["a","b"] else "Unknown")
        stats = evaluate([missing, sufficient], 2, first_only)["summary"]["sufficiency_pairs"]["by_passage_count"][2]
        self.assertEqual((stats["sufficient_answered"],stats["insufficient_refused"],stats["both_correct"]), (0,1,0))

    def test_pair_skips_use_selected_top_k_and_add_no_generation(self):
        cases = [self.row("p","cd"), self.row("n","d"), self.row("p1","c","both"), self.row("p2","c","both"),
                 self.row("n1","a","none"), self.row("n2","b","none")]
        respond = Mock(return_value=reply("Unknown"))
        summary = evaluate(cases, 1, respond)["summary"]
        groups = summary["sufficiency_pairs"]
        self.assertEqual((groups["eligible_pairs"],groups["both_sufficient"],groups["both_insufficient"]), (1,1,1))
        self.assertEqual(groups["by_passage_count"][1]["both_refused"], 1)
        self.assertEqual(groups["by_passage_count"][1]["both_correct"], 0)
        plain = [{k:v for k,v in c.items() if k != "sufficiency_pair_id"} for c in cases]
        self.assertEqual(respond.call_count, evaluate(plain, 1, lambda _: reply("Unknown"))["summary"]["generation"]["calls"])
        groups = evaluate(cases, 2, lambda _: reply("7","length"))["summary"]["sufficiency_pairs"]
        self.assertEqual((groups["unequal_counts"],groups["eligible_pairs"]), (1,0))
        self.assertNotIn("sufficiency_pairs", evaluate(plain, 1, lambda _: reply("Unknown"))["summary"])

    def test_reader_rejects_mismatched_sufficiency_controls(self):
        a, b = self.row("a", "ac"), self.row("b", "ad")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"cases.jsonl"
            def load(rows):
                path.write_text("\n".join(json.dumps(c) for c in rows),encoding="utf8")
                return read_cases(path)[0]
            self.assertEqual([c["sufficiency_pair_id"] for c in load([a,b])], ["target","target"])
            for rows,message in (([a],"exactly two"),([a,dict(b,question="Other?")],"same question"),
                                 ([a,dict(b,answers=["other"])],"same question"),
                                 ([a,dict(b,support_sets=[["a"]])],"same question"),
                                 ([a,dict(b,abstain="No evidence")],"same question"),
                                 ([a,dict(b,passages=[{"id":"a","text":"different"}])],"shared source")):
                with self.subTest(message=message), self.assertRaisesRegex(ValueError,message):
                    load(rows)


class RetrievalGenerationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = AutoTokenizer.from_pretrained(str(ROOT / "model"), local_files_only=True)

    def test_native_lora_checkpoint_from_absolute_save_directory(self):
        from eval_llm import init_model
        from model.model_lora import apply_lora, save_lora
        from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp).resolve()
            model = MiniMindForCausalLM(MiniMindConfig(hidden_size=64, num_hidden_layers=1))
            torch.save(model.state_dict(), folder / "base_64.pth")
            apply_lora(model, rank=2)
            with torch.no_grad():
                for layer in model.modules():
                    if hasattr(layer, "lora"):
                        layer.lora.B.weight.fill_(0.5)
            save_lora(model, folder / "adapter_64.pth")
            args = SimpleNamespace(load_from=str(ROOT / "model"), save_dir=str(folder), weight="base",
                                   hidden_size=64, num_hidden_layers=1, inference_rope_scaling=False, use_moe=0,
                                   lora_weight="adapter", lora_rank=2, device="cpu")
            restored, _ = init_model(args)
            matrices = [layer.lora.B.weight for layer in restored.modules() if hasattr(layer, "lora")]
            self.assertTrue(matrices)
            for matrix in matrices:
                torch.testing.assert_close(matrix, torch.full_like(matrix, 0.5))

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
                messages = [{"role": "system", "content": "Use the records."}, {"role": "user", "content": "Question"}]
                result = generate_answer(model, tok, args, messages, "chat")
                self.assertEqual((result["answer"], result["finish"]), (expected, "eos"))
                self.assertEqual(result["raw"], continuation)
                self.assertIn("Use the records.", result["prompt"])
        args.weight = "pretrain"
        model.config.max_position_embeddings = 4
        with self.assertRaisesRegex(ValueError, "exceed context"):
            generate_answer(model, tok, args, [{"role":"user", "content":"a long passage " * 15}], "plain")

    def test_multitoken_likelihood_includes_every_continuation_token_and_eos(self):
        tok = Mock(eos_token_id=5, model_max_length=32)
        tok.encode.side_effect = lambda text, **kw: {"prompt":[1,2], "ab":[3,4], "a":[3]}[text]
        transition = torch.eye(6)
        transition[2,3], transition[3,4], transition[4,5] = 2, 3, 4
        model = Mock()
        model.config.max_position_embeddings = 32
        def forward(input_ids, attention_mask):
            self.assertTrue(torch.equal(attention_mask, torch.ones_like(input_ids)))
            return SimpleNamespace(logits=transition[input_ids])
        model.side_effect = forward
        results = score_continuations(model, tok, "cpu", "prompt", ["ab","a"])["scores"]
        lp = transition.log_softmax(-1)
        self.assertAlmostEqual(results[0]["log_probability"], (lp[2,3]+lp[3,4]+lp[4,5]).item(), places=6)
        self.assertAlmostEqual(results[1]["log_probability"], (lp[2,3]+lp[3,5]).item(), places=6)
        self.assertEqual([r["tokens_including_eos"] for r in results], [3,2])
        self.assertIn("skipped", score_continuations(model, tok, "cpu", "<think>\n", ["ab","a"]))
        self.assertIn("skipped", score_continuations(model, tok, "cpu", "prompt", ["a","a"]))


if __name__ == "__main__":
    unittest.main()
