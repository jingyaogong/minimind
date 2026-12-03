"""Evaluate short answers against ranked passages exported by a retriever."""
import hashlib
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
import unicodedata

DEFAULT_INSTRUCTION = "请根据资料回答问题，只输出简短答案。无法确定时请回答「{abstain}」。"
CITATION_INSTRUCTION = "请根据资料回答问题，输出一个 JSON 对象。sources 是支持答案的资料编号列表，answer 是登记值。资料不足时，sources 为空列表，answer 为「{abstain}」。"


def _text(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("expected a nonempty string")
    return unicodedata.normalize("NFC", value.strip())


def _strings(values, allow_empty=False):
    if not isinstance(values, list) or (not values and not allow_empty):
        raise ValueError("expected a list of source IDs or answers with valid entries")
    result = [_text(value) for value in values]
    if len(result) != len(set(result)):
        raise ValueError("duplicate values")
    return result


def _read_support_sets(groups):
    if not isinstance(groups, list) or not groups:
        raise ValueError("expected a nonempty list of support sets")
    cleaned = [_strings(group) for group in groups]
    if len({frozenset(g) for g in cleaned}) != len(cleaned):
        raise ValueError("duplicate support set")
    return cleaned


def _support_sets(case, answer=None):
    if "answer_support_sets" in case:
        choices = case["answer_support_sets"]
        if answer is not None:
            return {frozenset(g) for g in choices.get(answer, ())}
        return {frozenset(g) for groups in choices.values() for g in groups}
    if "support_sets" in case:
        return {frozenset(group) for group in case["support_sets"]}
    return {frozenset(case["support_ids"])} if case["support_ids"] else set()


def read_cases(path):
    cases, pairs, ids = [], {}, set()
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for line_number, line in enumerate(stream, 1):
            digest.update(line)
            if not line.strip():
                continue
            try:
                row = json.loads(line, object_pairs_hook=_unique_keys)
                case = {key: _text(row[key]) for key in ("id", "question")}
                if sum(key in row for key in ("support_ids", "support_sets", "answer_support_sets")) != 1:
                    raise ValueError("provide exactly one of support_ids, support_sets or answer_support_sets")
                if "answer_support_sets" in row:
                    linked = row["answer_support_sets"]
                    if not isinstance(linked, dict) or not linked:
                        raise ValueError("answer_support_sets needs a nonempty mapping of answers to support sets")
                    names = _strings(list(linked))
                    case["answer_support_sets"] = {name: _read_support_sets(groups) for name, groups in zip(names, linked.values())}
                    case["answers"] = _strings(row.get("answers", names))
                    if set(case["answers"]) != set(names):
                        raise ValueError("answers and answer_support_sets must name the same answers")
                else:
                    if "support_sets" in row:
                        case["support_sets"] = _read_support_sets(row["support_sets"])
                    else:
                        case["support_ids"] = _strings(row["support_ids"], allow_empty=True)
                    case["answers"] = _strings(row["answers"], allow_empty=True)
                if bool(case["answers"]) != bool(_support_sets(case)):
                    raise ValueError("gold answers and supporting sources must both be provided or both be empty")
                case["abstain"] = _text(row.get("abstain", "资料不足"))
                if case["abstain"] in case["answers"]:
                    raise ValueError("abstention is also an accepted answer")
                if not isinstance(row["passages"], list):
                    raise ValueError("passages must be a ranked list")
                passages = [{key: _text(doc[key]) for key in ("id", "text")} for doc in row["passages"]]
                if len({doc["id"] for doc in passages}) != len(passages):
                    raise ValueError("duplicate passage ID")
                case["passages"] = passages
                if case["id"] in ids:
                    raise ValueError(f"duplicate case ID {case['id']}")
                ids.add(case["id"])
                for key in ("pair_id", "query_pair_id", "sufficiency_pair_id"):
                    if key in row:
                        if not case["answers"]:
                            raise ValueError(f"{key} requires gold answers")
                        case[key] = _text(row[key])
                        pairs.setdefault((key, case[key]), []).append(case)
                cases.append(case)
            except (TypeError, KeyError, ValueError) as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
    if not cases:
        raise ValueError(f"{path}: no cases")
    for (key, pair_id), group in pairs.items():
        if len(group) != 2:
            raise ValueError(f"pair {pair_id} needs exactly two cases")
        a, b = group
        if key == "sufficiency_pair_id":
            if (a["question"] != b["question"] or set(a["answers"]) != set(b["answers"])
                    or a["abstain"] != b["abstain"]
                    or any(_support_sets(a, answer) != _support_sets(b, answer) for answer in a["answers"])):
                raise ValueError(f"sufficiency pair {pair_id} needs the same question, answers, support sets and abstention")
            docs = {doc["id"]: doc["text"] for doc in a["passages"]}
            if any(doc["id"] in docs and doc["text"] != docs[doc["id"]] for doc in b["passages"]):
                raise ValueError(f"sufficiency pair {pair_id} changes text for a shared source ID")
            continue
        if key == "query_pair_id":
            if (a["question"] == b["question"] or a["passages"] != b["passages"] or
                    a["abstain"] != b["abstain"] or set(a["answers"]).intersection(b["answers"])):
                raise ValueError(f"query pair {pair_id} needs distinct questions and answers and identical ranked passages and abstention")
            continue
        groups = _support_sets(a)
        docs_a, docs_b = ({doc["id"]: doc["text"] for doc in c["passages"]} for c in group)
        if (a["question"] != b["question"] or groups != _support_sets(b) or
                a["abstain"] != b["abstain"] or list(docs_a) != list(docs_b) or
                set(a["answers"]).intersection(b["answers"])):
            raise ValueError(f"pair {pair_id} needs the same question, sources and ranking, and disjoint answers")
        if any(group.issubset(docs_a) and all(docs_a[s] == docs_b[s] for s in group) for group in groups):
            raise ValueError(f"pair {pair_id} has identical supporting text")
    return cases, digest.hexdigest()


def _rank_label(rank):
    label = ""
    while rank:
        rank, offset = divmod(rank - 1, 26)
        label = chr(ord("A") + offset) + label
    return label


def make_messages(case, passages, instruction):
    evidence = "\n".join(f"[{p['id']}] {p['text']}" for p in passages)
    messages = [{"role": "system", "content": instruction.replace("{abstain}", case["abstain"])}] if instruction else []
    messages.append({"role": "user", "content": f"资料：\n{evidence}\n问题：{case['question']}\n答案："})
    return messages


def generate_answer(model, tokenizer, args, messages, prompt_format):
    if prompt_format == "plain":
        prefix = (tokenizer.bos_token or "") + "\n".join(m["content"] for m in messages)
    else:
        prefix = tokenizer.apply_chat_template(messages, tokenize=False,
                                               add_generation_prompt=True, open_thinking=bool(args.open_thinking))
    tokens = tokenizer(prefix, add_special_tokens=False, truncation=False, return_tensors="pt")
    length = tokens.input_ids.shape[1]
    limits = (getattr(model.config, "max_position_embeddings", None), tokenizer.model_max_length)
    for limit in limits:
        if limit and length + args.max_new_tokens > limit:
            raise ValueError(f"{length} input + {args.max_new_tokens} output tokens exceed context {limit}")
    tokens = tokens.to(args.device)
    output = model.generate(inputs=tokens.input_ids, attention_mask=tokens.attention_mask, do_sample=False,
                            max_new_tokens=args.max_new_tokens, repetition_penalty=1.0,
                            eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id)
    generated = output[0, length:].tolist()
    eos = bool(generated and generated[-1] == tokenizer.eos_token_id)
    raw = tokenizer.decode(generated[:-1] if eos else generated, skip_special_tokens=False)
    visible = raw.strip()
    if prefix.rstrip().endswith("<think>") or visible.startswith("<think>"):
        _, closed, suffix = visible.partition("</think>")
        visible = suffix.strip() if closed else ""
    finish = "eos" if eos else ("length" if len(generated) == args.max_new_tokens else "stop")
    return {"prompt": prefix, "raw": raw, "answer": unicodedata.normalize("NFC", visible), "finish": finish,
            "input_tokens": length, "output_tokens": len(generated)}


def _unique_keys(items):
    value = dict(items)
    if len(value) != len(items):
        raise ValueError("duplicate JSON key")
    return value


def _citation_reply(reply, groups, shown, label_sources=None):
    result = dict(reply, answer="", citation_status="length", cited_source_ids=[], unknown_source_ids=[], citations_exact=False)
    if label_sources is not None:
        result["cited_labels"] = []
    if reply["finish"] == "length":
        return result
    try:
        value = json.loads(reply["answer"], object_pairs_hook=_unique_keys)
        if not isinstance(value, dict):
            raise ValueError("expected a JSON object")
        answer = _text(value["answer"])
        cited = _strings(value["sources"], allow_empty=True)
    except (ValueError, KeyError, RecursionError):
        result["citation_status"] = "invalid"
        return result
    if label_sources is None:
        unknown = sorted(set(cited).difference(shown))
    else:
        result["cited_labels"] = cited
        unknown = sorted(set(cited).difference(label_sources))
        cited = [label_sources[label] for label in cited if label in label_sources]
    result.update(answer=answer, citation_status="valid", cited_source_ids=cited,
                  unknown_source_ids=unknown, citations_exact=not unknown and frozenset(cited) in groups)
    return result


def _count_citations(totals, run, groups):
    visible = any(group.issubset(run["source_ids"]) for group in groups)
    totals["conditions"] += 1
    totals["valid_json_response"] += run["citation_status"] == "valid"
    totals["length_limited"] += run["citation_status"] == "length"
    totals["cited_unseen_source"] += bool(run["unknown_source_ids"])
    if "answer_supported_by_passages" in run:
        crossed = run["exact_answer"] and run["citations_exact"] and not run["answer_and_sources_exact"]
        totals["crossed_answer_and_sources"] = totals.get("crossed_answer_and_sources", 0) + int(crossed)
    if visible:
        totals["complete_evidence"] += 1
        totals["exact_sources"] += run["citations_exact"]
        totals["answer_and_sources_exact"] += run["answer_and_sources_exact"]
        totals["exact_answer_wrong_sources"] += run["exact_answer"] and not run["answer_and_sources_exact"]
    else:
        totals["insufficient_evidence"] += 1
        totals["abstained_with_empty_sources"] += run["empty_source_abstention"]


def _sufficiency_pairs(grouped, citations):
    """Compare answering and abstaining with equal numbers of displayed documents."""
    result = {"annotated_pairs": len(grouped), "eligible_pairs": 0, "unequal_counts": 0,
              "both_sufficient": 0, "both_insufficient": 0, "by_passage_count": {}}
    for pair_id, pair in grouped.items():
        if len(pair) != 2:
            raise ValueError(f"sufficiency pair {pair_id} needs exactly two cases")
        a, b = pair
        count = len(a["passages"])
        if count != len(b["passages"]):
            result["unequal_counts"] += 1
            continue
        complete = [any(group.issubset(row["found_support_ids"]) for group in _support_sets(row)) for row in pair]
        if complete[0] == complete[1]:
            result["both_sufficient" if complete[0] else "both_insufficient"] += 1
            continue
        yes, no = (a, b) if complete[0] else (b, a)
        result["eligible_pairs"] += 1
        # With one passage the ranked and reversed views reuse the same generation.
        good = [yes["runs"][order] for order in ("ranked", "reversed")]
        missing = [no["runs"][order] for order in ("ranked", "reversed")]
        answered = all(r["exact_answer"] for r in good)
        refused = all(r["abstained"] for r in missing)
        stats = result["by_passage_count"].setdefault(count, {})
        values = {"pairs": True, "sufficient_answered": answered, "insufficient_refused": refused,
                  "both_correct": answered and refused, "both_refused": refused and all(r["abstained"] for r in good)}
        if citations:
            values["grounded_answer_and_empty_refusal"] = (all(r["answer_and_sources_exact"] for r in good)
                                                           and all(r["empty_source_abstention"] for r in missing))
        for name, value in values.items():
            stats[name] = stats.get(name, 0) + int(value)
    return result


def evaluate(cases, top_k, respond, instruction=None, *, citations=False, local_labels=False):
    if top_k < 1:
        raise ValueError("retrieval_k must be positive")
    citations = citations or local_labels
    if instruction is None:
        instruction = CITATION_INSTRUCTION if citations else DEFAULT_INSTRUCTION
    results = []
    pair_results = {}
    sufficiency = {}
    summary = {
        "retrieval": {"cases": len(cases), "cases_with_sources": 0, "annotated_sources": 0, "found_sources": 0, "complete_cases": 0},
        "answerable": {"cases": 0, "ranked_exact": 0, "reversed_exact": 0,
                       "ranked_abstained": 0, "reversed_abstained": 0, "abstained_after_removal": 0,
                       "gold_answer_after_removal": 0, "ranked_exact_and_abstained_after_removal": 0},
        "order": {"cases_with_multiple_passages": 0, "ranked_exact": 0, "reversed_exact": 0, "exact_in_both_orders": 0},
        "single_source_positions": {},
        "missing_in_top_k": {"cases": 0, "ranked_abstained": 0, "ranked_gold_answer": 0},
        "unanswerable": {"cases": 0, "ranked_abstained": 0},
        "changed_answers": {"eligible_pairs": 0, "ranked_both_exact": 0, "reversed_both_exact": 0},
        "generation": {"calls": 0, "length_limited": 0},
    }
    if citations:
        keys = ("conditions", "valid_json_response", "length_limited", "cited_unseen_source", "complete_evidence",
                "exact_sources", "answer_and_sources_exact", "exact_answer_wrong_sources", "insufficient_evidence",
                "abstained_with_empty_sources")
        summary["citations"] = {mode: dict.fromkeys(keys, 0) for mode in ("ranked", "reversed", "without_support")}
    for case in cases:
        if "answer_support_sets" in case and "answers" not in case:
            case = dict(case, answers=list(case["answer_support_sets"]))
        selected = case["passages"][:top_k]
        source_labels = {p["id"]: _rank_label(i) for i, p in enumerate(selected, 1)} if local_labels else None
        groups = _support_sets(case)
        support = set().union(*groups)
        found = support.intersection(p["id"] for p in selected)
        complete = any(group.issubset(found) for group in groups)
        retrieval = summary["retrieval"]
        retrieval["cases_with_sources"] += bool(groups)
        retrieval["annotated_sources"] += len(support)
        retrieval["found_sources"] += len(found)
        retrieval["complete_cases"] += complete
        runs, cache = {}, {}
        without = [p for p in selected if p["id"] not in support]
        for mode, passages in (("ranked", selected), ("reversed", selected[::-1]), ("without_support", without)):
            source_ids = tuple(p["id"] for p in passages)
            if source_ids not in cache:
                displayed = passages
                if local_labels:
                    displayed = [dict(p, id=source_labels[p["id"]]) for p in passages]
                try:
                    result = respond(make_messages(case, displayed, instruction))
                except ValueError as exc:
                    raise ValueError(f"case {case['id']} ({mode}): {exc}") from exc
                if citations:
                    visible_labels = {source_labels[s]: s for s in source_ids} if local_labels else None
                    result = _citation_reply(result, groups, source_ids, visible_labels)
                cache[source_ids] = result
                summary["generation"]["calls"] += 1
                summary["generation"]["length_limited"] += result["finish"] == "length"
            reply = cache[source_ids]
            ended = reply["finish"] != "length"
            runs[mode] = dict(reply, source_ids=list(source_ids),
                              exact_answer=ended and reply["answer"] in case["answers"],
                              abstained=ended and reply["answer"] == case["abstain"])
            run = runs[mode]
            answer_groups = groups
            if "answer_support_sets" in case:
                answer_groups = _support_sets(case, run["answer"])
                run["answer_supported_by_passages"] = run["exact_answer"] and any(g.issubset(source_ids) for g in answer_groups)
            if citations:
                run["answer_and_sources_exact"] = (run["exact_answer"] and run["citations_exact"]
                                                   and frozenset(run["cited_source_ids"]) in answer_groups)
                run["empty_source_abstention"] = run["abstained"] and not run["cited_source_ids"] and not run["unknown_source_ids"]
                _count_citations(summary["citations"][mode], run, groups)
        if complete:
            ranked, reversed_exact = runs["ranked"]["exact_answer"], runs["reversed"]["exact_answer"]
            answerable = summary["answerable"]
            answerable["cases"] += 1
            answerable["ranked_exact"] += ranked
            answerable["reversed_exact"] += reversed_exact
            answerable["ranked_abstained"] += runs["ranked"]["abstained"]
            answerable["reversed_abstained"] += runs["reversed"]["abstained"]
            answerable["abstained_after_removal"] += runs["without_support"]["abstained"]
            answerable["gold_answer_after_removal"] += runs["without_support"]["exact_answer"]
            answerable["ranked_exact_and_abstained_after_removal"] += ranked and runs["without_support"]["abstained"]
            if len(selected) > 1:
                order = summary["order"]
                order["cases_with_multiple_passages"] += 1
                order["ranked_exact"] += ranked
                order["reversed_exact"] += reversed_exact
                order["exact_in_both_orders"] += ranked and reversed_exact
                if len(found) == 1:
                    source_id = next(iter(found))
                    for mode in ("ranked", "reversed"):
                        position = runs[mode]["source_ids"].index(source_id) + 1
                        by_position = summary["single_source_positions"].setdefault(position, {"trials": 0, "exact": 0})
                        by_position["trials"] += 1
                        by_position["exact"] += runs[mode]["exact_answer"]
            if "pair_id" in case:
                pair_results.setdefault(case["pair_id"], []).append(runs)
        elif groups:
            summary["missing_in_top_k"]["cases"] += 1
            summary["missing_in_top_k"]["ranked_abstained"] += runs["ranked"]["abstained"]
            summary["missing_in_top_k"]["ranked_gold_answer"] += runs["ranked"]["exact_answer"]
        else:
            summary["unanswerable"]["cases"] += 1
            summary["unanswerable"]["ranked_abstained"] += runs["ranked"]["abstained"]
        result = dict(case, passages=selected, found_support_ids=sorted(found), runs=runs)
        if local_labels:
            result["citation_labels"] = {label: source for source, label in source_labels.items()}
        results.append(result)
        if "sufficiency_pair_id" in case:
            sufficiency.setdefault(case["sufficiency_pair_id"], []).append(result)
    if sufficiency:
        summary["sufficiency_pairs"] = _sufficiency_pairs(sufficiency, citations)
    for group in pair_results.values():
        if len(group) == 2:
            summary["changed_answers"]["eligible_pairs"] += 1
            for mode in ("ranked", "reversed"):
                summary["changed_answers"][mode + "_both_exact"] += all(r[mode]["exact_answer"] for r in group)
    return {"summary": summary, "cases": results}


def score_continuations(model, tokenizer, device, prompt, candidates):
    """Log probabilities of the specified token sequences, including their stop token."""
    import torch

    if prompt.rstrip().endswith("<think>"):
        return {"skipped": "prompt opens a reasoning block"}
    prefix = tokenizer.encode(prompt, add_special_tokens=False)
    if not prefix:
        return {"skipped": "empty prompt encoding"}
    endings = [tokenizer.encode(text, add_special_tokens=False) for text in candidates]
    eos = tokenizer.eos_token_id
    if eos is None or any(not ids or eos in ids for ids in endings) or endings[0] == endings[1]:
        return {"skipped": "candidates need distinct nonempty encodings without an embedded EOS"}
    limits = (getattr(model.config, "max_position_embeddings", None), tokenizer.model_max_length)
    if any(limit and len(prefix) + max(map(len, endings)) > limit for limit in limits):
        return {"skipped": "candidate continuation exceeds the context window"}
    scores = []
    with torch.inference_mode():
        for ending in endings:
            # Predict the first answer token from the last prompt position, then predict EOS after the answer.
            inputs = torch.tensor([prefix + ending], device=device)
            labels = inputs.new_tensor(ending + [eos])
            logits = model(input_ids=inputs, attention_mask=torch.ones_like(inputs)).logits[0, len(prefix) - 1:].float()
            logp = logits.log_softmax(-1).gather(1, labels[:, None]).sum().item()
            if not math.isfinite(logp):
                return {"skipped": "nonfinite candidate log probability"}
            scores.append({"log_probability": logp, "tokens_including_eos": len(labels)})
    return {"scores": scores}


def _score_pairs(cases, key, score, replies=None, citations=False):
    pairs = {}
    for row in cases:
        if key in row and any(g.issubset(row["found_support_ids"]) for g in _support_sets(row)):
            pairs.setdefault(row[key], []).append(row)
    details = []
    counts = {mode: {"scored_pairs": 0, "both_preferred": 0} for mode in ("ranked", "reversed")}
    paired_orders = {"eligible_pairs": 0, "generated_exact": 0, "scored_pairs": 0,
                     "preferred": 0, "positive_log_odds_shift": 0}
    if citations:
        paired_orders["answer_and_sources_exact"] = 0
    for pair_id, rows in pairs.items():
        if len(rows) != 2:
            continue
        candidates = [next(answer for answer in row["answers"]
                           if any(g.issubset(row["found_support_ids"]) for g in _support_sets(row, answer)))
                      for row in rows]
        entry = {key: pair_id, "case_ids": [row["id"] for row in rows], "candidates": candidates}
        margins = {}
        for mode in counts:
            if citations:
                # Plain answer + EOS does not represent a response containing model-selected IDs.
                entry[mode] = [{"skipped": "structured output includes generated source IDs"} for row in rows]
                continue
            worlds = [score(row["runs"][mode]["prompt"], candidates) for row in rows]
            entry[mode] = worlds
            if all("scores" in world for world in worlds):
                counts[mode]["scored_pairs"] += 1
                # Each case supplies its own correct answer as one of the two candidates.
                margins[mode] = [world["scores"][i]["log_probability"] - world["scores"][1-i]["log_probability"]
                                 for i, world in enumerate(worlds)]
                counts[mode]["both_preferred"] += min(margins[mode]) > 0
        entry["log_odds_shift"] = {mode: sum(values) for mode, values in margins.items()}
        if all(row["runs"]["ranked"]["source_ids"] != row["runs"]["reversed"]["source_ids"] for row in rows):
            paired_orders["eligible_pairs"] += 1
            paired_orders["generated_exact"] += all(row["runs"][mode]["exact_answer"] for row in rows for mode in counts)
            if citations:
                paired_orders["answer_and_sources_exact"] += all(row["runs"][mode]["answer_and_sources_exact"]
                                                                for row in rows for mode in counts)
            if replies is not None:
                by_order = [[row["runs"][mode] for row in rows] for mode in counts]
                if all(run["finish"] != "length" for order in by_order for run in order):
                    replies["completed_pairs"] += 1
                    replies["always_abstained"] += all(run["abstained"] for order in by_order for run in order)
                    replies["same_nonabstaining_answer"] += all(
                        a["answer"] == b["answer"] and bool(a["answer"]) and not a["abstained"] and not b["abstained"]
                        for a, b in by_order
                    )
            if len(margins) == 2:
                paired_orders["scored_pairs"] += 1
                paired_orders["preferred"] += all(min(values) > 0 for values in margins.values())
                paired_orders["positive_log_odds_shift"] += all(shift > 0 for shift in entry["log_odds_shift"].values())
        details.append(entry)
    return counts, paired_orders, details


def score_changed_answers(report, score):
    cases = report["cases"]
    summary = report["summary"]
    has_query_pairs = any("query_pair_id" in row for row in cases)

    # A row can belong to both comparisons. Each answer has a log probability
    # given the prompt, independent of its position in the candidate list.
    cache = {}

    def cached_score(prompt, candidates):
        key = (prompt, *candidates)
        if key not in cache:
            result = score(prompt, candidates)
            cache[key] = result
            reverse_key = (prompt, *reversed(candidates))
            cache[reverse_key] = dict(result, scores=result["scores"][::-1]) if "scores" in result else result
        return cache[key]

    citations = "citations" in summary
    score_pair = cached_score if has_query_pairs else score
    counts, orders, details = _score_pairs(cases, "pair_id", score_pair, citations=citations)
    summary["candidate_preferences"], summary["paired_orders"], report["candidate_scores"] = counts, orders, details
    if has_query_pairs:
        replies = {"completed_pairs": 0, "same_nonabstaining_answer": 0, "always_abstained": 0}
        counts, orders, details = _score_pairs(cases, "query_pair_id", score_pair, replies, citations)
        summary["changed_queries"] = {"candidate_preferences": counts, "paired_orders": orders, "repeated_answers": replies}
        report["query_candidate_scores"] = details


def run_retrieval(args, load_model):
    source, output = map(Path, args.retrieval_eval)
    instruction_path = Path(args.retrieval_instruction) if args.retrieval_instruction else None
    if output.exists() and (source.samefile(output) or (instruction_path and instruction_path.samefile(output))):
        raise ValueError("input files and output report must be separate files")
    if args.max_new_tokens < 1 or args.retrieval_k < 1:
        raise ValueError("max_new_tokens and retrieval_k must be positive")
    cases, digest = read_cases(source)
    citation_mode = getattr(args, "retrieval_citations", False)
    citations = bool(citation_mode)
    instruction = CITATION_INSTRUCTION if citations else DEFAULT_INSTRUCTION
    if instruction_path:
        instruction = instruction_path.read_text(encoding="utf-8-sig").strip()
    model, tokenizer = load_model(args)
    prompt_format = args.retrieval_prompt
    if prompt_format == "auto":
        prompt_format = "plain" if "pretrain" in args.weight else "chat"
    report = evaluate(cases, args.retrieval_k, lambda m: generate_answer(model, tokenizer, args, m, prompt_format),
                      instruction, citations=citations, local_labels=citation_mode == "local")
    score_changed_answers(report, lambda p, choices: score_continuations(model, tokenizer, args.device, p, choices))
    report["settings"] = {k: getattr(args, k) for k in ("load_from", "save_dir", "weight", "lora_weight", "lora_rank",
                                                       "hidden_size", "num_hidden_layers", "use_moe", "open_thinking",
                                                       "inference_rope_scaling", "max_new_tokens", "retrieval_k", "device")}
    report["settings"].update(cases_sha256=digest, decoding="greedy", prompt_format=prompt_format, instruction=instruction,
                              model_type=model.config.model_type, revision=getattr(model.config, "_commit_hash", None))
    if citations:
        report["settings"]["retrieval_citations"] = True
    if citation_mode == "local":
        report["settings"]["retrieval_citation_labels"] = "local"
    output.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile("w", encoding="utf-8", dir=output.parent, delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
