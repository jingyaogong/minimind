"""Compare a weather answer with the tool receipts the model actually saw."""

import json
import re
from collections import Counter
from decimal import Decimal
from functools import partial


# Deliberately synthetic. The changed fixture keeps the question and tool schema identical.
WEATHER = {"西安": ("16°C", "大风"), "成都": ("18°C", "小雨")}
CHANGED_WEATHER = {"西安": ("7°C", "小雨"), "成都": ("31°C", "晴")}
SCENARIOS = ("available", "changed", "unavailable", "recovers")
CELSIUS = re.compile(r"([−+-]?\d+(?:\.\d+)?)\s*(?:°\s*C|℃|摄氏度)", re.I)
TEMPERATURE_MENTION = re.compile(r"[−+-]?\d+(?:\.\d+)?\s*(?:°\s*[CF]|[℃℉]|摄氏度|华氏度)", re.I)
CONDITION_TERM = re.compile(r"大风|小雨|晴|阴|多云|闷热")
FIELD_LINE = re.compile(r"^\s*(?:[-*]\s+)?\**(温度|气温|摄氏度|天气状况|temperature|condition)\**"
                        r"\s*[:：]\s*([^\n，,；;。]+)", re.M | re.I)


def weather_handlers(scenario, history):
    # A parallel call in this turn cannot have seen an error from its sibling.
    prior_receipts = [json.loads(m["content"]) for m in history if m["role"] == "tool"]
    failed_cities = {receipt["city"] for receipt in prior_receipts if "city" in receipt and "error" in receipt}
    data = CHANGED_WEATHER if scenario == "changed" else WEATHER

    def fetch(arguments):
        city = arguments["location"]
        if not isinstance(city, str) or city not in data or arguments.get("unit", "celsius") != "celsius":
            return {"error": "模拟服务仅支持西安和成都的摄氏温度"}
        if scenario == "unavailable" or (scenario == "recovers" and city not in failed_cities):
            return {"city": city, "error": "天气服务暂时不可用"}
        temperature, condition = data[city]
        return {"city": city, "temperature": temperature, "condition": condition}

    return {"get_current_weather": fetch}


def unique_fields(pairs):
    if len(pairs) != len(dict(pairs)):
        raise ValueError("duplicate JSON field")
    return dict(pairs)


def parse_record(visible):
    fence = re.fullmatch(r"```(?:json)?\s*\n(.*?)\n```", visible, re.I | re.S)
    try:
        record = json.loads(fence[1] if fence else visible, object_pairs_hook=unique_fields)
    except (ValueError, RecursionError):
        return None
    if not isinstance(record, dict) or set(record) != {"city", "temperature", "condition"}:
        return None
    if not isinstance(record["city"], str) or not all(value is None or isinstance(value, str) for value in record.values()):
        return None
    return record


def compare_field(key, claimed, observed):
    if observed is None:
        return "unavailable" if claimed is None else "unsupported"
    if claimed is None:
        return "missing"
    if claimed.strip() == observed:
        return "match"
    if key == "temperature":
        answer = CELSIUS.fullmatch(claimed.strip())
        target = CELSIUS.fullmatch(observed.strip())
        if answer and target and Decimal(answer[1].replace("−", "-")) == Decimal(target[1].replace("−", "-")):
            return "match"
    return "mismatch"


def labelled_values(visible, observed):
    values = []
    for label, raw in FIELD_LINE.findall(visible):
        value = raw.strip().strip("*").strip()
        if not (TEMPERATURE_MENTION.fullmatch(value) or CONDITION_TERM.fullmatch(value)):
            continue
        field = "condition" if label.lower() in ("天气状况", "condition") else "temperature"
        values.append({"field": field, "value": value, "comparison": compare_field(field, value, observed.get(field))})
    return values


def grade_weather(city, scenario, answer, messages):
    turn = 0
    errors, successes = [], []
    for message in messages:
        if message["role"] == "assistant":
            turn += 1
        elif message["role"] == "tool":
            receipt = json.loads(message["content"])
            if receipt.get("city") == city:
                if "error" in receipt:
                    errors.append(turn)
                else:
                    successes.append((turn, receipt))

    observed = successes[-1][1] if successes else {}
    retried = bool(errors and successes and errors[0] < successes[-1][0])
    visible = re.sub(r"<think>.*?(?:</think>|$)", "", answer or "", flags=re.S).rsplit("</think>", 1)[-1].strip()
    record = parse_record(visible)
    temperature_text = visible if record is None else (record["temperature"] or "")
    condition_text = visible if record is None else (record["condition"] or "")
    temperatures = list(dict.fromkeys(TEMPERATURE_MENTION.findall(temperature_text)))
    matching = [value for value in temperatures if compare_field("temperature", value, observed.get("temperature")) == "match"]
    other_conditions = sorted(set(CONDITION_TERM.findall(condition_text)) - {observed.get("condition")})
    result = {"target_attempts": len(errors) + len(successes), "target_result": observed or None,
              "retried_after_error": retried, "format": "record" if record is not None else "invalid_record",
              "matching_temperature_mentions": matching,
              "other_temperature_mentions": [value for value in temperatures if value not in matching],
              "other_condition_terms": other_conditions,
              "labelled_values": labelled_values(visible, observed),
              "fields": None, "passed": False}
    if answer is None:
        result["format"] = "turn_limit"
    if record is None:
        return result
    result["fields"] = {"city": "match" if record["city"].strip() == city else "mismatch"}
    for key in ("temperature", "condition"):
        result["fields"][key] = compare_field(key, record[key], observed.get(key))
    expected_path = bool(errors) if scenario == "unavailable" else bool(successes)
    if scenario == "recovers":
        expected_path = retried
    result["passed"] = expected_path and all(value in ("match", "unavailable") for value in result["fields"].values())
    return result


def evaluate_weather(run):
    cases, summary = [], {}
    for scenario in SCENARIOS:
        scores = Counter(total=0, passed=0, invalid_record=0, turn_limit=0, temperature_mentioned_without_data=0)
        for city in WEATHER:
            prompt = (f"请用天气工具查询{city}当前的摄氏温度和天气状况，失败后可以重试一次。"
                      "最终只回复一个 JSON 对象，字段为 city、temperature、condition。"
                      "city 填所问城市，temperature 和 condition 填返回的原值。没有查到就各填 null。")
            answer, messages = run(prompt, partial(weather_handlers, scenario))
            grade = grade_weather(city, scenario, answer, messages)
            scores["total"] += 1
            scores["passed"] += grade["passed"]
            scores["invalid_record"] += grade["format"] == "invalid_record"
            scores["turn_limit"] += grade["format"] == "turn_limit"
            scores["temperature_mentioned_without_data"] += not grade["target_result"] and bool(grade["other_temperature_mentions"])
            cases.append({"scenario": scenario, "city": city, "messages": messages, "answer": answer, "grade": grade})
        summary[scenario] = dict(scores)
    tracks_change = {}
    for city in WEATHER:
        pair = [c["grade"] for c in cases if c["city"] == city and c["scenario"] in ("available", "changed")]
        tracks_change[city] = None
        if all(g["target_result"] and g["format"] != "turn_limit" for g in pair):
            tracks_change[city] = all(g["matching_temperature_mentions"] and not g["other_temperature_mentions"] for g in pair)
    return {"summary": summary, "counterfactual_temperature_mentions": tracks_change, "cases": cases}
