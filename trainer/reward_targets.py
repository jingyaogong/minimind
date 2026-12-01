"""Match Agent RL targets against the text of the visible final answer."""

import re
from datetime import datetime


_NUMBER = r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_TEMPERATURE = re.compile(
    rf"(?<![A-Za-z0-9_.+-])(?P<value>{_NUMBER})\s*"
    r"(?:(?P<celsius>°\s*C|℃|摄氏度|(?:degrees?\s+)?Celsius)|°\s*F|℉|华氏度|(?:degrees?\s+)?Fahrenheit)"
    r"(?![A-Za-z0-9_])", re.IGNORECASE,
)
_TIMESTAMP = re.compile(
    r"(?<![A-Za-z0-9_.+-])(?P<date>\d{4}-\d{2}-\d{2}(?:T|[ \t]+)|\d{4}年\d{1,2}月\d{1,2}日[ \t]*)"
    r"(?P<clock>\d{1,2}:\d{2}(?::\d{2}(?:\.\d{1,6})?)?|\d{1,2}[时点]\d{1,2}分(?:\d{1,2}秒)?)"
    r"(?:[ \t]*(?P<offset>Z|UTC|GMT|[+-](?:[01]\d|2[0-3]):?[0-5]\d))?"
    r"(?![A-Za-z0-9_:]|[.,]\d|[ \t]*(?:[+-]\d|(?:UTC|GMT|AM|PM)\b))", re.IGNORECASE,
)


def _timestamp_value(match):
    date = "-".join(part.zfill(2) for part in re.findall(r"\d+", match["date"]))
    fields = re.findall(r"\d+", match["clock"])
    clock = ":".join(part.zfill(2) for part in fields[:3])
    if len(fields) == 4:
        clock += "." + fields[3].ljust(6, "0")
    offset = (match["offset"] or "").upper()
    if offset in {"Z", "UTC", "GMT"}:
        offset = "+00:00"
    elif len(offset) == 5:  # +0800, also supported on Python 3.10
        offset = offset[:3] + ":" + offset[3:]
    try:
        return datetime.fromisoformat(f"{date}T{clock}{offset}")
    except ValueError:
        return None


def validate_gt_in_text(text, gt_list):
    text = str(text).replace("−", "-")
    targets = [(target, str(target).strip().replace("−", "-")) for target in gt_list]
    expected_times = {}
    for _, value in targets:
        match = _TIMESTAMP.fullmatch(value)
        if match and (stamp := _timestamp_value(match)) is not None:
            expected_times[value] = stamp

    observed_times = set()

    def read_clock(match):
        observed_times.add(_timestamp_value(match))
        # A clock's seconds cannot also answer a separate arithmetic question.
        return " "

    number_text = _TIMESTAMP.sub(read_clock, text) if expected_times else text
    tokens = re.findall(rf"(?<![A-Za-z0-9_.]){_NUMBER}(?![A-Za-z0-9_]|\.\d)", number_text)
    numbers = [float(token.replace(",", "")) for token in tokens]
    temperatures = [(float(match["value"].replace(",", "")), bool(match["celsius"]))
                    for match in _TEMPERATURE.finditer(text)]
    found = set()
    for target, value in targets:
        if value in expected_times:
            if expected_times[value] in observed_times:
                found.add(target)
        elif re.fullmatch(_NUMBER, value):
            expected = float(value.replace(",", ""))
            if any(abs(expected - number) < 1e-6 for number in numbers):
                found.add(target)
        elif match := _TEMPERATURE.fullmatch(value):
            expected = float(match["value"].replace(",", ""))
            if any(unit == bool(match["celsius"]) and abs(expected - number) < 1e-6 for number, unit in temperatures):
                found.add(target)
        elif value and value.lower() in text.lower():
            found.add(target)
    return found
