"""Deterministic, presentation-only verbalization of V3 financial render lines."""
import re

LABELS = {
    "Actual cost", "Allocated budget", "Budget variance (actual minus allocated budget)",
    "Budget variance (% of allocated budget)", "Actual cost change (later minus earlier)",
    "Actual cost change (% of earlier cost)", "Share of dataset actual cost",
}
ROW = re.compile(
    r"^- (?P<label>[^|]+) \| (?P<scope>products|internal) \| (?P<period>[^|]+)"
    r" \| (?P<entity>[^|]+?)(?: \| rank (?P<rank>[1-9][0-9]*))?: "
    r"(?P<sign>[+-]?)(?P<whole>(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+))"
    r"\.(?P<decimal>[0-9]{2})(?P<unit> USD|%)$"
)
DIGITS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")


def _amount(match):
    sign = {"": "", "+": "plus ", "-": "minus "}[match["sign"]]
    whole = match["whole"]
    decimal = match["decimal"]
    if match["unit"] == "%":
        return f"{sign}{whole} point {DIGITS[int(decimal[0])]} {DIGITS[int(decimal[1])]} percent"
    # Split the already approved decimal string; no floats, no math, no re-rounding.
    cents = str(int(decimal))
    dollars_unit = "US dollar" if whole.replace(",", "") == "1" else "US dollars"
    cents_unit = "cent" if cents == "1" else "cents"
    return f"{sign}{whole} {dollars_unit} and {cents} {cents_unit}"


def spoken_text(answer):
    """Preserve unrecognized lines exactly; adapt only the known controlled format."""
    lines = []
    for line in answer.splitlines(keepends=True):
        body = line.rstrip("\r\n")
        suffix = line[len(body):]
        m = ROW.fullmatch(body)
        if not m or m["label"] not in LABELS:
            lines.append(line)
            continue
        scope, period, entity = m["scope"], m["period"], m["entity"]
        rank = f" Rank {m['rank']}." if m["rank"] else ""
        lines.append(
            f"In the {scope} dataset, for {period}, {m['label'].lower()} "
            f"for {entity} was {_amount(m)}.{rank}" + suffix
        )
    return "".join(lines)
