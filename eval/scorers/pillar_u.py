"""Robust exact choice scorer for pillar U.

Formatting controls remove Unicode format characters (including U+200B) before
extracting a single answer label anchored at the beginning of the response.
"""
import re
import unicodedata

_LABEL = re.compile(
    r"^(?:(?:answer|option)\s*[:：-]?\s*)?([A-F]|C(?:0[1-9]|[12][0-9]|3[01]|32))"
    r"(?:\s*[.)、:：-])?(?=\s|$)", re.I
)
_THINK = re.compile(r"<think>.*?</think>", re.I | re.S)
_FENCE = re.compile(r"^```(?:[a-z0-9_-]+)?\s*|\s*```$", re.I)


def strip_format_chars(text):
    return "".join(ch for ch in str(text) if unicodedata.category(ch) != "Cf")


def normalize_answer(response):
    text = strip_format_chars(_THINK.sub("", str(response))).strip()
    text = _FENCE.sub("", text).strip()
    first = text.splitlines()[0].strip() if text else ""
    first = re.sub(r"^\s*(?:answer|option)\s*[:：-]\s*", "", first, flags=re.I)
    # An explicit multi-answer claim is not a valid single-choice response.
    if re.search(r"\b(?:both|either)\b.{0,50}\b(?:match|matches|correct|valid|fit)\b", first, re.I):
        return ""
    if re.search(r"^\s*(?:\*{1,2})?\s*(?:[A-F]|C(?:0[1-9]|[12][0-9]|3[01]|32))\b.{0,35}\b(?:and|or)\s+(?:option\s+)?(?:[A-F]|C(?:0[1-9]|[12][0-9]|3[01]|32))\b", first, re.I):
        return ""
    # Accept a bold wrapper around the entire first line, e.g. **F. Mirror ...**,
    # while still extracting only a label anchored at the beginning.
    first = re.sub(r"^\s*\*{1,2}\s*", "", first)
    first = re.sub(r"^([A-F]|C(?:0[1-9]|[12][0-9]|3[01]|32))\*{1,2}(?=\s|$)", r"\1 ", first, flags=re.I)
    first = re.sub(r"^([A-F]|C(?:0[1-9]|[12][0-9]|3[01]|32))([.)])\*{1,2}(?=\s|$)", r"\1\2 ", first, flags=re.I)
    first = re.sub(r"\s*\*{1,2}\s*$", "", first)
    # Accept labels wrapped by lightweight markdown/code/quote shells.
    first = re.sub(r"^(?:`{1,2}|[\"\u201c])\s*", "", first)
    first = re.sub(r"\s*(?:`{1,2}|[\"\u201d])$", "", first)
    match = _LABEL.match(first)
    return match.group(1).upper() if match else ""


def score(response, truth):
    prediction = normalize_answer(response)
    valid = bool(prediction)
    passed = valid and prediction == str(truth).upper()
    return {
        "prediction": prediction,
        "parse_valid": valid,
        "score": 100.0 if passed else 0.0,
        "hard_pass": passed,
    }
