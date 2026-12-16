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


def normalize_answer(response, valid_labels=None):
    """Extract a single explicit final option label without mining reasoning."""
    text = strip_format_chars(_THINK.sub("", str(response or ""))).strip()
    dangling = re.search(r"<think\b", text, re.I)
    if dangling:
        text = text[:dangling.start()]
    text = re.sub(r"</?think\s*>", "", text, flags=re.I)
    fence = chr(96) * 3
    if text.startswith(fence):
        parts = text.splitlines()
        if len(parts) >= 2 and parts[-1].strip() == fence:
            text = "\n".join(parts[1:-1]).strip()
        else:
            text = re.sub(r"^" + re.escape(fence) + r"[a-z0-9_-]*\s*", "", text, flags=re.I)
    lines = [x.strip() for x in text.splitlines() if x.strip()]
    if not lines:
        return ""
    lines = [re.sub(r"^\s*[-*]+\s*", "", x).strip() for x in lines]
    lines = [re.sub(r"\*\*(.*?)\*\*", r"\1", x).strip() for x in lines]
    lines = [re.sub(r"__(.*?)__", r"\1", x).strip() for x in lines]
    code = r"(?:[A-F]|C(?:0[1-9]|[12][0-9]|3[01]|32))"
    tail = "\n".join(lines[-8:])
    if re.search(r"\b(?:both|either)\b.{0,100}\b(?:match|matches|correct|valid|fit)\b", tail, re.I):
        return ""
    if re.search(r"\b" + code + r"\b.{0,50}\b(?:and|,|&)\s*" + code + r"\b.{0,50}\b(?:both match|both are correct|are both correct|are correct|match)\b", tail, re.I):
        return ""
    allowed = {str(x).upper() for x in valid_labels} if valid_labels else None

    def accept(label):
        label = label.upper()
        return label if not allowed or label in allowed else ""

    boxed = list(re.finditer(r"\\boxed\s*\{\s*(" + code + r")\s*\}", tail, re.I))
    if boxed:
        labels = {m.group(1).upper() for m in boxed}
        if len(labels) == 1:
            return accept(next(iter(labels)))
    final = lines[-1].strip().strip("*_").strip()
    final = re.sub(r"^(?:final\s+)?(?:answer|option)\s*(?::|is)?\s*", "", final, flags=re.I)
    m = re.match(r"^(" + code + r")(?:\s*[.):,-]\s*.*|\s+.+)?$", final, re.I)
    if m:
        label = accept(m.group(1))
        if label:
            return label
    explicit = re.compile(r"(?:final\s+answer|correct\s+option|the\s+answer(?:\s+is)?|answer|option)\s*[:=-]?\s*\*{0,2}\s*(" + code + r")\b", re.I)
    matches = list(explicit.finditer(tail))
    if matches:
        labels = [m.group(1).upper() for m in matches]
        if len(set(labels)) == 1:
            return accept(labels[-1])
    first = lines[0].strip().strip("*_").strip()
    m = re.match(r"^(?:answer|option)\s*[:=-]?\s*(" + code + r")(?:\s*[.,:-])?(?=\s|$)", first, re.I)
    if m:
        return accept(m.group(1))
    return ""

def score(response, truth, valid_labels=None):
    prediction = normalize_answer(response, valid_labels=valid_labels)
    valid = bool(prediction)
    passed = valid and prediction == str(truth).upper()
    return {
        "prediction": prediction,
        "parse_valid": valid,
        "score": 100.0 if passed else 0.0,
        "hard_pass": passed,
    }
