from __future__ import annotations

import re
from collections import Counter
from typing import Any

PARSER_VERSION = "numeric_final_section_v2"
VOTING_RULE = "first_seen_plurality_v1"
NUMBER_RE = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:/\d+)?")
BOX_RE = re.compile(r"\\boxed\s*\{([^{}]+)\}", re.I)
FINAL_MARKER_RE = re.compile(r"(?:final\s+answer|answer)\s*(?:is|:|=)", re.I)


def normalize_answer(value: Any) -> str | None:
    if value is None:
        return None
    s = str(value).strip().replace("$", "").replace("\\", "")
    s = s.strip(" .,:;`*_()[]{}")
    s = re.sub(r"\s+", "", s).replace(",", "")
    if not s:
        return None
    # Normalize simple integer-valued decimals without changing symbolic answers.
    if re.fullmatch(r"[-+]?\d+\.0+", s):
        s = s.split(".", 1)[0]
    return s.lower()


def extract_answer(text: str) -> str | None:
    if not text:
        return None
    boxes = BOX_RE.findall(text)
    if boxes:
        return normalize_answer(boxes[-1])
    # Search the complete final-answer section. Models often put Markdown such as
    # ** after the marker and place the numeric answer on the following line.
    markers = list(FINAL_MARKER_RE.finditer(text))
    for marker in reversed(markers):
        tail = text[marker.end():]
        found = NUMBER_RE.findall(tail)
        if found:
            return normalize_answer(found[-1])
    # Many instruction models place a bare numeric result at the end.
    numbers = NUMBER_RE.findall(text)
    return normalize_answer(numbers[-1]) if numbers else None


def vote(candidates: list[dict[str, Any]]) -> tuple[str | None, Counter[str]]:
    """Ignore failed parses and resolve ties by first occurrence."""
    counts = Counter()
    for candidate in candidates:
        answer = (normalize_answer(candidate["parsed_answer"]) if "parsed_answer" in candidate
                  else extract_answer(candidate["text"]))
        if answer is not None:
            counts[answer] += 1
    return (counts.most_common(1)[0][0] if counts else None), counts


def question_features(question: str, first_text: str, candidate: dict[str, Any]) -> list[float]:
    q = question or ""
    r = first_text or ""
    q_tokens = len(re.findall(r"\w+|[^\w\s]", q))
    r_tokens = int(candidate.get("generated_tokens", 0))
    parsed = extract_answer(r)
    answer = parsed or ""
    return [
        float(q_tokens), float(len(q)), float(sum(ch.isdigit() for ch in q)),
        float(q.count("=")), float(q.count("?")),
        float(sum(q.count(op) for op in ("+", "-", "*", "/", "×", "÷", "^"))),
        float(len(re.findall(r"\d+(?:\.\d+)?", q))),
        float(r_tokens), float(len(r)), float(bool(parsed)),
        float(bool(re.search(r"\\boxed|final answer|answer is", r, re.I))),
        float("/" in answer), float("." in answer),
        float(candidate.get("latency_ms", 0.0)),
    ]


FEATURE_NAMES = [
    "question_tokenish_length", "question_char_length", "question_digit_chars",
    "question_equals", "question_marks", "question_math_operators",
    "question_numeric_literals", "first_response_tokens", "first_response_chars",
    "first_response_answer_parsed", "first_response_final_marker",
    "first_answer_fraction_like", "first_answer_decimal_like", "first_response_latency_ms",
]
