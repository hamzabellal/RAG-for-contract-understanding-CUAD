import difflib
import re
from math import comb

import pandas as pd

ABSTAIN_PHRASE = "not present in this contract"
CITES_YES = 0.7
CITES_UNCERTAIN = 0.3
MAX_EXTRA_WORDS = 3


def normalize(text: str) -> str:
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", text).strip().lower()


def words(text: str) -> list[str]:
    return re.findall(r"\w+", normalize(text))


def answer_parts(answer: str) -> list[str]:
    parts = [normalize(p).strip("\"' ").rstrip(".;:,") for p in answer.split("\n")]
    return [p for p in parts if p]


def answer_type(answer: str) -> str:
    a = normalize(answer)
    if ABSTAIN_PHRASE not in a:
        return "answer"
    rest = a.replace("this clause is " + ABSTAIN_PHRASE, "").replace(ABSTAIN_PHRASE, "")
    return "abstain" if not rest.strip("\"'. ") else "mixed"


def quote_check(answer: str, chunks: list[str]) -> str:
    context = "\n\n".join(chunks)
    context_norm, context_words = normalize(context), words(context)
    result = "exact"
    for part in answer_parts(answer):
        if part in context_norm:
            continue
        a = words(part)
        blocks = [b for b in difflib.SequenceMatcher(None, a, context_words, autojunk=False).get_matching_blocks() if b.size]
        matched = sum(b.size for b in blocks)
        span = blocks[-1].b + blocks[-1].size - blocks[0].b if blocks else 0
        if matched == len(a) and span - matched <= MAX_EXTRA_WORDS:
            result = "formatting"
        else:
            return "altered"
    return result


def gt_in_context(segments: list[str], chunks: list[str]) -> bool:
    chunks = [normalize(c) for c in chunks]
    return any(normalize(s) in c for s in segments if normalize(s) for c in chunks)


def gt_match(answer: str, segments: list[str]) -> float:
    a = words(answer)
    best = 0.0
    for s in segments:
        g = words(s)
        if not g or not a:
            continue
        matched = sum(b.size for b in difflib.SequenceMatcher(None, g, a, autojunk=False).get_matching_blocks())
        best = max(best, matched / len(g), matched / len(a))
    return best


def cites_gt(answer: str, segments: list[str]) -> str:
    score = gt_match(answer, segments)
    if score >= CITES_YES:
        return "yes"
    return "uncertain" if score >= CITES_UNCERTAIN else "no"


def outcome(group: str, a_type: str, cites: str | None, gt_found: bool | None) -> str:
    if a_type == "mixed":
        return "mixed"
    if group == "negative":
        return "true_negative" if a_type == "abstain" else "false_positive"
    if a_type == "answer" and cites == "yes":
        return "correct"
    if not gt_found:
        return "gt_not_in_context"
    if a_type == "abstain":
        return "missed"
    return "uncertain" if cites == "uncertain" else "wrong_passage"


def score_answer(group: str, answer: str, chunks: list[str], segments: list[str] | None = None) -> dict:
    a_type = answer_type(answer)
    positive = group == "positive"
    cites = cites_gt(answer, segments or []) if positive and a_type == "answer" else None
    gt_found = gt_in_context(segments or [], chunks) if positive else None
    return {
        "answer_type": a_type,
        "quote": quote_check(answer, chunks) if a_type == "answer" else None,
        "gt_in_context": gt_found,
        "cites_gt": cites,
        "outcome": outcome(group, a_type, cites, gt_found),
    }


def load_gt_segments(full_data_path) -> dict[tuple[str, str], list[str]]:
    df = pd.read_json(full_data_path, lines=True, compression="gzip")
    df["segments"] = df["answers"].apply(lambda a: a["text"])
    grouped = df.groupby(["title", "question"])["segments"].agg(lambda lists: [s for seg in lists for s in seg])
    return grouped.to_dict()


def mcnemar_exact(gains: int, losses: int) -> float:
    n = gains + losses
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(min(gains, losses) + 1)) / 2 ** n
    return min(1.0, 2 * tail)