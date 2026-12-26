import difflib
import re

from src.components.answer_metrics import answer_type

ABSTAIN_ANSWER = "This clause is not present in this contract."
DECISION_PATTERN = re.compile(r"Decision:\W*(PRESENT|ABSENT)", re.IGNORECASE)
MAX_GAP = 5     # context words a passage may skip and still count as one passage
MIN_WORDS = 8   # words a passage needs to be kept (a short piece is kept only if all its words are found)


def read_decision(raw: str) -> str | None:
    match = DECISION_PATTERN.search(raw.split("Answer:", 1)[0])
    return match.group(1).upper() if match else None


def enforce_decision(raw: str, answer: str) -> tuple[str, str | None, bool]:
    decision = read_decision(raw)
    overridden = decision == "ABSENT" and answer_type(answer) != "abstain"
    return (ABSTAIN_ANSWER if overridden else answer), decision, overridden


def _best_passage(words: list[str], context_words: list[str]) -> tuple[int, int, int, int, int] | None:
    matcher = difflib.SequenceMatcher(None, words, context_words, autojunk=False)
    blocks = [b for b in matcher.get_matching_blocks() if b.size]
    groups = []
    for b in blocks:
        if groups and b.b - (groups[-1][-1].b + groups[-1][-1].size) <= MAX_GAP:
            groups[-1].append(b)
        else:
            groups.append([b])
    if not groups:
        return None
    g = max(groups, key=lambda g: sum(b.size for b in g))
    return g[0].a, g[-1].a + g[-1].size, g[0].b, g[-1].b + g[-1].size - 1, sum(b.size for b in g)


def _find_passages(words: list[str], context_words: list[str], whole_piece: bool = False) -> list[tuple[int, int, int]]:
    need = len(words) if whole_piece and len(words) < MIN_WORDS else MIN_WORDS
    if not words or len(words) < need:
        return []
    best = _best_passage(words, context_words)
    if best is None or best[4] < need:
        return []
    a_lo, a_hi, first, last, matched = best
    return (_find_passages(words[:a_lo], context_words) + [(first, last, matched)]
            + _find_passages(words[a_hi:], context_words))


def ground_answer(answer: str, chunks: list[str]) -> tuple[str, dict]:
    stats = {"words_removed": 0, "words_restored": 0, "ungrounded": False}
    if answer_type(answer) != "answer":
        return answer, stats
    context = "\n\n".join(chunks)
    tokens = list(re.finditer(r"\w+", context))
    context_words = [t.group().lower() for t in tokens]
    kept = []
    for piece in re.split(r"\n|\.\.\.|…", answer):
        words = re.findall(r"\w+", piece.lower())
        passages = _find_passages(words, context_words, whole_piece=True)
        stats["words_removed"] += len(words) - sum(m for _, _, m in passages)
        for first, last, matched in passages:
            start, end = tokens[first].start(), tokens[last].end()
            while start > 0 and context[start - 1] in "(\"'":
                start -= 1
            while end < len(context) and context[end] in ")\"'.;:,":
                end += 1
            stats["words_restored"] += (last - first + 1) - matched
            if context[start:end] not in kept:
                kept.append(context[start:end])
    if not kept:
        return ABSTAIN_ANSWER, {**stats, "ungrounded": True}
    return "\n".join(kept), stats


def postprocess(raw: str, answer: str, chunks: list[str]) -> dict:
    decided, decision, overridden = enforce_decision(raw, answer)
    grounded, stats = ground_answer(decided, chunks)
    return {"answer": grounded, "model_answer": answer, "decision": decision, "overridden": overridden, **stats}