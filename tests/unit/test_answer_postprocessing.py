from src.components.answer_postprocessing import (
    ABSTAIN_ANSWER,
    enforce_decision,
    ground_answer,
    postprocess,
    read_decision,
)

CLAUSE = ("Either party may terminate this Agreement upon thirty (30) days prior written notice "
          "to the other party for any reason.")
OTHER = "The Distributor shall maintain insurance coverage of at least one million dollars during the term."
CHUNKS = [f"1. Term. This Agreement starts on the Effective Date. {CLAUSE}", f"7. Insurance. {OTHER}"]


# read_decision
def test_reads_the_decision_before_the_answer():
    assert read_decision("Reasoning: no clause.\nDecision: ABSENT\nAnswer: x") == "ABSENT"


def test_reads_a_decision_written_in_markdown_or_lowercase():
    assert read_decision("Reasoning: x. **Decision:** present\nAnswer: y") == "PRESENT"


def test_ignores_a_decision_that_appears_only_in_the_answer():
    assert read_decision("Reasoning: x.\nAnswer: Decision: ABSENT of the board") is None


def test_no_decision_line():
    assert read_decision("Reasoning: x.\nAnswer: y") is None


# enforce_decision
def test_absent_with_a_quote_becomes_an_abstention():
    assert enforce_decision("Decision: ABSENT\nAnswer: x", CLAUSE) == (ABSTAIN_ANSWER, "ABSENT", True)


def test_absent_with_an_abstention_is_unchanged():
    assert enforce_decision("Decision: ABSENT\nAnswer: x", ABSTAIN_ANSWER) == (ABSTAIN_ANSWER, "ABSENT", False)


def test_present_with_an_abstention_never_creates_a_quote():
    assert enforce_decision("Decision: PRESENT\nAnswer: x", ABSTAIN_ANSWER) == (ABSTAIN_ANSWER, "PRESENT", False)


def test_without_decision_the_answer_is_unchanged():
    assert enforce_decision("Answer: x", CLAUSE) == (CLAUSE, None, False)


# ground_answer
def test_exact_quote_is_unchanged():
    answer, stats = ground_answer(CLAUSE, CHUNKS)
    assert answer == CLAUSE and stats["words_removed"] == 0 and stats["words_restored"] == 0


def test_formatting_is_replaced_by_the_exact_context_text():
    answer, _ = ground_answer(f'**"{CLAUSE}"**', CHUNKS)
    assert answer == CLAUSE


def test_pieces_cut_with_dots_become_exact_lines():
    shortened = "Either party may terminate this Agreement ... to the other party for any reason."
    answer, _ = ground_answer(shortened, CHUNKS)
    assert answer == "Either party may terminate this Agreement\nto the other party for any reason."


def test_few_skipped_words_are_restored():
    answer, stats = ground_answer("Either party may terminate this Agreement upon 30 days notice "
                                  "to the other party for any reason.", CHUNKS)
    assert answer == CLAUSE and stats["words_restored"] == 3


def test_invented_text_is_removed_and_real_passages_kept():
    invented = "The Licensee shall pay a royalty of ten percent on every unit sold worldwide."
    answer, stats = ground_answer(f"{CLAUSE}\n{invented}\n{OTHER}", CHUNKS)
    assert answer == f"{CLAUSE}\n{OTHER}"
    assert stats["words_removed"] == 14 and not stats["ungrounded"]


def test_short_piece_is_kept_only_if_all_its_words_are_found():
    assert ground_answer("1. Term.", CHUNKS)[0] == "1. Term."
    assert ground_answer("Term of five years", CHUNKS)[1]["ungrounded"]


def test_answer_with_nothing_found_in_the_context_becomes_an_abstention():
    answer, stats = ground_answer("The Licensee shall pay a royalty of ten percent on every unit sold.", CHUNKS)
    assert answer == ABSTAIN_ANSWER and stats["ungrounded"]


def test_abstention_is_not_grounded():
    assert ground_answer(ABSTAIN_ANSWER, CHUNKS) == (ABSTAIN_ANSWER, {"words_removed": 0, "words_restored": 0,
                                                                       "ungrounded": False})


# postprocess
def test_postprocess_checks_the_decision_then_grounds():
    out = postprocess("Reasoning: x.\nDecision: PRESENT\nAnswer: y", f"**{CLAUSE}**", CHUNKS)
    assert out["answer"] == CLAUSE and out["model_answer"] == f"**{CLAUSE}**"
    assert out["decision"] == "PRESENT" and not out["overridden"]


def test_postprocess_overridden_answer_is_not_grounded():
    out = postprocess("Decision: ABSENT\nAnswer: y", CLAUSE, CHUNKS)
    assert out["answer"] == ABSTAIN_ANSWER and out["overridden"] and out["words_removed"] == 0