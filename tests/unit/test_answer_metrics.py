import pandas as pd
import pytest

from src.components.answer_metrics import (
    answer_type,
    cites_gt,
    gt_in_context,
    load_gt_segments,
    mcnemar_exact,
    normalize,
    outcome,
    quote_check,
    score_answer,
)

CHUNKS = ["This Agreement is dated  June 1, 2020 between A and B.", "4. Term. Five years."]
GT = ["This Agreement shall commence on the Effective Date and shall remain in force for one (1) year."]


# testing normalize function
def test_normalize_unifies_quotes_spaces_and_case():
    assert normalize("  The “Party’s”\n\tRights ") == "the \"party's\" rights"


# testing answer_type function
def test_answer_type_abstain():
    assert answer_type("This clause is not present in this contract.") == "abstain"

def test_answer_type_quoted_abstain():
    assert answer_type('"not present in this contract."') == "abstain"

def test_answer_type_mixed():
    assert answer_type("Section 5 ... This clause is not present in this contract.") == "mixed"

def test_answer_type_presently_is_an_answer():
    assert answer_type("Consultant does not presently perform services") == "answer"


# testing quote_check function
def test_quote_check_exact_ignores_spacing_and_quotes():
    assert quote_check('"dated June 1, 2020."\n"4. Term."', CHUNKS) == "exact"

def test_quote_check_formatting_when_few_words_are_skipped():
    chunks = ["The Supplier shall deliver the goods. Page 12 Within thirty days of the order."]
    assert quote_check("The Supplier shall deliver the goods within thirty days", chunks) == "formatting"

def test_quote_check_altered_when_words_are_added():
    assert quote_check("dated as of June 1, 2020", CHUNKS) == "altered"


# testing gt_in_context function
def test_gt_in_context_found_despite_spacing_and_case():
    assert gt_in_context(["FIVE  years"], CHUNKS)

def test_gt_in_context_not_found():
    assert not gt_in_context(["Ten years"], CHUNKS)

def test_gt_in_context_ignores_empty_segments():
    assert not gt_in_context(["", "  "], CHUNKS)


# testing cites_gt function
def test_cites_gt_yes_for_part_of_the_gt():
    assert cites_gt("This Agreement shall commence on the Effective Date", GT) == "yes"

def test_cites_gt_uncertain_for_partial_overlap():
    assert cites_gt("The term starts on the Effective Date and lasts one year after signature by both parties", GT) == "uncertain"

def test_cites_gt_no_for_another_passage():
    assert cites_gt("Each party shall keep the Confidential Information secret.", GT) == "no"


# testing outcome function
@pytest.mark.parametrize("group, a_type, cites, gt_found, expected", [
    ("positive", "mixed", None, True, "mixed"),
    ("negative", "mixed", None, None, "mixed"),
    ("negative", "abstain", None, None, "true_negative"),
    ("negative", "answer", None, None, "false_positive"),
    ("positive", "answer", "yes", True, "correct"),
    ("positive", "answer", "yes", False, "correct"),
    ("positive", "abstain", None, False, "gt_not_in_context"),
    ("positive", "answer", "no", False, "gt_not_in_context"),
    ("positive", "abstain", None, True, "missed"),
    ("positive", "answer", "uncertain", True, "uncertain"),
    ("positive", "answer", "no", True, "wrong_passage"),
])
def test_outcome(group, a_type, cites, gt_found, expected):
    assert outcome(group, a_type, cites, gt_found) == expected


# testing score_answer function
def test_score_answer_positive_correct():
    chunks = ["1. Term. " + GT[0]]
    scores = score_answer("positive", "This Agreement shall commence on the Effective Date", chunks, GT)
    assert scores == {"answer_type": "answer", "quote": "exact", "gt_in_context": True,
                      "cites_gt": "yes", "outcome": "correct"}

def test_score_answer_negative_needs_no_segments():
    scores = score_answer("negative", "dated June 1, 2020", CHUNKS)
    assert scores == {"answer_type": "answer", "quote": "exact", "gt_in_context": None,
                      "cites_gt": None, "outcome": "false_positive"}

def test_score_answer_abstain_has_no_quote():
    scores = score_answer("positive", "This clause is not present in this contract.", CHUNKS, GT)
    assert scores["quote"] is None
    assert scores["outcome"] == "gt_not_in_context"


# testing load_gt_segments function
def test_load_gt_segments_merges_rows_of_the_same_question(tmp_path):
    path = tmp_path / "full_data.jsonl.gz"
    pd.DataFrame([
        {"title": "c1", "question": "q1", "answers": {"text": ["seg a"], "answer_start": [0]}},
        {"title": "c1", "question": "q1", "answers": {"text": ["seg b"], "answer_start": [9]}},
        {"title": "c1", "question": "q2", "answers": {"text": [], "answer_start": []}},
    ]).to_json(path, orient="records", lines=True, compression="gzip")
    assert load_gt_segments(path) == {("c1", "q1"): ["seg a", "seg b"], ("c1", "q2"): []}


# testing mcnemar_exact function
def test_mcnemar_exact_known_value():
    assert mcnemar_exact(15, 5) == pytest.approx(0.0414, abs=1e-4)

def test_mcnemar_exact_is_symmetric():
    assert mcnemar_exact(19, 11) == mcnemar_exact(11, 19)

def test_mcnemar_exact_balanced_is_one():
    assert mcnemar_exact(5, 5) == 1.0

def test_mcnemar_exact_no_discordant_pairs():
    assert mcnemar_exact(0, 0) == 1.0