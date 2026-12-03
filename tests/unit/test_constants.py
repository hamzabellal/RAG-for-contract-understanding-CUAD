from src.constants import CUAD_CATEGORIES, CUAD_QUESTION_TEMPLATE, PARAMS_FILE_PATH
from src.utils import extract_category, read_yaml


def test_cuad_categories_has_41_unique_names():
    assert len(CUAD_CATEGORIES) == 41
    assert len(set(CUAD_CATEGORIES)) == 41

def test_tier_categories_are_valid_cuad_categories():
    params = read_yaml(PARAMS_FILE_PATH)
    for category in params.retrieval.tier1_categories + params.retrieval.tier3_categories:
        assert category in CUAD_CATEGORIES

def test_question_template_round_trips_through_extract_category():
    question = CUAD_QUESTION_TEMPLATE.format(category="Governing Law", detail="Which law governs?")
    assert extract_category(question) == "Governing Law"