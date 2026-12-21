import pytest

from src.components.prompts import PROMPT, PROMPT_VERSIONS, REASONING_INSTRUCTION

ABSTAIN_SENTENCE = "This clause is not present in this contract."


def test_v1_is_the_production_prompt():
    assert PROMPT_VERSIONS["v1"].template is PROMPT
    assert PROMPT_VERSIONS["v1"].reasoning is REASONING_INSTRUCTION


@pytest.mark.parametrize("version", PROMPT_VERSIONS)
def test_every_version_fits_the_generator(version):
    template, reasoning = PROMPT_VERSIONS[version]
    assert "{context_str}" in template.template and "{query_str}" in template.template
    assert template.template.endswith("Answer: ")
    assert reasoning.endswith("Reasoning:")
    assert ABSTAIN_SENTENCE in template.template


def test_v2_changes_only_rules_5_and_6():
    v1, v2 = PROMPT_VERSIONS["v1"].template.template, PROMPT_VERSIONS["v2"].template.template
    start, end = "5. Otherwise", "Never combine both"
    assert v2[:v2.index(start)] == v1[:v1.index(start)]
    assert v2[v2.index(end):] == v1[v1.index(end):]
    assert v2 != v1


def test_v2_reasoning_asks_for_an_explicit_decision():
    reasoning = PROMPT_VERSIONS["v2"].reasoning
    assert "Decision: PRESENT" in reasoning and "Decision: ABSENT" in reasoning
    assert reasoning.index("Decision:") < reasoning.index("'Answer:'")