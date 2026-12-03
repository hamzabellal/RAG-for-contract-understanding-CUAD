import json
from pathlib import Path

import httpx
import pytest
from anthropic import Anthropic

from src.components.agent import Agent
from src.constants import CUAD_CATEGORIES, CUAD_QUESTION_TEMPLATE
from src.entity.config_entity import AgentConfig


# fake retriever and generator, so no Qdrant or Ollama is needed
class FakeRetriever:
    def __init__(self):
        self.calls = []

    def retrieve_with_scores(self, question: str, title: str, force_widen: bool = False) -> list[dict]:
        self.calls.append({"question": question, "title": title, "force_widen": force_widen})
        if force_widen:
            return [{"text": "chunk A", "score": 0.5}, {"text": "chunk B", "score": 0.1}]
        return [{"text": "chunk A", "score": 0.5}]


class FakeGenerator:
    def generate_from_chunks(self, question: str, chunks: list[str]) -> dict:
        return {"answer": "agent answer", "contexts": chunks}

    def generate(self, question: str, title: str) -> dict:
        return {"answer": "baseline answer", "contexts": ["baseline chunk"]}


def make_agent() -> Agent:
    config = AgentConfig(root_dir=Path("."), orchestrator_model_name="claude-haiku-4-5", max_iterations=5,
                         max_tokens=1024, input_price_per_mtok=1.00, output_price_per_mtok=5.00)
    return Agent(config=config, retriever=FakeRetriever(), generator=FakeGenerator())


# fake Anthropic API: the real client and Tool Runner run, only the HTTP layer is replaced
def haiku_message(content: list[dict], stop_reason: str) -> dict:
    return {"id": "msg", "type": "message", "role": "assistant", "model": "claude-haiku-4-5",
            "content": content, "stop_reason": stop_reason, "stop_sequence": None,
            "usage": {"input_tokens": 1000, "output_tokens": 100}}


def tool_call(call_id: str, tool_input: dict) -> dict:
    return {"type": "tool_use", "id": call_id, "name": "search_clauses", "input": tool_input}


def fake_client(responses: list[dict], status_code: int = 200) -> Anthropic:
    replies = iter(responses)

    def handler(request: httpx.Request) -> httpx.Response:
        if status_code != 200:
            return httpx.Response(status_code, json={"type": "error", "error": {"type": "api_error", "message": "down"}})
        return httpx.Response(200, json=next(replies))

    return Anthropic(api_key="test-key", max_retries=0, http_client=httpx.Client(transport=httpx.MockTransport(handler)))


# testing the tools directly
def test_search_clauses_builds_cuad_question_and_records_search():
    agent = make_agent()
    tools, _, searches = agent._make_tools("Contract X")
    search_tool = tools[0]

    results = json.loads(search_tool.call({"category": "Governing Law", "detail_query": "Which law governs?"}))

    expected_question = CUAD_QUESTION_TEMPLATE.format(category="Governing Law", detail="Which law governs?")
    assert agent.retriever.calls == [{"question": expected_question, "title": "Contract X", "force_widen": False}]
    assert results == [{"text": "chunk A", "score": 0.5}]
    assert searches == [{"detail_query": "Which law governs?", "widen": False, "texts": ["chunk A"]}]


def test_collected_is_deduplicated_and_searches_has_one_entry_per_search():
    agent = make_agent()
    tools, collected, searches = agent._make_tools("Contract X")
    search_tool = tools[0]

    search_tool.call({"category": "Governing Law", "detail_query": "law"})
    search_tool.call({"category": "Governing Law", "detail_query": "law", "widen": True})

    assert collected == ["chunk A", "chunk B"]
    assert len(searches) == 2


def test_unknown_category_raises_without_searching():
    agent = make_agent()
    tools, _, searches = agent._make_tools("Contract X")

    with pytest.raises(ValueError, match="Unknown category"):
        tools[0].call({"category": "Not A Category"})
    assert agent.retriever.calls == []
    assert searches == []


def test_list_categories_returns_all_cuad_categories():
    agent = make_agent()
    tools, _, _ = agent._make_tools("Contract X")
    assert json.loads(tools[1].call({})) == CUAD_CATEGORIES


def test_cost_uses_price_per_million_tokens():
    agent = make_agent()
    assert agent._cost(input_tokens=1_000_000, output_tokens=0) == 1.00
    assert agent._cost(input_tokens=2000, output_tokens=200) == 0.003


# testing the whole loop with the fake Anthropic API
def test_answer_generates_from_collected_chunks():
    agent = make_agent()
    agent.client = fake_client([
        haiku_message([tool_call("t1", {"category": "Governing Law", "detail_query": "law"})], "tool_use"),
        haiku_message([tool_call("t2", {"category": "Governing Law", "detail_query": "law", "widen": True})], "tool_use"),
        haiku_message([{"type": "text", "text": "Found the governing law clause."}], "end_turn"),
    ])

    output = agent.answer("question", "Contract X")

    assert output["answer"] == "agent answer"
    assert output["contexts"] == ["chunk A", "chunk B"]
    assert output["fallback"] is False
    assert output["fallback_reason"] is None
    assert output["turns"] == 3
    assert output["hit_iteration_limit"] is False
    assert output["input_tokens"] == 3000
    assert output["output_tokens"] == 300
    assert output["cost_usd"] == 0.0045
    assert len(output["searches"]) == 2


def test_tool_error_is_sent_back_to_haiku_and_loop_continues():
    agent = make_agent()
    agent.client = fake_client([
        haiku_message([tool_call("t1", {"category": "Not A Category"})], "tool_use"),
        haiku_message([tool_call("t2", {"category": "Governing Law", "detail_query": "law"})], "tool_use"),
        haiku_message([{"type": "text", "text": "Found it."}], "end_turn"),
    ])

    output = agent.answer("question", "Contract X")

    assert output["fallback"] is False
    assert output["turns"] == 3
    assert len(output["searches"]) == 1


def test_answer_falls_back_to_baseline_when_api_fails():
    agent = make_agent()
    agent.client = fake_client([], status_code=500)

    output = agent.answer("question", "Contract X")

    assert output["answer"] == "baseline answer"
    assert output["contexts"] == ["baseline chunk"]
    assert output["fallback"] is True
    assert output["fallback_reason"] == "orchestrator_error: InternalServerError"
    assert output["turns"] == 0


def test_answer_falls_back_to_baseline_when_no_chunks_collected():
    agent = make_agent()
    agent.client = fake_client([haiku_message([{"type": "text", "text": "No search needed."}], "end_turn")])

    output = agent.answer("question", "Contract X")

    assert output["answer"] == "baseline answer"
    assert output["fallback"] is True
    assert output["fallback_reason"] == "no_chunks_collected"
    assert output["turns"] == 1


def test_iteration_limit_is_reported():
    agent = make_agent()
    agent.client = fake_client([
        haiku_message([tool_call(f"t{i}", {"category": "Governing Law", "detail_query": "law"})], "tool_use")
        for i in range(5)
    ])

    output = agent.answer("question", "Contract X")

    assert output["turns"] == 5
    assert output["hit_iteration_limit"] is True
    assert output["fallback"] is False
