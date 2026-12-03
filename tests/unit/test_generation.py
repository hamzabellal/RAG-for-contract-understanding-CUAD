from pathlib import Path

from src.components.generation import Generator
from src.components.prompts import PROMPT, REASONING_INSTRUCTION
from src.entity.config_entity import GenerationConfig

generator = Generator(config=None, retriever=None)

# testing _extract_answer function
def test_with_reasoning_prefix():
    raw = "Reasoning: the clause addresses termination.\nAnswer: Either party may terminate upon 30 days notice."
    assert generator._extract_answer(raw) == "Either party may terminate upon 30 days notice."

def test_without_answer_marker():
    raw = "Either party may terminate upon 30 days notice."
    assert generator._extract_answer(raw) == "Either party may terminate upon 30 days notice."

def test_strips_whitespace():
    raw = "Answer:   Either party may terminate.   "
    assert generator._extract_answer(raw) == "Either party may terminate."

def test_keeps_text_after_first_marker_only():
    raw = "Answer: first mention\nAnswer: second mention"
    assert generator._extract_answer(raw) == "first mention\nAnswer: second mention"

# testing generate_from_chunks and generate, with a fake LLM so no Ollama is needed
class FakeLLM:
    def __init__(self, reply: str):
        self.reply = reply
        self.prompt = None

    def complete(self, prompt: str) -> str:
        self.prompt = prompt
        return self.reply


class FakeRetriever:
    def __init__(self, chunks: list[str]):
        self.chunks = chunks

    def retrieve(self, question: str, title: str) -> list[str]:
        return self.chunks


def make_generator(use_reasoning: bool, reply: str, retriever=None) -> Generator:
    config = GenerationConfig(root_dir=Path("."), ollama_base_url="", llm_model_name="", request_timeout=0, temperature=0.0, use_reasoning=use_reasoning)
    gen = Generator(config=config, retriever=retriever)
    gen.llm = FakeLLM(reply)
    gen.prompt_template = PROMPT
    return gen


def test_generate_from_chunks_puts_chunks_in_prompt():
    gen = make_generator(use_reasoning=False, reply="Answer: clause A")
    output = gen.generate_from_chunks("Q?", ["chunk one", "chunk two"])
    assert "chunk one\n\nchunk two" in gen.llm.prompt
    assert output == {"answer": "clause A", "contexts": ["chunk one", "chunk two"]}


def test_generate_from_chunks_appends_reasoning_instruction():
    gen = make_generator(use_reasoning=True, reply="Reasoning: x\nAnswer: clause A")
    output = gen.generate_from_chunks("Q?", ["chunk one"])
    assert gen.llm.prompt.endswith(REASONING_INSTRUCTION)
    assert output["answer"] == "clause A"


def test_generate_uses_retrieved_chunks():
    gen = make_generator(use_reasoning=False, reply="Answer: clause A", retriever=FakeRetriever(["retrieved chunk"]))
    output = gen.generate("Q?", "some title")
    assert output["contexts"] == ["retrieved chunk"]
    assert "retrieved chunk" in gen.llm.prompt

