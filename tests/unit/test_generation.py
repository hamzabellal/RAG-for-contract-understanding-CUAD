from pathlib import Path

from src.components.answer_postprocessing import ABSTAIN_ANSWER
from src.components.generation import Generator
from src.components.prompts import (
    PROMPT,
    PROMPT_V2,
    REASONING_INSTRUCTION,
    REASONING_INSTRUCTION_V2,
)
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


def make_config(use_reasoning: bool = True, **versioned) -> GenerationConfig:
    return GenerationConfig(root_dir=Path("."), ollama_base_url="", llm_model_name="", request_timeout=0,
                            temperature=0.0, use_reasoning=use_reasoning, **versioned)


def make_generator(use_reasoning: bool, reply: str, retriever=None, **versioned) -> Generator:
    gen = Generator(config=make_config(use_reasoning, **versioned), retriever=retriever)
    gen.initiate_generation()
    gen.llm = FakeLLM(reply)
    return gen


# testing initiate_generation: the defaults keep the production behaviour, a version changes only what it sets
def test_defaults_keep_the_production_llm_and_prompt():
    gen = Generator(config=make_config(), retriever=None)
    gen.initiate_generation()
    assert gen.prompt_template is PROMPT and gen.reasoning_instruction is REASONING_INSTRUCTION
    assert gen.llm.context_window == -1 and gen.llm.additional_kwargs == {} and gen.llm.thinking is None


def test_versioned_config_sets_prompt_and_llm_options():
    gen = Generator(config=make_config(prompt_version="v2", context_window=8192, max_output_tokens=1536,
                                       thinking=False), retriever=None)
    gen.initiate_generation()
    assert gen.prompt_template is PROMPT_V2 and gen.reasoning_instruction is REASONING_INSTRUCTION_V2
    assert gen.llm.context_window == 8192 and gen.llm.additional_kwargs == {"num_predict": 1536}
    assert gen.llm.thinking is False


def test_generate_from_chunks_puts_chunks_in_prompt():
    gen = make_generator(use_reasoning=False, reply="Answer: clause A")
    output = gen.generate_from_chunks("Q?", ["chunk one", "chunk two"])
    assert "chunk one\n\nchunk two" in gen.llm.prompt
    assert output["answer"] == "clause A"
    assert output["contexts"] == ["chunk one", "chunk two"]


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

def test_without_postprocess_the_output_keys_are_unchanged():
    gen = make_generator(use_reasoning=True, reply="Reasoning: x\nAnswer: clause A")
    output = gen.generate_from_chunks("Q?", ["chunk one"])
    assert set(output) == {"answer", "contexts", "raw", "prompt_tokens", "output_tokens",
                           "prompt_s", "output_s", "load_s", "generation_s"}


CLAUSE = "Either party may terminate this Agreement upon thirty (30) days prior written notice to the other party."


def test_postprocess_grounds_the_answer_and_keeps_the_model_answer():
    gen = make_generator(use_reasoning=True, reply=f"Reasoning: x\nDecision: PRESENT\nAnswer: **{CLAUSE}**",
                         prompt_version="v2", postprocess=True)
    output = gen.generate_from_chunks("Q?", [f"1. Term. {CLAUSE}"])
    assert gen.llm.prompt.endswith(REASONING_INSTRUCTION_V2)
    assert output["answer"] == CLAUSE and output["model_answer"] == f"**{CLAUSE}**"
    assert output["decision"] == "PRESENT" and not output["overridden"]


def test_postprocess_enforces_an_absent_decision():
    gen = make_generator(use_reasoning=True, reply=f"Reasoning: x\nDecision: ABSENT\nAnswer: {CLAUSE}",
                         prompt_version="v2", postprocess=True)
    output = gen.generate_from_chunks("Q?", [f"1. Term. {CLAUSE}"])
    assert output["answer"] == ABSTAIN_ANSWER and output["overridden"]

# testing the raw reasoning and the Ollama stats returned by generate_from_chunks
class FakeOllamaResponse:
    def __init__(self, text: str, raw: dict):
        self.text = text
        self.raw = raw

    def __str__(self) -> str:
        return self.text


def test_generate_from_chunks_returns_raw_and_ollama_stats():
    gen = make_generator(use_reasoning=True, reply="")
    stats = {"prompt_eval_count": 900, "eval_count": 40, "prompt_eval_duration": 4_500_000_000,
             "eval_duration": 1_800_000_000, "load_duration": 150_000_000, "total_duration": 6_500_000_000}
    gen.llm.reply = FakeOllamaResponse("Reasoning: x\nAnswer: clause A", stats)
    output = gen.generate_from_chunks("Q?", ["chunk one"])
    assert output["raw"] == "Reasoning: x\nAnswer: clause A"
    assert output["prompt_tokens"] == 900 and output["output_tokens"] == 40
    assert output["prompt_s"] == 4.5 and output["output_s"] == 1.8
    assert output["load_s"] == 0.15 and output["generation_s"] == 6.5


def test_generate_from_chunks_without_stats_gives_none():
    gen = make_generator(use_reasoning=False, reply="Answer: clause A")
    output = gen.generate_from_chunks("Q?", ["chunk one"])
    assert output["prompt_tokens"] is None and output["generation_s"] is None


# testing run_batch_from_trajectories: agent chunks in, resumable, failures and empty contexts not saved
class ScriptedLLM:
    def __init__(self, fail_on: str | None = None):
        self.fail_on = fail_on
        self.prompts = []

    def complete(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if self.fail_on and self.fail_on in prompt:
            raise TimeoutError("ollama timeout")
        return "Reasoning: x\nAnswer: clause A"


def trajectory(name: str, collected: list[str]) -> dict:
    return {"title": f"contract {name}", "question": f"question {name}", "category": "Parties",
            "ground_truth": "gt", "collected": collected, "turns": 2, "transcript": []}


def test_batch_from_trajectories_uses_collected_chunks_and_keeps_sample_fields(tmp_path):
    gen = make_generator(use_reasoning=True, reply="")
    gen.llm = ScriptedLLM()
    results = gen.run_batch_from_trajectories([trajectory("a", ["agent chunk"])], tmp_path / "results.json")
    assert "agent chunk" in gen.llm.prompts[0]
    assert results[0]["contexts"] == ["agent chunk"]
    assert results[0]["answer"] == "clause A" and results[0]["raw"].startswith("Reasoning:")
    assert {"title", "question", "category", "ground_truth"} <= results[0].keys()
    assert "transcript" not in results[0] and "collected" not in results[0]


def test_batch_from_trajectories_resumes_from_saved_results(tmp_path):
    output_path = tmp_path / "results.json"
    gen = make_generator(use_reasoning=True, reply="")
    gen.llm = ScriptedLLM()
    gen.run_batch_from_trajectories([trajectory("a", ["chunk a"])], output_path)
    results = gen.run_batch_from_trajectories([trajectory("a", ["chunk a"]), trajectory("b", ["chunk b"])], output_path)
    assert len(gen.llm.prompts) == 2
    assert [r["title"] for r in results] == ["contract a", "contract b"]


def test_batch_from_trajectories_does_not_save_failures_or_empty_contexts(tmp_path):
    output_path = tmp_path / "results.json"
    gen = make_generator(use_reasoning=True, reply="")
    gen.llm = ScriptedLLM(fail_on="chunk b")
    items = [trajectory("a", ["chunk a"]), trajectory("b", ["chunk b"]), trajectory("c", [])]
    results = gen.run_batch_from_trajectories(items, output_path)
    assert [r["title"] for r in results] == ["contract a"]

    gen.llm = ScriptedLLM()
    results = gen.run_batch_from_trajectories(items, output_path)
    assert [r["title"] for r in results] == ["contract a", "contract b"]