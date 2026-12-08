import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
from anthropic import Anthropic, beta_tool
from dotenv import load_dotenv
from tqdm import tqdm

from src.components.agent_prompts import ORCHESTRATOR_SYSTEM_PROMPT
from src.components.generation import Generator
from src.components.retrieval import Retrieval
from src.constants import CUAD_CATEGORIES, CUAD_QUESTION_TEMPLATE
from src.entity.config_entity import AgentConfig
from src.exception import CustomException
from src.logger import logging
from src.utils import save_json


def summarize_trajectories(trajectories: list[dict]) -> dict:
    df = pd.DataFrame([{"cost_usd": t["cost_usd"], "turns": t["turns"], "searches": len(t["searches"]),
                        "orchestration_s": t["orchestration_s"]} for t in trajectories])
    return {
        "agent_questions": len(df),
        "agent_cost_usd": df["cost_usd"].sum(),
        "agent_cost_per_question_usd": df["cost_usd"].mean(),
        "agent_turns_mean": df["turns"].mean(),
        "agent_searches_mean": df["searches"].mean(),
        "agent_orchestration_p50_s": df["orchestration_s"].median(),
        "agent_orchestration_p95_s": df["orchestration_s"].quantile(0.95),
    }


class Agent:
    def __init__(self, config: AgentConfig, retriever: Retrieval, generator: Generator):
        self.agent_config = config
        self.retriever = retriever
        self.generator = generator

    def initiate_agent(self):
        logging.info("preparing claude orchestrator client")
        try:
            load_dotenv(override=True)
            self.client = Anthropic()
            logging.info("orchestrator client ready")
        except Exception as e:
            raise CustomException(e, sys)

    def _make_tools(self, title: str):
        collected = []
        searches = []
        retrieval_errors = []

        def search_clauses(category: str, detail_query: str = "", widen: bool = False) -> str:
            """Search the current contract for passages related to one CUAD clause category.

            Each result has a "text" and a "score". The score comes from a reranker: a higher score
            means the passage is more relevant. Compare scores with each other rather than against
            a fixed threshold. The score is null for "Document Name" and "Parties", which are read
            directly from the beginning of the contract instead of being searched.

            Args:
                category: Exact name of a CUAD category, as returned by list_categories.
                detail_query: What to look for within that category, e.g. the "Details" part of the user's question. Strongly recommended: without it the search relies on the category name alone and is much less precise.
                widen: Set to true to search a larger pool and return more passages. Use it when the first results look weak or off-topic.
            """
            if category not in CUAD_CATEGORIES:
                raise ValueError(f"Unknown category '{category}'. Call list_categories to get the valid names.")
            question = CUAD_QUESTION_TEMPLATE.format(category=category, detail=detail_query)
            start = time.perf_counter()
            try:
                results = self.retriever.retrieve_with_scores(question, title, force_widen=widen)
            except Exception as e:
                retrieval_errors.append(f"{type(e).__name__}: {e}")
                raise
            retrieval_s = round(time.perf_counter() - start, 2)
            for r in results:
                if r["text"] not in collected:
                    collected.append(r["text"])
            searches.append({
                "category": category,
                "detail_query": detail_query,
                "widen": widen,
                "texts": [r["text"] for r in results],
                "scores": [r["score"] for r in results],
                "retrieval_s": retrieval_s
            })
            return json.dumps(results)

        def list_categories() -> str:
            """List the CUAD clause categories accepted by search_clauses."""
            return json.dumps(CUAD_CATEGORIES)

        return [beta_tool(search_clauses), beta_tool(list_categories)], collected, searches, retrieval_errors

    def _cost(self, input_tokens: int, output_tokens: int) -> float:
        cost = (input_tokens * self.agent_config.input_price_per_mtok
                + output_tokens * self.agent_config.output_price_per_mtok) / 1_000_000
        return round(cost, 5)

    def orchestrate(self, question: str, title: str) -> dict:
        start = time.perf_counter()
        tools, collected, searches, retrieval_errors = self._make_tools(title)
        runner = self.client.beta.messages.tool_runner(
            model = self.agent_config.orchestrator_model_name,
            max_tokens = self.agent_config.max_tokens,
            system = ORCHESTRATOR_SYSTEM_PROMPT,
            tools = tools,
            messages = [{"role": "user", "content": question}],
            max_iterations = self.agent_config.max_iterations
        )

        turns, input_tokens, output_tokens, stop_reason, model = 0, 0, 0, None, None
        transcript = []
        for message in runner:
            turns += 1
            input_tokens += message.usage.input_tokens
            output_tokens += message.usage.output_tokens
            stop_reason = message.stop_reason
            model = message.model

            for block in message.content:
                if block.type == "tool_use":
                    logging.info(f"turn {turns}: haiku calls {block.name}({block.input})")

            tool_response = runner.generate_tool_call_response()
            errors = {}
            if tool_response is not None:
                errors = {r["tool_use_id"]: r["content"] for r in tool_response["content"] if r.get("is_error")}
            for error in errors.values():
                logging.warning(f"turn {turns}: tool error sent back to haiku: {error}")

            transcript.append({
                "turn": turns,
                "stop_reason": message.stop_reason,
                "text": " ".join(block.text for block in message.content if block.type == "text"),
                "tool_calls": [{"name": block.name, "input": block.input, "error": errors.get(block.id)}
                               for block in message.content if block.type == "tool_use"],
                "input_tokens": message.usage.input_tokens,
                "output_tokens": message.usage.output_tokens
            })

        orchestration_s = round(time.perf_counter() - start, 2)
        logging.info(f"orchestration done: {turns} turns, {len(searches)} searches, {len(collected)} chunks collected in {orchestration_s}s")
        return {
            "collected": collected,
            "turns": turns,
            "hit_iteration_limit": stop_reason == "tool_use",
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cost_usd": self._cost(input_tokens, output_tokens),
            "orchestration_s": orchestration_s,
            "orchestrator_model": model,
            "retrieval_errors": retrieval_errors,
            "searches": searches,
            "transcript": transcript
        }

    def answer(self, question: str, title: str) -> dict:
        fallback_reason = None
        try:
            trace = self.orchestrate(question, title)
            if not trace["collected"]:
                fallback_reason = "no_chunks_collected"
        except Exception as e:
            logging.warning(f"orchestrator failed: {type(e).__name__}: {e}")
            trace = {"collected": [], "turns": 0, "hit_iteration_limit": False, "input_tokens": 0,
                     "output_tokens": 0, "cost_usd": 0.0, "orchestration_s": None, "orchestrator_model": None,
                     "retrieval_errors": [], "searches": [], "transcript": []}
            fallback_reason = f"orchestrator_error: {type(e).__name__}"

        if fallback_reason is None:
            output = self.generator.generate_from_chunks(question, trace["collected"])
        else:
            logging.warning(f"falling back to baseline retrieval ({fallback_reason})")
            output = self.generator.generate(question, title)

        agent_trace = {k: v for k, v in trace.items() if k != "collected"}
        return {
            "answer": output["answer"],
            "contexts": output["contexts"],
            "fallback": fallback_reason is not None,
            "fallback_reason": fallback_reason,
            **agent_trace
        }

    def run_orchestration_batch(self, items: list[dict], output_path: Path) -> list[dict]:
        if os.path.exists(output_path):
            with open(output_path) as f:
                results = json.load(f)
            done = {(r["title"], r["question"]) for r in results}
        else:
            results, done = [], set()

        remaining = [r for r in items if (r["title"], r["question"]) not in done]
        logging.info(f"Orchestration batch: {len(results)} already done, {len(remaining)} remaining to process")

        failed = 0
        for item in tqdm(remaining):
            try:
                trace = self.orchestrate(item["question"], item["title"])
                if trace["retrieval_errors"]:
                    raise RuntimeError(f"retrieval failed during orchestration: {trace['retrieval_errors']}")
            except Exception as e:
                failed += 1
                logging.warning(f"not saved, will be retried on next run: {item['title']} | {item['category']} | {type(e).__name__}: {e}")
                continue

            status = "ok" if trace["collected"] else "no_chunks_collected"
            results.append({**item, "status": status, "run_at": datetime.now().isoformat(timespec="seconds"), **trace})
            save_json(output_path, results)

        if failed:
            logging.warning(f"{failed} questions failed and were not saved, rerun to retry them")
        return results
