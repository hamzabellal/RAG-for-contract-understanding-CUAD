import json
import sys

from anthropic import Anthropic, beta_tool
from dotenv import load_dotenv

from src.components.agent_prompts import ORCHESTRATOR_SYSTEM_PROMPT
from src.components.generation import Generator
from src.components.retrieval import Retrieval
from src.constants import CUAD_CATEGORIES, CUAD_QUESTION_TEMPLATE
from src.entity.config_entity import AgentConfig
from src.exception import CustomException
from src.logger import logging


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
            results = self.retriever.retrieve_with_scores(question, title, force_widen=widen)
            for r in results:
                if r["text"] not in collected:
                    collected.append(r["text"])
            searches.append({"detail_query": detail_query, "widen": widen, "texts": [r["text"] for r in results]})
            return json.dumps(results)

        def list_categories() -> str:
            """List the CUAD clause categories accepted by search_clauses."""
            return json.dumps(CUAD_CATEGORIES)

        return [beta_tool(search_clauses), beta_tool(list_categories)], collected, searches

    def _cost(self, input_tokens: int, output_tokens: int) -> float:
        cost = (input_tokens * self.agent_config.input_price_per_mtok
                + output_tokens * self.agent_config.output_price_per_mtok) / 1_000_000
        return round(cost, 5)

    def orchestrate(self, question: str, title: str) -> dict:
        tools, collected, searches = self._make_tools(title)
        runner = self.client.beta.messages.tool_runner(
            model = self.agent_config.orchestrator_model_name,
            max_tokens = self.agent_config.max_tokens,
            system = ORCHESTRATOR_SYSTEM_PROMPT,
            tools = tools,
            messages = [{"role": "user", "content": question}],
            max_iterations = self.agent_config.max_iterations
        )

        turns, input_tokens, output_tokens, stop_reason = 0, 0, 0, None
        for message in runner:
            turns += 1
            input_tokens += message.usage.input_tokens
            output_tokens += message.usage.output_tokens
            stop_reason = message.stop_reason

            for block in message.content:
                if block.type == "tool_use":
                    logging.info(f"turn {turns}: haiku calls {block.name}({block.input})")

            tool_response = runner.generate_tool_call_response()
            if tool_response is not None:
                for result in tool_response["content"]:
                    if result.get("is_error"):
                        logging.warning(f"turn {turns}: tool error sent back to haiku: {result['content']}")

        logging.info(f"orchestration done: {turns} turns, {len(searches)} searches, {len(collected)} chunks collected")
        return {
            "collected": collected,
            "turns": turns,
            "hit_iteration_limit": stop_reason == "tool_use",
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cost_usd": self._cost(input_tokens, output_tokens),
            "searches": searches
        }

    def answer(self, question: str, title: str) -> dict:
        fallback_reason = None
        try:
            trace = self.orchestrate(question, title)
            if not trace["collected"]:
                fallback_reason = "no_chunks_collected"
        except Exception as e:
            logging.warning(f"orchestrator failed: {type(e).__name__}: {e}")
            trace = {"collected": [], "turns": 0, "hit_iteration_limit": False,
                     "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0, "searches": []}
            fallback_reason = f"orchestrator_error: {type(e).__name__}"

        if fallback_reason is None:
            output = self.generator.generate_from_chunks(question, trace["collected"])
        else:
            logging.warning(f"falling back to baseline retrieval ({fallback_reason})")
            output = self.generator.generate(question, title)

        return {
            "answer": output["answer"],
            "contexts": output["contexts"],
            "fallback": fallback_reason is not None,
            "fallback_reason": fallback_reason,
            "turns": trace["turns"],
            "hit_iteration_limit": trace["hit_iteration_limit"],
            "input_tokens": trace["input_tokens"],
            "output_tokens": trace["output_tokens"],
            "cost_usd": trace["cost_usd"],
            "searches": trace["searches"]
        }
