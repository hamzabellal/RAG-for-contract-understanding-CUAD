import json
import os
import sys
from pathlib import Path

from llama_index.llms.ollama import Ollama
from tqdm import tqdm

from src.components.answer_postprocessing import postprocess
from src.components.prompts import PROMPT_VERSIONS
from src.components.retrieval import Retrieval
from src.entity.config_entity import GenerationConfig
from src.exception import CustomException
from src.logger import logging
from src.utils import save_json

OLLAMA_COUNTS = {"prompt_tokens": "prompt_eval_count", "output_tokens": "eval_count"}
OLLAMA_DURATIONS = {"prompt_s": "prompt_eval_duration", "output_s": "eval_duration",
                    "load_s": "load_duration", "generation_s": "total_duration"}
SAMPLE_KEYS = ("title", "question", "category", "ground_truth")


class Generator:
    def __init__(self, config: GenerationConfig, retriever: Retrieval):
        self.generation_config = config
        self.retriever = retriever

    def _extract_answer(self, raw: str) -> str:
        return raw.split("Answer:", 1)[1].strip() if "Answer:" in raw else raw.strip()

    def _ollama_stats(self, response) -> dict:
        stats = getattr(response, "raw", None) or {}
        counts = {name: stats.get(key) for name, key in OLLAMA_COUNTS.items()}
        durations = {name: stats[key] / 1e9 if stats.get(key) is not None else None
                     for name, key in OLLAMA_DURATIONS.items()}
        return {**counts, **durations}

    def initiate_generation(self):
        logging.info("Preparing llm model and prompt setup for generation")
        try:
            config = self.generation_config
            options = {}
            if config.context_window is not None:
                options["context_window"] = config.context_window
            if config.max_output_tokens is not None:
                options["additional_kwargs"] = {"num_predict": config.max_output_tokens}
            if config.thinking is not None:
                options["thinking"] = config.thinking

            self.llm = Ollama(
                model = config.llm_model_name,
                base_url = config.ollama_base_url,
                request_timeout = config.request_timeout,
                temperature = config.temperature,
                **options
            )

            self.prompt_template, self.reasoning_instruction = PROMPT_VERSIONS[config.prompt_version]
        except Exception as e:
            raise CustomException(e, sys)

    def generate_from_chunks(self, question: str, chunks: list[str]) -> dict:
        logging.info("generating reponse...")
        prompt = self.prompt_template.format(context_str="\n\n".join(chunks), query_str=question)

        if self.generation_config.use_reasoning:
            idx = prompt.rfind("Answer:")
            prompt = prompt[:idx] + self.reasoning_instruction

        response = self.llm.complete(prompt)
        raw = str(response)
        answer = self._extract_answer(raw)
        output = {"answer": answer, "contexts": chunks, "raw": raw, **self._ollama_stats(response)}
        if self.generation_config.postprocess:
            output.update(postprocess(raw, answer, chunks))
        return output

    def generate(self, question: str, title: str) -> dict:
        retrieved_chunks = self.retriever.retrieve(question, title)
        return self.generate_from_chunks(question, retrieved_chunks)


    def run_batch(self, items: list[dict], output_path: Path) -> list[dict]:
        if os.path.exists(output_path):
            with open(output_path) as f:
                results = json.load(f)
            done = {(r["title"], r["question"]) for r in results}
        else:
            results, done = [], set()

        remaining = [r for r in items if (r["title"], r["question"]) not in done]
        logging.info(f"Batch processing: {len(results)} already done, {len(remaining)} remaining to process")

        for item in tqdm(remaining):
            try:
                output = self.generate(item["question"], item["title"])
            except Exception as e:
                output = {"answer": f"[ERROR: {type(e).__name__}: {e}]", "contexts": []}

            results.append({**item, "answer": output["answer"], "contexts": output["contexts"]})
            save_json(output_path, results)

        return results

    def run_batch_from_trajectories(self, trajectories: list[dict], output_path: Path) -> list[dict]:
        if os.path.exists(output_path):
            with open(output_path) as f:
                results = json.load(f)
            done = {(r["title"], r["question"]) for r in results}
        else:
            results, done = [], set()

        remaining = [t for t in trajectories if (t["title"], t["question"]) not in done]
        logging.info(f"Agent generation batch: {len(results)} already done, {len(remaining)} remaining to process")

        failed, skipped = 0, 0
        for item in tqdm(remaining):
            if not item["collected"]:
                skipped += 1
                logging.warning(f"skipped, the agent collected no chunks: {item['title']} | {item['category']}")
                continue
            try:
                output = self.generate_from_chunks(item["question"], item["collected"])
            except Exception as e:
                failed += 1
                logging.warning(f"not saved, will be retried on next run: {item['title']} | {item['category']} | {type(e).__name__}: {e}")
                continue

            sample = {k: item[k] for k in SAMPLE_KEYS if k in item}
            results.append({**sample, **output})
            save_json(output_path, results)

        if skipped:
            logging.warning(f"{skipped} questions skipped because the agent collected no chunks")
        if failed:
            logging.warning(f"{failed} questions failed and were not saved, rerun to retry them")
        return results