import hashlib
import json
import os
import sys
from collections import Counter

import mlflow
import pandas as pd
import ragas
from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from llama_index.embeddings.ollama import OllamaEmbedding
from mlflow import MlflowClient
from ragas.cost import get_token_usage_for_anthropic
from ragas.embeddings import LlamaIndexEmbeddingsWrapper
from ragas.evaluation import EvaluationDataset, evaluate
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    answer_correctness,
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)
from ragas.run_config import RunConfig

from src.components.answer_metrics import load_gt_segments, score_answer
from src.components.generation import Generator
from src.components.prompts import PROMPT_VERSIONS
from src.config.configuration import ConfigurationManager
from src.entity.config_entity import EvaluationConfig
from src.exception import CustomException
from src.logger import logging
from src.utils import clean_content, extract_category, save_json

JUDGE_CACHE_VERSION = 1
METRICS = [faithfulness, answer_relevancy, context_precision, context_recall, answer_correctness]
METRIC_NAMES = [metric.name for metric in METRICS]
JUDGE_INPUTS = ["user_input", "response", "retrieved_contexts", "reference"]
PLUMBING_SUFFIXES = ("_path", "_dir", "_url", "_uri")
DATA_PATHS = ["full_data_path", "positive_samples_path", "negative_samples_path",
              "positive_results_path", "negative_results_path", "seed_scores_path"]


class ChatAnthropicNoTemp(ChatAnthropic):
    def __setattr__(self, name, value):
        if name == "temperature":
            return
        super().__setattr__(name, value)


def load_json(path, default):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return default

def fingerprint(text: str) -> str:
    return hashlib.md5(text.encode()).hexdigest()[:12]


def file_fingerprint(path) -> str | None:
    if not path or not os.path.exists(path):
        return None
    digest = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def generation_prompts(prompt_version: str) -> dict:
    template, reasoning = PROMPT_VERSIONS[prompt_version]
    return {"generation_prompt": template.template, "reasoning_instruction": reasoning}


def drop_plumbing(params: dict) -> dict:
    kept_data_paths = {f"evaluation.{name}" for name in DATA_PATHS}
    return {name: value for name, value in params.items()
            if not name.endswith(PLUMBING_SUFFIXES) or name in kept_data_paths}


def generation_latency(results: list[dict]) -> dict:
    times = pd.Series([r["generation_s"] for r in results if r.get("generation_s") is not None], dtype=float)
    if times.empty:
        return {}
    return {"generation_p50_s": times.median(), "generation_p95_s": times.quantile(0.95)}


class Evaluator:
    def __init__(self, config: EvaluationConfig, generator: Generator = None):
        self.evaluation_config = config
        self.generator = generator

    def stratified_samples(self, pool: pd.DataFrame, n_samples: int) -> pd.DataFrame:
        groups = [
            group.sample(min(len(group), n_samples), random_state=42)
            for _, group in pool.groupby("category")
        ]
        return pd.concat(groups, ignore_index=True)


    def build_eval_samples(self) -> tuple[list[dict], list[dict]]:
        logging.info("building evaluation samples...")
        try:
            pos_path = self.evaluation_config.positive_samples_path
            neg_path = self.evaluation_config.negative_samples_path

            if os.path.exists(pos_path) and os.path.exists(neg_path):
                with open(pos_path) as f:
                    positive_samples = json.load(f)
                with open(neg_path) as f:
                    negative_samples = json.load(f)
                logging.info(f"loaded existing evaluation samples : {len(positive_samples)} positive, {len(negative_samples)} negative")
                return positive_samples, negative_samples

            df = pd.read_json(self.evaluation_config.full_data_path, lines=True, compression="gzip")
            df["category"] = df["question"].apply(extract_category)
            df["answer_text"] = df["answers"].apply(lambda x: x["text"])

            grouped = (df.groupby(["title", "question", "category"])["answer_text"].apply(
                lambda lists: [item for sublist in lists for item in sublist]
            ).reset_index())

            positive_pool = grouped[grouped["answer_text"].str.len() > 0]
            negative_pool = grouped[grouped["answer_text"].str.len() == 0]

            positive_df = self.stratified_samples(positive_pool, self.evaluation_config.n_per_category_positive)
            negative_df = self.stratified_samples(negative_pool, self.evaluation_config.n_per_category_negative)

            positive_df["clean_answer_text"] = positive_df["answer_text"].apply(lambda x: [clean_content(ans) for ans in x])

            positive_samples = [
                {
                    "title": row["title"],
                    "question": row["question"],
                    "category": row["category"],
                    "ground_truth": " ".join(row["clean_answer_text"])
                }
                for _, row in positive_df.iterrows()
            ]
            negative_samples = [
                {
                    "title": row["title"],
                    "question": row["question"],
                    "category": row["category"]
                }
                for _, row in negative_df.iterrows()
            ]
            save_json(pos_path, positive_samples)
            save_json(neg_path, negative_samples)
            logging.info(f"evaluation samples built and saved : {len(positive_samples)} positive, {len(negative_samples)} negative")
            return positive_samples, negative_samples
        
        except Exception as e:
            raise CustomException(e, sys)

    def initiate_evaluation(self):
        logging.info("preparing ragas judge")
        try:
            load_dotenv(override=True)

            claude_llm = ChatAnthropicNoTemp(model=self.evaluation_config.judge_model_name, max_tokens=4096)
            self.ragas_llm = LangchainLLMWrapper(claude_llm)

            judge_embed_model = OllamaEmbedding(model_name=self.evaluation_config.judge_embeddings_model_name)
            self.ragas_embeddings = LlamaIndexEmbeddingsWrapper(judge_embed_model)

            self.metrics = METRICS
            self.run_config = RunConfig(
                timeout = 180,
                max_workers = 4
            )

            logging.info("ragas judge ready")
        except Exception as e:
            raise CustomException(e, sys)

    def judge_key(self, sample: dict) -> str:
        payload = {
            "cache_version": JUDGE_CACHE_VERSION,
            "ragas_version": ragas.__version__,
            "judge_model": self.evaluation_config.judge_model_name,
            "embeddings_model": self.evaluation_config.judge_embeddings_model_name,
            "metrics": METRIC_NAMES,
            **{name: sample[name] for name in JUDGE_INPUTS},
        }
        return hashlib.md5(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    def seed_judge_cache(self, cache: dict) -> int:
        seed_rows = load_json(self.evaluation_config.seed_scores_path, [])
        added = 0
        for row in seed_rows:
            key = self.judge_key(row)
            if key not in cache:
                cache[key] = {name: row[name] for name in METRIC_NAMES}
                added += 1
        logging.info(f"judge cache seeded with {added} scores from {self.evaluation_config.seed_scores_path}")
        return added

    def evaluate_positive(self, results: list[dict]):
        logging.info("starting ragas evaluation")
        try:
            config = self.evaluation_config
            clean_results = [r for r in results if not r["answer"].startswith("[ERROR")]
            logging.info(f"{len(clean_results)} usable after removing errors({len(results) - len(clean_results)} errors)")

            samples = [
                {"user_input": r["question"], "response": r["answer"], "retrieved_contexts": r["contexts"], "reference": r["ground_truth"]}
                for r in clean_results
            ]
            keys = [self.judge_key(s) for s in samples]

            cache = load_json(config.judge_cache_path, {})
            if config.seed_scores_path:
                self.seed_judge_cache(cache)
            save_json(config.judge_cache_path, cache)

            usage = load_json(config.judge_usage_path, {"judged_total": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0, "batches": []})
            save_json(config.judge_usage_path, usage)
            usage_before = {name: usage[name] for name in ["input_tokens", "output_tokens", "cost_usd"]}
            to_judge = list(dict.fromkeys(k for k in keys if k not in cache))
            from_cache = len(keys) - sum(k in to_judge for k in keys)
            logging.info(f"judge cache: {from_cache} scores reused, {len(to_judge)} samples to judge")

            sample_by_key = dict(zip(keys, samples))
            batch_size = config.batch_size
            n_batches = (len(to_judge) - 1) // batch_size + 1 if to_judge else 0

            for b, start in enumerate(range(0, len(to_judge), batch_size), 1):
                batch_keys = to_judge[start:start + batch_size]
                logging.info(f"ragas batch {b}/{n_batches} ({len(batch_keys)} examples)...")

                rs = evaluate(
                    dataset = EvaluationDataset.from_list([sample_by_key[k] for k in batch_keys]),
                    llm = self.ragas_llm,
                    embeddings = self.ragas_embeddings,
                    metrics = self.metrics,
                    run_config = self.run_config,
                    token_usage_parser = get_token_usage_for_anthropic
                )
                batch_scores = rs.to_pandas()[METRIC_NAMES].to_dict(orient="records")
                for key, scores in zip(batch_keys, batch_scores):
                    cache[key] = scores
                save_json(config.judge_cache_path, cache)

                tokens = rs.total_tokens()
                cost = tokens.cost(config.judge_input_price_per_mtok / 1e6, config.judge_output_price_per_mtok / 1e6)
                usage["batches"].append({"size": len(batch_keys), "input_tokens": tokens.input_tokens, "output_tokens": tokens.output_tokens, "cost_usd": cost})
                usage["judged_total"] += len(batch_keys)
                usage["input_tokens"] += tokens.input_tokens
                usage["output_tokens"] += tokens.output_tokens
                usage["cost_usd"] += cost
                save_json(config.judge_usage_path, usage)

                available = pd.DataFrame([cache[k] for k in keys if k in cache])
                step = start + len(batch_keys)
                mlflow.log_metrics({f"running_{name}": available[name].mean() for name in METRIC_NAMES}, step=step)
                mlflow.log_metrics({f"judge_{name}": usage[name] - before for name, before in usage_before.items()}, step=step)

            score_rows = [
                {"title": r["title"], "category": r["category"], **sample, **cache[key]}
                for r, sample, key in zip(clean_results, samples, keys)
            ]
            save_json(config.ragas_scores_path, score_rows)

            df_scores = pd.DataFrame(score_rows)
            summary_global = df_scores[METRIC_NAMES].mean().to_dict()
            summary_by_category = df_scores.groupby("category")[METRIC_NAMES].mean().reset_index().to_dict(orient="records")

            save_json(config.summary_global_path, summary_global)
            save_json(config.summary_by_category_path, summary_by_category)
            logging.info(f"ragas evaluation completed and saved at {config.ragas_scores_path}")

            judge_report = {
                "from_cache": from_cache,
                "judged_now": len(to_judge),
                **{name: usage[name] - before for name, before in usage_before.items()},
                "judged_total": usage["judged_total"],
                "cost_usd_total": usage["cost_usd"],
            }
            return df_scores, summary_global, summary_by_category, judge_report

        except Exception as e:
            raise CustomException(e, sys)

    def evaluate_negative(self, results: list[dict]):
        outcomes = [
            "error" if r["answer"].startswith("[ERROR") else score_answer("negative", r["answer"], r["contexts"])["outcome"]
            for r in results
        ]
        counts = Counter(outcomes)
        total_classifiable = counts["true_negative"] + counts["false_positive"] + counts["mixed"]
        fp_rate = counts["false_positive"] / total_classifiable if total_classifiable else 0.0

        report = {
            "true_negative" : counts["true_negative"],
            "false_positive" : counts["false_positive"],
            "mixed" : counts["mixed"],
            "error" : counts["error"],
            "false_positive_rate" : fp_rate
        }
        logging.info(f"false positive rate : {fp_rate:.4f} ({counts['false_positive']}/{total_classifiable})")
        save_json(self.evaluation_config.negative_report_path, report)
        logging.info(f"negative samples evaluation are saved at {self.evaluation_config.negative_report_path}")
        return report

    def evaluate_answers(self, results: list[dict]) -> dict:
        segments = load_gt_segments(self.evaluation_config.full_data_path)
        rows = [
            {"outcome": "error", "quote": None} if r["answer"].startswith("[ERROR")
            else score_answer("positive", r["answer"], r["contexts"], segments.get((r["title"], r["question"]), []))
            for r in results
        ]
        outcomes = Counter(row["outcome"] for row in rows)
        quotes = Counter(row["quote"] for row in rows if row["quote"])
        report = {
            "n_positive": len(rows),
            "correct_rate": outcomes["correct"] / len(rows) if rows else 0.0,
            **{f"outcome_{name}": outcomes[name] for name in
               ["correct", "missed", "wrong_passage", "uncertain", "gt_not_in_context", "mixed", "error"]},
            **{f"quote_{name}": quotes[name] for name in ["exact", "formatting", "altered"]},
        }
        save_json(self.evaluation_config.answer_metrics_path, report)
        logging.info(f"answer metrics saved at {self.evaluation_config.answer_metrics_path}")
        return report

    def start_mlflow_run(self, run_name: str | None = None):
        config = self.evaluation_config
        mlflow.set_tracking_uri(config.mlflow_tracking_uri)

        try:
            client = MlflowClient()
            client.search_experiments(max_results=1)
        except Exception as e:
            raise CustomException(e, sys)

        mlflow.set_experiment(config.mlflow_experiment_name)

        run_id_path = config.mlflow_run_id_path
        if os.path.exists(run_id_path):
            with open(run_id_path) as f:
                run_id = json.load(f)["run_id"]
            try:
                mlflow.start_run(run_id=run_id)
                logging.info(f"resuming mlflow run {run_id}")
                return
            except Exception:
                logging.info(f"could not resume mlflow run {run_id}, start a new one")

        active_run = mlflow.start_run(run_name=run_name)
        save_json(run_id_path, {"run_id": active_run.info.run_id})
        logging.info(f"started new mlflow run {active_run.info.run_id}")

    def track(self, positive_results: list[dict], negative_results: list[dict],
              run_name: str | None = None, tags: dict | None = None, extra_params: dict | None = None,
              extra_metrics: dict | None = None, prompts: dict | None = None) -> dict:
        self.start_mlflow_run(run_name)
        config = self.evaluation_config
        config_manager = ConfigurationManager()
        generation_config = config_manager.get_generation_config(config.generation_version)
        prompts = {**generation_prompts(generation_config.prompt_version), **(prompts or {})}

        def prefixed(prefix, config_obj):
            return {f"{prefix}.{k}": v for k, v in vars(config_obj).items()}

        params = {}
        params.update(prefixed("chunking", config_manager.get_chunking_config()))
        params.update(prefixed("embedding", config_manager.get_embedding_config()))
        params.update(prefixed("retrieval", config_manager.get_retrieval_config()))
        params.update(prefixed("generation", generation_config))
        params.update(prefixed("evaluation", self.evaluation_config))
        params.update(extra_params or {})
        params.update({"judge.cache_version": JUDGE_CACHE_VERSION, "judge.ragas_version": ragas.__version__})
        params = drop_plumbing(params)
        params.update({f"data.{name.removesuffix('_path')}_md5": file_fingerprint(getattr(config, name)) for name in DATA_PATHS})
        params.update({f"prompts.{name}_md5": fingerprint(text) for name, text in prompts.items()})
        mlflow.log_params(params)
        mlflow.set_tags(tags or {})
        for name, text in prompts.items():
            mlflow.log_text(text, f"prompts/{name}.txt")

        self.initiate_evaluation()
        _, summary_global, _, judge_report = self.evaluate_positive(positive_results)
        negative_report = self.evaluate_negative(negative_results)
        answer_report = self.evaluate_answers(positive_results)

        mlflow.log_metrics(summary_global)
        mlflow.log_metric("false_positive_rate", negative_report["false_positive_rate"])
        mlflow.log_metrics({f"negative_{k}": v for k, v in negative_report.items() if k != "false_positive_rate"})
        mlflow.log_metrics(answer_report)
        mlflow.log_metrics({f"judge_{k}": v for k, v in judge_report.items()}, step=judge_report["judged_now"])
        mlflow.log_metrics(generation_latency(positive_results + negative_results))
        mlflow.log_metrics(extra_metrics or {})
        mlflow.set_tag("ragas_rejudged", str(judge_report["judged_now"] > 0).lower())

        for path in [config.summary_by_category_path, config.ragas_scores_path, config.answer_metrics_path, config.judge_usage_path]:
            if os.path.exists(path):
                mlflow.log_artifact(path)

        mlflow.end_run()
        config.mlflow_run_id_path.unlink(missing_ok=True)

        report = {
            "positive": summary_global,
            "negative": negative_report,
            "answers": answer_report,
            "judge": judge_report,
        }
        logging.info(f"evaluation completed. Summary: {report}")
        return report

    def run(self) -> dict:
        positive_samples, negative_samples = self.build_eval_samples()

        positive_results = self.generator.run_batch(positive_samples, self.evaluation_config.positive_results_path)
        negative_results = self.generator.run_batch(negative_samples, self.evaluation_config.negative_results_path)

        return self.track(positive_results, negative_results)