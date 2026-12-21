import argparse
import json
import sys

from dotenv import load_dotenv

from src.components.agent import summarize_trajectories
from src.components.agent_prompts import ORCHESTRATOR_SYSTEM_PROMPT
from src.config.configuration import ConfigurationManager
from src.exception import CustomException
from src.logger import logging
from src.pipeline.agent import AgentPipeline
from src.pipeline.agent_evaluation import AgentEvaluationPipeline
from src.pipeline.agent_generation import AgentGenerationPipeline
from src.pipeline.chunking import ChunkingPipeline
from src.pipeline.data_ingestion import DataIngestionPipeline
from src.pipeline.drift_monitoring import DriftMonitoringPipeline
from src.pipeline.embedding_indexing import EmbeddingIndexingPipeline
from src.pipeline.eval_samples import EvalSamplesPipeline
from src.pipeline.evaluation import EvaluationPipeline
from src.pipeline.feedback_monitor import FeedbackMonitorPipeline
from src.pipeline.generation import GenerationPipeline

load_dotenv()

def run_data_ingestion():
    DataIngestionPipeline().main()


def run_chunking():
    ChunkingPipeline().main()


def run_embedding_indexing():
    EmbeddingIndexingPipeline().main()


def run_eval_samples():
    EvalSamplesPipeline().main()


def run_generation():
    positive_samples, negative_samples = EvalSamplesPipeline().main()
    generator = GenerationPipeline().main()
    config = ConfigurationManager()
    evaluation_config = config.get_evaluation_config()
    generator.run_batch(positive_samples, evaluation_config.positive_results_path)
    generator.run_batch(negative_samples, evaluation_config.negative_results_path)


def run_agent_orchestration():
    positive_samples, negative_samples = EvalSamplesPipeline().main()
    agent = AgentPipeline().main()
    agent_config = ConfigurationManager().get_agent_config()
    agent.run_orchestration_batch(positive_samples, agent_config.positive_trajectories_path)
    agent.run_orchestration_batch(negative_samples, agent_config.negative_trajectories_path)

def run_agent_generation(version: str | None = None):
    generator = AgentGenerationPipeline().main(version)
    agent_config = ConfigurationManager().get_agent_config(generator.generation_config.version)
    for trajectories_path, results_path in [
        (agent_config.positive_trajectories_path, agent_config.positive_results_path),
        (agent_config.negative_trajectories_path, agent_config.negative_results_path),
    ]:
        with open(trajectories_path) as f:
            trajectories = json.load(f)
        generator.run_batch_from_trajectories(trajectories, results_path)

def run_evaluation():
    evaluator = EvaluationPipeline().main()
    evaluator.run()

def run_agent_evaluation(arm: str | None = None):
    config_manager = ConfigurationManager()
    arms = config_manager.config.agent_evaluation.arms
    agent_config = config_manager.get_agent_config()
    trajectories = []
    for path in [agent_config.positive_trajectories_path, agent_config.negative_trajectories_path]:
        with open(path) as f:
            trajectories += json.load(f)
    agent_extras = {
        "extra_params": {f"agent.{k}": v for k, v in vars(agent_config).items()},
        "extra_metrics": summarize_trajectories(trajectories),
        "prompts": {"orchestrator_system_prompt": ORCHESTRATOR_SYSTEM_PROMPT},
    }
    for name in [arm] if arm else list(arms):
        evaluator = AgentEvaluationPipeline().main(name)
        config = evaluator.evaluation_config
        with open(config.positive_results_path) as f:
            positive_results = json.load(f)
        with open(config.negative_results_path) as f:
            negative_results = json.load(f)
        evaluator.track(positive_results, negative_results, run_name=name, tags={"arm": name},
                        **(agent_extras if arms[name].agent else {}))

def run_feedback_monitor():
    FeedbackMonitorPipeline().main()

def run_drift_monitoring():
    DriftMonitoringPipeline().main()


PIPELINE_STAGES = {
    "data_ingestion": run_data_ingestion,
    "chunking": run_chunking,
    "embedding_indexing": run_embedding_indexing,
    "eval_samples": run_eval_samples,
    "generation": run_generation,
    "agent_orchestration": run_agent_orchestration,
    "agent_generation": run_agent_generation,
    "evaluation": run_evaluation,
    "agent_evaluation": run_agent_evaluation,
}

OPERATIONAL_STAGES = {
    "feedback_monitor": run_feedback_monitor,
    "drift_monitoring_evaluation": run_drift_monitoring,
}

STAGES = {**PIPELINE_STAGES, **OPERATIONAL_STAGES}

def run_stage(name, **options):
    logging.info(f"stage {name} started")
    try:
        STAGES[name](**options)
    except Exception as e:
        raise CustomException(e, sys)
    logging.info(f"stage {name} completed\n\n")


def main():
    parser = argparse.ArgumentParser(description="Run the CUAD RAG pipeline")
    parser.add_argument("stage", nargs="?", choices=list(STAGES), help="stage to run; omit to run all stages in order")
    parser.add_argument("--generation-version", help="generation version for agent_generation (default: generation.version)")
    parser.add_argument("--arm", help="arm for agent_evaluation (default: all arms)")
    args = parser.parse_args()
    if args.generation_version and args.stage != "agent_generation":
        parser.error("--generation-version only applies to the agent_generation stage")
    if args.arm and args.stage != "agent_evaluation":
        parser.error("--arm only applies to the agent_evaluation stage")

    if args.generation_version:
        run_stage(args.stage, version=args.generation_version)
        return
    if args.arm:
        run_stage(args.stage, arm=args.arm)
        return
    stages = [args.stage] if args.stage else list(PIPELINE_STAGES)
    for name in stages:
        run_stage(name)


if __name__ == "__main__":
    main()
