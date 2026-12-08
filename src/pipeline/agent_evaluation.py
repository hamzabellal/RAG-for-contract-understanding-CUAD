import sys

from src.components.evaluation import Evaluator
from src.config.configuration import ConfigurationManager
from src.exception import CustomException
from src.logger import logging

STAGE_NAME = "AGENT EVALUATION"

class AgentEvaluationPipeline:
    def __init__(self):
        pass
    def main(self, arm: str):
        config = ConfigurationManager()
        evaluator = Evaluator(config.get_agent_evaluation_config(arm))
        return evaluator

if __name__ == "__main__":
    try:
        logging.info(f"stage {STAGE_NAME} started")
        for arm in ConfigurationManager().config.agent_evaluation.arms:
            evaluator = AgentEvaluationPipeline().main(arm)
            logging.info(f"evaluator ready for arm {arm}, results from {evaluator.evaluation_config.positive_results_path}")
        logging.info(f"stage {STAGE_NAME} completed\n")
    except Exception as e:
        raise CustomException(e, sys)