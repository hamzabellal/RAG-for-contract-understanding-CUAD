import sys

from src.components.agent import Agent
from src.config.configuration import ConfigurationManager
from src.exception import CustomException
from src.logger import logging
from src.pipeline.generation import GenerationPipeline

STAGE_NAME = "AGENT"

class AgentPipeline:
    def __init__(self):
        pass
    def main(self):
        generator = GenerationPipeline().main()
        config = ConfigurationManager()
        agent_config = config.get_agent_config()
        agent = Agent(agent_config, generator.retriever, generator)
        agent.initiate_agent()
        return agent

if __name__ == "__main__":
    try:
        logging.info(f"stage {STAGE_NAME} started")
        obj = AgentPipeline()
        agent = obj.main()

        title = "ADUROBIOTECH,INC_06_02_2020-EX-10.7-CONSULTING AGREEMENT"
        questions = [
            'Highlight the parts (if any) of this contract related to \"Agreement Date\" that should be reviewed by a lawyer. Details: The date of the contract',
            'Highlight the parts (if any) of this contract related to \"Termination\" that should be reviewed by a lawyer. Details: The termination clause of the contract'
        ]
        for question in questions:
            output = agent.answer(question, title)
            logging.info(f"test: { {k: v for k, v in output.items() if k != 'searches'} }")

        logging.info(f"stage {STAGE_NAME} completed")
    except Exception as e:
        raise CustomException(e, sys)