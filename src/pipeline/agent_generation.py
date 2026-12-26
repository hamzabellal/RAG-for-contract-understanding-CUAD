import sys

from src.components.generation import Generator
from src.config.configuration import ConfigurationManager
from src.exception import CustomException
from src.logger import logging

STAGE_NAME = "AGENT GENERATION"

class AgentGenerationPipeline:
    def __init__(self):
        pass
    def main(self, version: str | None = None):
        config = ConfigurationManager()
        generator = Generator(config.get_generation_config(version), retriever=None)
        generator.initiate_generation()
        return generator

if __name__ == "__main__":
    try:
        logging.info(f"stage {STAGE_NAME} started")
        generator = AgentGenerationPipeline().main()
        logging.info(f"generator ready with {generator.generation_config.llm_model_name}, no retriever needed")
        logging.info(f"stage {STAGE_NAME} completed\n")
    except Exception as e:
        raise CustomException(e, sys)