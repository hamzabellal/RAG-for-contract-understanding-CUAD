import os
from pathlib import Path

from src.constants import *
from src.entity.config_entity import *
from src.utils import create_directories, read_yaml


class ConfigurationManager:
    def __init__(self,
                 config_filepath = CONFIG_FILE_PATH,
                 params_filepath = PARAMS_FILE_PATH):
        self.config = read_yaml(config_filepath)
        self.params = read_yaml(params_filepath)

        create_directories([self.config.artifacts_root])

    def get_data_ingestion_config(self) -> DataIngestionConfig:
        config = self.config.data_ingestion

        create_directories([config.root_dir])

        data_ingestion_config = DataIngestionConfig(
            data_source = config.data_source,
            root_dir = Path(config.root_dir),
            full_data_dir = Path(config.full_data_dir),
            contracts = Path(config.contracts),
            cleaned_contracts = Path(config.cleaned_contracts)
        )

        return data_ingestion_config

    def get_chunking_config(self) -> ChunkingConfig:
        config = self.config.chunking
        params = self.params.chunking

        create_directories([config.root_dir])

        chunking_config = ChunkingConfig(
            root_dir = Path(config.root_dir),
            data_source = Path(config.data_source),
            chunks_path = Path(config.chunks_path),
            chunk_size = params.chunk_size,
            chunk_overlap = params.chunk_overlap,
            tokenizer_name = params.tokenizer
        )

        return chunking_config
    
    def get_embedding_config(self) -> EmbeddingIndexingConfig:
        config = self.config.embedding
        params = self.params.embedding

        create_directories([config.root_dir])

        embedding_config = EmbeddingIndexingConfig(
            root_dir = Path(config.root_dir),
            chunks_path = Path(config.chunks_path),
            qdrant_url = os.environ.get("QDRANT_URL", config.qdrant_url),
            collection_name = config.collection_name,
            embedding_model_name = params.embedding_model_name,
            sparse_model_name = params.sparse_model_name,
            report_path = Path(config.report_path)
        )

        return embedding_config

    def get_retrieval_config(self) -> RetrievalConfig:
        config = self.config.retrieval
        params = self.params.retrieval

        create_directories([config.root_dir])

        retrieval_config = RetrievalConfig(
            root_dir = Path(config.root_dir),
            chunks_path = Path(config.chunks_path),
            qdrant_url = os.environ.get("QDRANT_URL", config.qdrant_url),
            collection_name = config.collection_name,
            reranker_model_name = params.reranker_model_name,
            embedding_model_name = params.embedding_model_name,
            sparse_model_name = params.sparse_model_name,
            tier1_categories = params.tier1_categories,
            tier3_categories = params.tier3_categories,
            retrieve_top_k = params.retrieve_top_k,
            sparse_top_k = params.sparse_top_k,
            rerank_top_n = params.rerank_top_n,
            retrieve_top_k_tier3 = params.retrieve_top_k_tier3,
            sparse_top_k_tier3 = params.sparse_top_k_tier3,
            rerank_top_n_tier3 = params.rerank_top_n_tier3
        )

        return retrieval_config

    def get_generation_config(self, version: str | None = None) -> GenerationConfig:
        config = self.config.generation
        params = self.params.generation
        version = version or params.version
        recipe = self.params.generation_versions[version]

        create_directories([config.root_dir])

        generation_config = GenerationConfig(
            root_dir = Path(config.root_dir),
            ollama_base_url = os.environ.get("OLLAMA_BASE_URL", config.ollama_base_url),
            llm_model_name = recipe.llm_model_name,
            request_timeout = params.request_timeout,
            temperature = recipe.temperature,
            use_reasoning = recipe.use_reasoning,
            version = version,
            prompt_version = recipe.prompt_version,
            context_window = recipe.context_window,
            max_output_tokens = recipe.max_output_tokens,
            thinking = recipe.thinking,
            postprocess = recipe.postprocess
        )

        return generation_config

    def get_agent_config(self, version: str | None = None) -> AgentConfig:
        config = self.config.agent
        params = self.params.agent
        version = version or self.params.generation.version

        create_directories([config.root_dir])

        agent_config = AgentConfig(
            root_dir = Path(config.root_dir),
            positive_trajectories_path = Path(config.positive_trajectories_path),
            negative_trajectories_path = Path(config.negative_trajectories_path),
            positive_results_path = Path(config.positive_results_path.format(version=version)),
            negative_results_path = Path(config.negative_results_path.format(version=version)),
            orchestrator_model_name = params.orchestrator_model_name,
            max_iterations = params.max_iterations,
            max_tokens = params.max_tokens,
            input_price_per_mtok = params.input_price_per_mtok,
            output_price_per_mtok = params.output_price_per_mtok
        )

        return agent_config

    def get_evaluation_config(self) -> EvaluationConfig:
        config = self.config.evaluation
        params = self.params.evaluation

        create_directories([config.root_dir])

        evaluation_config = EvaluationConfig(
            root_dir = Path(config.root_dir),
            full_data_path = Path(config.full_data_path),
            positive_samples_path = Path(config.positive_samples_path),
            negative_samples_path = Path(config.negative_samples_path),
            positive_results_path = Path(config.positive_results_path),
            negative_results_path = Path(config.negative_results_path),
            ragas_scores_path = Path(config.ragas_scores_path),
            summary_global_path = Path(config.summary_global_path),
            summary_by_category_path = Path(config.summary_by_category_path),
            negative_report_path = Path(config.negative_report_path),
            mlflow_run_id_path = Path(config.mlflow_run_id_path),
            mlflow_tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", config.mlflow_tracking_uri),
            mlflow_experiment_name = config.mlflow_experiment_name,
            n_per_category_positive = params.n_per_category_positive,
            n_per_category_negative = params.n_per_category_negative,
            judge_model_name = params.judge_model_name,
            judge_embeddings_model_name = params.judge_embeddings_model_name,
            batch_size = params.batch_size,
            judge_input_price_per_mtok = params.judge_input_price_per_mtok,
            judge_output_price_per_mtok = params.judge_output_price_per_mtok,
            answer_metrics_path = Path(config.answer_metrics_path),
            judge_cache_path = Path(config.judge_cache_path),
            judge_usage_path = Path(config.judge_usage_path)
        )

        return evaluation_config

    def get_agent_evaluation_config(self, arm: str) -> EvaluationConfig:
        config = self.config.agent_evaluation
        arm_config = config.arms[arm]
        evaluation_config = self.config.evaluation
        evaluation_params = self.params.evaluation

        create_directories([arm_config.root_dir])

        agent_evaluation_config = EvaluationConfig(
            root_dir = Path(arm_config.root_dir),
            full_data_path = Path(evaluation_config.full_data_path),
            positive_samples_path = Path(evaluation_config.positive_samples_path),
            negative_samples_path = Path(evaluation_config.negative_samples_path),
            positive_results_path = Path(arm_config.positive_results_path),
            negative_results_path = Path(arm_config.negative_results_path),
            ragas_scores_path = Path(arm_config.ragas_scores_path),
            summary_global_path = Path(arm_config.summary_global_path),
            summary_by_category_path = Path(arm_config.summary_by_category_path),
            negative_report_path = Path(arm_config.negative_report_path),
            mlflow_run_id_path = Path(arm_config.mlflow_run_id_path),
            mlflow_tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", config.mlflow_tracking_uri),
            mlflow_experiment_name = config.mlflow_experiment_name,
            n_per_category_positive = evaluation_params.n_per_category_positive,
            n_per_category_negative = evaluation_params.n_per_category_negative,
            judge_model_name = evaluation_params.judge_model_name,
            judge_embeddings_model_name = evaluation_params.judge_embeddings_model_name,
            batch_size = evaluation_params.batch_size,
            judge_input_price_per_mtok = evaluation_params.judge_input_price_per_mtok,
            judge_output_price_per_mtok = evaluation_params.judge_output_price_per_mtok,
            answer_metrics_path = Path(arm_config.answer_metrics_path),
            judge_cache_path = Path(arm_config.judge_cache_path),
            judge_usage_path = Path(arm_config.judge_usage_path),
            seed_scores_path = Path(arm_config.seed_scores_path) if arm_config.seed_scores_path else None,
            generation_version = arm_config.generation_version
        )

        return agent_evaluation_config

    def get_api_config(self) -> ApiConfig:
        config = self.config.api

        create_directories([config.root_dir])

        api_config = ApiConfig(
            root_dir = Path(config.root_dir),
            feedback_db_host = os.environ.get("FEEDBACK_DB_HOST", config.feedback_db_host),
            feedback_db_port = int(os.environ.get("FEEDBACK_DB_PORT", config.feedback_db_port)),
            feedback_db_user = os.environ["POSTGRES_USER"],
            feedback_db_password = os.environ["POSTGRES_PASSWORD"],
            feedback_db_name = os.environ["POSTGRES_DB"],
            session_secret_key = os.environ["SESSION_SECRET_KEY"],
            bootstrap_admin_username = os.environ["BOOTSTRAP_ADMIN_USERNAME"],
            bootstrap_admin_password = os.environ["BOOTSTRAP_ADMIN_PASSWORD"]
        )

        return api_config

    def get_monitoring_config(self) -> MonitoringConfig:
        config = self.config.monitoring
        params = self.params.monitoring

        create_directories([config.root_dir])

        monitoring_config = MonitoringConfig(
            root_dir = Path(config.root_dir),
            mlflow_tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", config.mlflow_tracking_uri),
            mlflow_experiment_name = config.mlflow_experiment_name,
            feedback_window_days = params.feedback_window_days,
        )

        return monitoring_config

    def get_monitoring_evaluation_config(self) -> EvaluationConfig:
        config = self.config.monitoring
        params = self.params.monitoring

        evaluation_config = self.config.evaluation
        evaluation_params = self.params.evaluation

        create_directories([config.root_dir])
        
        monitoring_evaluation_config = EvaluationConfig(
            root_dir = Path(config.root_dir),
            full_data_path = Path(evaluation_config.full_data_path),
            positive_samples_path = Path(config.positive_samples_path),
            negative_samples_path = Path(config.negative_samples_path),
            positive_results_path = Path(config.positive_results_path),
            negative_results_path = Path(config.negative_results_path),
            ragas_scores_path = Path(config.ragas_scores_path),
            summary_global_path = Path(config.summary_global_path),
            summary_by_category_path = Path(config.summary_by_category_path),
            negative_report_path = Path(config.negative_report_path),
            mlflow_run_id_path = Path(config.mlflow_run_id_path),
            mlflow_tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", config.mlflow_tracking_uri),
            mlflow_experiment_name = config.drift_mlflow_experiment_name,
            n_per_category_positive = params.n_per_category_positive,
            n_per_category_negative = params.n_per_category_negative,
            judge_model_name = evaluation_params.judge_model_name,
            judge_embeddings_model_name = evaluation_params.judge_embeddings_model_name,
            batch_size = evaluation_params.batch_size,
            judge_input_price_per_mtok = evaluation_params.judge_input_price_per_mtok,
            judge_output_price_per_mtok = evaluation_params.judge_output_price_per_mtok,
            answer_metrics_path = Path(config.answer_metrics_path),
            judge_cache_path = Path(config.judge_cache_path),
            judge_usage_path = Path(config.judge_usage_path)
        )
        
        return monitoring_evaluation_config