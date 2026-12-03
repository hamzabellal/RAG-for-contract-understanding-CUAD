import re
import sys

import pandas as pd
from llama_index.core import VectorStoreIndex
from llama_index.core.postprocessor import SentenceTransformerRerank
from llama_index.core.vector_stores import ExactMatchFilter, MetadataFilters
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

from src.entity.config_entity import RetrievalConfig
from src.exception import CustomException
from src.logger import logging
from src.utils import extract_category


class Retrieval:
    def __init__(self, config: RetrievalConfig):
        self.retrieval_config = config

    def strip_boilerplate(self, question: str) -> str:
        match = re.search(r'"([^"]+)"', question)
        category = match.group(0) if match else ""
        detail = question.split("Details: ", 1)[1] if "Details: " in question else ""
        return f"{category}. {detail}".strip()

    def initiate_retrieval(self):
        logging.info("preparing retrieval component")
        try:
            self.chunks_df = pd.read_parquet(self.retrieval_config.chunks_path)

            self.embed_model = HuggingFaceEmbedding(model_name=self.retrieval_config.embedding_model_name)
            self.reranker = SentenceTransformerRerank(model=self.retrieval_config.reranker_model_name,
                                                      top_n=self.retrieval_config.rerank_top_n)

            client = QdrantClient(url=self.retrieval_config.qdrant_url)
            vector_store = QdrantVectorStore(
                collection_name = self.retrieval_config.collection_name,
                client = client,
                enable_hybrid = True,
                fastembed_sparse_model = self.retrieval_config.sparse_model_name
            )
            self.index = VectorStoreIndex.from_vector_store(vector_store, embed_model = self.embed_model)

            logging.info("retrieval component ready")

        except Exception as e:
            raise CustomException(e, sys)

    def _get_tier1_chunk(self, title: str) -> str:
        logging.info(f"getting first chunk of document {title}")
        exact_contract = self.chunks_df[self.chunks_df["title"] == title].sort_values("chunk_index", ascending=True)
        return exact_contract.iloc[0]["text"]
    
    def _retrieve_and_rerank(self, question: str, title: str, category: str, force_widen: bool = False) -> list:
        widen = force_widen or category in self.retrieval_config.tier3_categories
        retrieve_top_k = self.retrieval_config.retrieve_top_k_tier3 if widen else self.retrieval_config.retrieve_top_k
        sparse_top_k = self.retrieval_config.sparse_top_k_tier3 if widen else self.retrieval_config.sparse_top_k
        rerank_top_n = self.retrieval_config.rerank_top_n_tier3 if widen else self.retrieval_config.rerank_top_n

        filters = MetadataFilters(filters=[ExactMatchFilter(key="title", value=title)])
        retriever = self.index.as_retriever(
            similarity_top_k = retrieve_top_k,
            sparse_top_k = sparse_top_k,
            vector_store_query_mode = "hybrid",
            filters = filters
        )
        logging.info("retrieving...")
        candidates = retriever.retrieve(question)

        self.reranker.top_n = rerank_top_n
        short_question = self.strip_boilerplate(question)
        logging.info("reranking...")
        return self.reranker.postprocess_nodes(candidates, query_str=short_question)

    def retrieve_with_scores(self, question: str, title: str, force_widen: bool = False) -> list[dict]:
        category = extract_category(question)
        logging.info("start retrieving and reranking")
        if category in self.retrieval_config.tier1_categories:
            return [{"text": self._get_tier1_chunk(title), "score": None}]
        reranked = self._retrieve_and_rerank(question, title, category, force_widen)
        return [{"text": n.get_content(), "score": round(float(n.score), 4)} for n in reranked]

    def retrieve(self, question: str, title: str) -> list[str]:
        return [chunk["text"] for chunk in self.retrieve_with_scores(question, title)]
