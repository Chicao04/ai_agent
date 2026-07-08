"""
embeddings.py - Embedding Model Management

Hỗ trợ:
- Local embeddings (sentence-transformers) - MIỄN PHÍ, không cần API key
- OpenAI text-embedding-3-small / ada-002
- Google text-embedding-004

Embedding được dùng cho:
- Semantic search trong knowledge base
- RAG (Retrieval Augmented Generation)
- Long-term memory retrieval
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import numpy as np

from src.utils.logger import get_logger

if TYPE_CHECKING:
    from src.utils.config import Config

logger = get_logger(__name__)


# ── Abstract Base ──────────────────────────────────────────

class EmbeddingModel(ABC):
    """Abstract base class cho embedding models."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        """
        Tạo embeddings cho danh sách văn bản.
        
        Args:
            texts: Danh sách văn bản cần embed
            
        Returns:
            List of embedding vectors (float arrays)
        """
        ...

    def embed_single(self, text: str) -> list[float]:
        """Shortcut để embed một văn bản đơn lẻ."""
        return self.embed([text])[0]

    @staticmethod
    def cosine_similarity(v1: list[float], v2: list[float]) -> float:
        """Tính cosine similarity giữa hai vectors."""
        a = np.array(v1)
        b = np.array(v2)
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(np.dot(a, b) / (norm_a * norm_b))

    def find_most_similar(
        self,
        query: str,
        candidates: list[str],
        top_k: int = 3,
    ) -> list[tuple[str, float]]:
        """
        Tìm top_k văn bản tương tự nhất với query.
        
        Args:
            query: Câu query
            candidates: Danh sách văn bản để tìm
            top_k: Số kết quả trả về
            
        Returns:
            List of (text, similarity_score) sorted by similarity
        """
        query_embedding = self.embed_single(query)
        candidate_embeddings = self.embed(candidates)

        similarities = [
            (text, self.cosine_similarity(query_embedding, emb))
            for text, emb in zip(candidates, candidate_embeddings)
        ]

        return sorted(similarities, key=lambda x: x[1], reverse=True)[:top_k]


# ── Local Embedding (Sentence Transformers) ────────────────

class LocalEmbeddingModel(EmbeddingModel):
    """
    Embedding model local dùng sentence-transformers.
    Chạy offline, không cần API key.
    
    Model đề xuất:
    - all-MiniLM-L6-v2: 384 dims, nhanh, nhẹ
    - all-mpnet-base-v2: 768 dims, chính xác hơn
    - paraphrase-multilingual-MiniLM-L12-v2: Hỗ trợ tiếng Việt
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        super().__init__(model_name)
        self._model = None
        self._load_model()

    def _load_model(self) -> None:
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
            logger.info(f"Đang load embedding model: {self.model_name}...")
            self._model = SentenceTransformer(self.model_name)
            logger.info(f"Embedding model đã sẵn sàng: {self.model_name}")
        except ImportError:
            raise ImportError(
                "Cần cài sentence-transformers: pip install sentence-transformers"
            )

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not self._model:
            raise RuntimeError("Embedding model chưa được khởi tạo")

        embeddings = self._model.encode(texts, convert_to_numpy=True)
        return embeddings.tolist()


# ── OpenAI Embedding ───────────────────────────────────────

class OpenAIEmbeddingModel(EmbeddingModel):
    """Embedding dùng OpenAI text-embedding-3-small (1536 dims)."""

    def __init__(self, api_key: str, model_name: str = "text-embedding-3-small") -> None:
        super().__init__(model_name)
        try:
            from openai import OpenAI  # type: ignore
            self._client = OpenAI(api_key=api_key)
        except ImportError:
            raise ImportError("Cần cài openai: pip install openai")

    def embed(self, texts: list[str]) -> list[list[float]]:
        response = self._client.embeddings.create(
            model=self.model_name,
            input=texts,
        )
        return [item.embedding for item in response.data]


# ── Simple Vector Store ────────────────────────────────────

class SimpleVectorStore:
    """
    Vector store đơn giản in-memory với FAISS hoặc numpy fallback.
    Dùng cho knowledge base và long-term memory.
    """

    def __init__(self, embedding_model: EmbeddingModel) -> None:
        self.embedding_model = embedding_model
        self._texts: list[str] = []
        self._metadata: list[dict] = []
        self._embeddings: list[list[float]] = []

    def add(self, text: str, metadata: dict | None = None) -> int:
        """Thêm văn bản vào store. Trả về index."""
        embedding = self.embedding_model.embed_single(text)
        self._texts.append(text)
        self._metadata.append(metadata or {})
        self._embeddings.append(embedding)
        return len(self._texts) - 1

    def add_batch(self, texts: list[str], metadata: list[dict] | None = None) -> None:
        """Thêm nhiều văn bản cùng lúc."""
        embeddings = self.embedding_model.embed(texts)
        for i, (text, emb) in enumerate(zip(texts, embeddings)):
            meta = (metadata[i] if metadata else {}) or {}
            self._texts.append(text)
            self._metadata.append(meta)
            self._embeddings.append(emb)

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        """
        Tìm kiếm semantic top-k kết quả.
        
        Returns:
            List of dicts: {text, metadata, score}
        """
        if not self._embeddings:
            return []

        query_emb = self.embedding_model.embed_single(query)

        scores = [
            self.embedding_model.cosine_similarity(query_emb, emb)
            for emb in self._embeddings
        ]

        # Sort by score descending
        indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)

        results = []
        for idx in indices[:top_k]:
            results.append(
                {
                    "text": self._texts[idx],
                    "metadata": self._metadata[idx],
                    "score": scores[idx],
                }
            )

        return results

    def __len__(self) -> int:
        return len(self._texts)


# ── Factory ────────────────────────────────────────────────

def create_embedding_model(config: "Config") -> EmbeddingModel:
    """
    Factory function tạo embedding model theo config.
    
    Usage:
        from src.models import create_embedding_model
        model = create_embedding_model(config)
        embedding = model.embed_single("Hello world")
    """
    provider = config.embedding_provider
    model_name = config.embedding_model

    if provider == "local":
        return LocalEmbeddingModel(model_name)
    elif provider == "openai":
        return OpenAIEmbeddingModel(
            api_key=config.openai_api_key,
            model_name="text-embedding-3-small",
        )
    else:
        logger.warning(f"Provider '{provider}' chưa hỗ trợ, dùng local embedding")
        return LocalEmbeddingModel(model_name)
