"""
Infrastructure — FAISS Vector Store for semantic search.
"""

import os
import pickle
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
import faiss


class VectorStore:
    """FAISS-based vector store for facility text embeddings."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", cache_dir: str = ".cache"):
        self.model_name = model_name
        self.cache_dir = cache_dir
        self.model = None
        self.index = None
        self.documents: list[str] = []
        self.metadata: list[dict] = []
        os.makedirs(cache_dir, exist_ok=True)

    def _load_model(self):
        if self.model is None:
            self.model = SentenceTransformer(self.model_name)

    def build_index(self, df: pd.DataFrame, text_column: str = "facility_text"):
        """Build FAISS index from dataframe text column."""
        self._load_model()
        cache_path = os.path.join(self.cache_dir, "faiss_index.pkl")

        if os.path.exists(cache_path):
            with open(cache_path, "rb") as f:
                cached = pickle.load(f)
            self.index = cached["index"]
            self.documents = cached["documents"]
            self.metadata = cached["metadata"]
            print(f"  [VectorStore] Loaded {len(self.documents)} docs from cache")
            return

        self.documents = df[text_column].tolist()
        self.metadata = [
            {
                "pk_unique_id": row.get("pk_unique_id"),
                "name": row.get("name", "Unknown"),
                "city": row.get("city", "Unknown"),
                "region": row.get("region", "Unknown"),
                "facilityTypeId": row.get("facilityTypeId", "Unknown"),
                "latitude": row.get("latitude"),
                "longitude": row.get("longitude"),
                "unique_id": row.get("unique_id", ""),
            }
            for _, row in df.iterrows()
        ]

        embeddings = self.model.encode(
            self.documents, show_progress_bar=True, batch_size=64
        )
        embeddings = np.array(embeddings, dtype="float32")
        faiss.normalize_L2(embeddings)

        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)

        with open(cache_path, "wb") as f:
            pickle.dump({"index": self.index, "documents": self.documents, "metadata": self.metadata}, f)

        print(f"  [VectorStore] Built index: {self.index.ntotal} vectors (dim={dim})")

    def search(self, query: str, top_k: int = 10) -> list[dict]:
        """Search for similar documents. Returns list of {text, score, metadata, row_index}."""
        self._load_model()
        q = self.model.encode([query], show_progress_bar=False)
        q = np.array(q, dtype="float32")
        faiss.normalize_L2(q)
        scores, indices = self.index.search(q, top_k)
        return [
            {"text": self.documents[idx], "score": float(sc), "metadata": self.metadata[idx], "row_index": int(idx)}
            for sc, idx in zip(scores[0], indices[0]) if idx >= 0
        ]
