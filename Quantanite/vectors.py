from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List

import faiss  # type: ignore
import numpy as np
from sentence_transformers import SentenceTransformer


_SENTENCE_MODEL_CACHE: Dict[str, SentenceTransformer] = {}


def _get_sentence_model(name: str) -> SentenceTransformer:
    if name not in _SENTENCE_MODEL_CACHE:
        _SENTENCE_MODEL_CACHE[name] = SentenceTransformer(name)
    return _SENTENCE_MODEL_CACHE[name]


class VectorStore:
    """Lightweight FAISS wrapper for normalized sentence-transformer embeddings."""

    def __init__(
        self,
        chunks: List[Dict],
        data_dir: str | os.PathLike = "data",
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        reuse_index: bool = True,
    ) -> None:
        self.chunks = chunks
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.model_name = model_name
        self.model = _get_sentence_model(model_name)
        self.index = None
        self._chunk_embeddings = None
        self.index_path = self.data_dir / "faiss.index"
        self.reuse_index = reuse_index
        self._load_or_build_index()

    def _load_or_build_index(self) -> None:
        if (
            self.reuse_index
            and self.index_path.exists()
        ):
            try:
                index = faiss.read_index(str(self.index_path))
                if index.ntotal == len(self.chunks):
                    self.index = index
                    return
            except Exception:
                pass
        self._build_index()

    def _build_index(self) -> None:
        if not self.chunks:
            self.index = faiss.IndexFlatIP(0)
            return
        texts = [c["text"] for c in self.chunks]
        embeddings = self.model.encode(texts, normalize_embeddings=True)
        dim = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings.astype("float32"))
        self.index = index
        self._chunk_embeddings = embeddings
        faiss.write_index(index, str(self.index_path))

    def search(self, query: str, top_k: int = 3) -> List[Dict]:
        if not self.index:
            raise RuntimeError("Vector index has not been built.")
        embedding = self.model.encode([query], normalize_embeddings=True)
        scores, indices = self.index.search(embedding.astype("float32"), top_k)
        top_chunks: List[Dict] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            chunk = dict(self.chunks[idx])
            chunk["score"] = float(score)
            top_chunks.append(chunk)
        return top_chunks


def load_chunks(data_dir: str | os.PathLike = "data") -> List[Dict]:
    path = Path(data_dir) / "chunks.json"
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)

