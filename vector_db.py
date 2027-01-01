from __future__ import annotations

import json
import logging
import os
import threading
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import faiss
import numpy as np

import config
from custom_types import DocumentChunk, DocumentInfo, RetrievedContext

logger = logging.getLogger(__name__)


def _normalize_vectors(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize float32 vectors so inner product equals cosine similarity."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return np.ascontiguousarray(arr / norms, dtype=np.float32)


class FAISSStorage:
    """Lightweight persistent local FAISS vector store with cosine similarity search."""

    def __init__(
        self,
        index_dir: str | Path | None = None,
        index_name: str | None = None,
        recreate: bool = False,
    ):
        self.index_dir = Path(index_dir or config.FAISS_INDEX_DIR)
        self.index_name = index_name or config.FAISS_INDEX_NAME
        self.index_path = self.index_dir / f"{self.index_name}.faiss"
        self.meta_path = self.index_dir / f"{self.index_name}.json"

        self._lock = threading.RLock()
        self.index: faiss.IndexFlatIP | None = None
        self.dim: int | None = None
        self.records: list[dict[str, Any]] = []

        self.index_dir.mkdir(parents=True, exist_ok=True)
        if recreate:
            self._clear_files()
        else:
            self._load()

    def _clear_files(self) -> None:
        for path in (self.index_path, self.meta_path):
            if path.exists():
                path.unlink()
        self.index = None
        self.dim = None
        self.records = []

    def _load(self) -> None:
        if not self.index_path.exists() or not self.meta_path.exists():
            return
        try:
            loaded_index = faiss.read_index(str(self.index_path))
            payload = json.loads(self.meta_path.read_text(encoding="utf-8"))
            records = payload.get("records", [])
            if loaded_index.ntotal != len(records):
                logger.warning(
                    "FAISS index count (%d) != metadata count (%d); resetting store.",
                    loaded_index.ntotal,
                    len(records),
                )
                self._clear_files()
                return
            self.index = loaded_index
            self.dim = int(loaded_index.d)
            self.records = records
        except Exception as exc:
            logger.warning("Failed to load FAISS store (%s); starting fresh.", exc)
            self._clear_files()

    def _persist(self) -> None:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        tmp_meta = self.meta_path.with_suffix(".json.tmp")
        tmp_index = self.index_path.with_suffix(".faiss.tmp")

        payload = {"dim": self.dim, "records": self.records}
        tmp_meta.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

        if self.index is not None:
            faiss.write_index(self.index, str(tmp_index))
            os.replace(tmp_index, self.index_path)
        elif self.index_path.exists():
            self.index_path.unlink()

        os.replace(tmp_meta, self.meta_path)

    def _rebuild_excluding(self, exclude_ids: set[str]) -> int:
        if self.index is None or not self.records or not exclude_ids:
            return 0

        keep_indices: list[int] = []
        keep_records: list[dict[str, Any]] = []
        for idx, rec in enumerate(self.records):
            if rec["id"] not in exclude_ids:
                keep_indices.append(idx)
                keep_records.append(rec)

        removed = len(self.records) - len(keep_records)
        if removed == 0:
            return 0

        if not keep_indices:
            self.index = None
            self.dim = None
            self.records = []
            return removed

        kept_vectors = np.vstack([self.index.reconstruct(i) for i in keep_indices]).astype(
            np.float32
        )
        new_index = faiss.IndexFlatIP(self.dim)
        new_index.add(np.ascontiguousarray(kept_vectors))
        self.index = new_index
        self.records = keep_records
        return removed

    def upsert_chunks(
        self,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]],
        uploaded_at: str | None = None,
    ) -> int:
        if not chunks:
            return 0
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")

        vectors = _normalize_vectors(np.asarray(embeddings, dtype=np.float32))
        vec_dim = int(vectors.shape[1])
        timestamp = uploaded_at or datetime.now(timezone.utc).isoformat()

        new_records: list[dict[str, Any]] = []
        new_ids: set[str] = set()
        for chunk in chunks:
            point_id = str(
                uuid.uuid5(uuid.NAMESPACE_URL, f"{chunk.source_id}:{chunk.chunk_index}")
            )
            new_ids.add(point_id)
            new_records.append(
                {
                    "id": point_id,
                    "text": chunk.text,
                    "source_id": chunk.source_id,
                    "file_type": chunk.file_type,
                    "chunk_index": chunk.chunk_index,
                    "page": chunk.page,
                    "uploaded_at": timestamp,
                }
            )

        with self._lock:
            if self.index is not None and self.dim != vec_dim:
                raise ValueError(
                    f"Embedding dimension mismatch: index has {self.dim}, got {vec_dim}. "
                    "Clear or recreate the FAISS index after switching embedding models."
                )

            # Remove any prior records with the same deterministic IDs
            if self.records:
                self._rebuild_excluding(new_ids)

            if self.index is None:
                self.dim = vec_dim
                self.index = faiss.IndexFlatIP(vec_dim)

            self.index.add(vectors)
            self.records.extend(new_records)
            self._persist()

        return len(chunks)

    def search(
        self,
        query_vector: list[float],
        top_k: int = 5,
        source_ids: list[str] | None = None,
    ) -> tuple[list[RetrievedContext], list[str]]:
        with self._lock:
            if self.index is None or not self.records:
                return [], []

            q_vec = _normalize_vectors(np.asarray(query_vector, dtype=np.float32))
            if int(q_vec.shape[1]) != self.dim:
                raise ValueError(
                    f"Query embedding dimension mismatch: index has {self.dim}, got {q_vec.shape[1]}."
                )

            hits: list[tuple[int, float]] = []

            if source_ids:
                allowed = {s for s in source_ids if s}
                if not allowed:
                    return [], []
                candidate_indices = [
                    i for i, rec in enumerate(self.records) if rec.get("source_id") in allowed
                ]
                if not candidate_indices:
                    return [], []
                cand_matrix = np.vstack(
                    [self.index.reconstruct(i) for i in candidate_indices]
                ).astype(np.float32)
                scores = cand_matrix @ q_vec[0]
                order = np.argsort(-scores)[: max(1, min(top_k, len(candidate_indices)))]
                hits = [(candidate_indices[int(pos)], float(scores[int(pos)])) for pos in order]
            else:
                k = max(1, min(top_k, self.index.ntotal))
                scores_arr, indices_arr = self.index.search(q_vec, k)
                for idx, score in zip(indices_arr[0], scores_arr[0]):
                    if idx >= 0:
                        hits.append((int(idx), float(score)))

            contexts: list[RetrievedContext] = []
            sources_ordered: list[str] = []
            seen_sources: set[str] = set()

            for idx, raw_score in hits:
                rec = self.records[idx]
                text = rec.get("text", "")
                if not text:
                    continue
                source = str(rec.get("source_id", "unknown"))
                score = round(max(0.0, min(1.0, raw_score)), 4)
                page = rec.get("page")
                chunk_index = rec.get("chunk_index")

                contexts.append(
                    RetrievedContext(
                        text=text,
                        source=source,
                        score=score,
                        page=int(page) if page is not None else None,
                        chunk_index=int(chunk_index) if chunk_index is not None else None,
                    )
                )
                if source not in seen_sources:
                    seen_sources.add(source)
                    sources_ordered.append(source)

            return contexts, sources_ordered

    def list_documents(self) -> list[DocumentInfo]:
        with self._lock:
            if not self.records:
                return []

            counts: dict[str, int] = defaultdict(int)
            file_types: dict[str, str] = {}
            uploaded_at_map: dict[str, str | None] = {}

            for rec in self.records:
                sid = str(rec.get("source_id", "unknown"))
                counts[sid] += 1
                file_types.setdefault(sid, str(rec.get("file_type", "unknown")))
                ts = rec.get("uploaded_at")
                if ts is not None:
                    prev = uploaded_at_map.get(sid)
                    if prev is None or str(ts) > prev:
                        uploaded_at_map[sid] = str(ts)

            return [
                DocumentInfo(
                    source_id=sid,
                    file_type=file_types.get(sid, "unknown"),
                    chunk_count=counts[sid],
                    uploaded_at=uploaded_at_map.get(sid),
                )
                for sid in sorted(counts.keys())
            ]

    def delete_document(self, source_id: str) -> int:
        with self._lock:
            exclude_ids = {
                rec["id"] for rec in self.records if rec.get("source_id") == source_id
            }
            if not exclude_ids:
                return 0
            removed = self._rebuild_excluding(exclude_ids)
            self._persist()
            return removed

    def count(self) -> int:
        with self._lock:
            return len(self.records)
