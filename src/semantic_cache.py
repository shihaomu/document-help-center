import hashlib
import json
import os
import time
from typing import Optional
import numpy as np


def compute_kb_fingerprint(kb_dir: str) -> str:
    """Deterministic fingerprint over structured general KB files (read-only)."""
    rel_files = [
        "corpus/knowledge_cards.jsonl",
        "corpus/atomic_rules.jsonl",
        "corpus/rule_reviews.jsonl",
        "graph/evidence_map.jsonl",
        "ontology/entity_synonyms.json",
        "ontology/conflict_topics.json",
        "local/knowledge_cards.jsonl",
        "local/atomic_rules.jsonl",
        "local/rule_reviews.jsonl",
        "local/chunk_overrides.jsonl",
        "graph/nodes.jsonl",
        "graph/edges.jsonl",
        "graph/conflicts.jsonl",
        "normalized/chunks.jsonl",
    ]
    h = hashlib.sha256()
    for rel in rel_files:
        p = os.path.join(kb_dir, rel)
        if os.path.exists(p):
            st = os.stat(p)
            h.update(f"{rel}:{st.st_size}:{int(st.st_mtime)}".encode("utf-8"))
            with open(p, "rb") as f:
                h.update(hashlib.sha256(f.read()).digest())
    return h.hexdigest()[:16]


class SemanticQueryCache:
    """
    Local in-memory + disk JSON semantic query cache keyed by normalized
    bge-small-zh-v1.5 query embedding (cosine similarity >= threshold)
    and scoped to the current KB fingerprint hash.
    """

    def __init__(self, cache_path: Optional[str] = None, threshold: float = 0.96, max_entries: int = 500):
        self.cache_path = cache_path
        self.threshold = threshold
        self.max_entries = max_entries
        self.entries: list[dict] = []
        self._mat: Optional[np.ndarray] = None
        if cache_path and os.path.exists(cache_path):
            self.load()

    def _rebuild_matrix(self):
        if not self.entries:
            self._mat = None
            return
        self._mat = np.asarray([e["embedding"] for e in self.entries], dtype=np.float32)

    def load(self):
        if not self.cache_path or not os.path.exists(self.cache_path):
            return
        try:
            with open(self.cache_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.entries = data.get("entries", [])
            self._rebuild_matrix()
        except Exception:
            self.entries = []
            self._mat = None

    def save(self):
        if not self.cache_path:
            return
        os.makedirs(os.path.dirname(os.path.abspath(self.cache_path)), exist_ok=True)
        with open(self.cache_path, "w", encoding="utf-8") as f:
            json.dump({"threshold": self.threshold, "entries": self.entries}, f, ensure_ascii=False)

    def clear(self):
        self.entries = []
        self._mat = None
        if self.cache_path and os.path.exists(self.cache_path):
            os.remove(self.cache_path)

    def lookup(self, query_vec: np.ndarray, kb_hash: str, exact_query: Optional[str] = None) -> Optional[dict]:
        if self._mat is None or not self.entries:
            return None
        qv = np.asarray(query_vec, dtype=np.float32)
        norm = float(np.linalg.norm(qv))
        if norm > 0:
            qv = qv / norm
        sims = self._mat @ qv
        best_idx = -1
        best_sim = -1.0
        for idx, sim in enumerate(sims):
            if exact_query is not None and self.entries[idx].get("query") != exact_query:
                continue
            if self.entries[idx].get("kb_hash") == kb_hash and float(sim) > best_sim:
                best_sim = float(sim)
                best_idx = idx
        if best_idx >= 0 and best_sim >= self.threshold:
            hit = dict(self.entries[best_idx])
            hit["cache_similarity"] = round(best_sim, 4)
            hit.pop("embedding", None)
            return hit
        return None

    def put(self, query: str, query_vec: np.ndarray, kb_hash: str, payload: dict):
        qv = np.asarray(query_vec, dtype=np.float32)
        norm = float(np.linalg.norm(qv))
        if norm > 0:
            qv = qv / norm
        entry = {
            "query": query,
            "kb_hash": kb_hash,
            "embedding": [round(float(x), 6) for x in qv.tolist()],
            "payload": payload,
            "created_at": round(time.time(), 2),
        }
        self.entries.append(entry)
        if len(self.entries) > self.max_entries:
            self.entries = self.entries[-self.max_entries:]
        self._rebuild_matrix()
        self.save()
