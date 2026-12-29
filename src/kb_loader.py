import json
import os
import re
from collections import defaultdict
import jieba
import numpy as np
from rank_bm25 import BM25Okapi
from fastembed import TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder

BGE_QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："

GENERIC_STOPWORDS = {
    "的", "了", "在", "是", "和", "与", "及", "或", "中", "对", "为", "有", "什么", "哪些",
    "怎么", "如何", "为什么", "是否", "可以", "能", "不能", "吗", "呢", "啊", "请", "举例",
    "说明", "一下", "目前", "现在", "一个", "这个", "那个", "分别", "具体", "到底", "还是",
    "用友", "bip", "yonbip", "数智合同", "合同", "集团", "系统", "平台", "模块", "功能",
    "年", "月", "日", "2025", "2026", "2027", "q1", "q2", "q3", "q4", "元", "第", "页",
}

DOMAIN_WORDS = [
    "数智合同", "合同中心", "合同管理", "我的合同", "合同变更", "我的变更", "变更中心",
    "缔约中心", "异常合同", "合同起草", "合同审批", "签署管理", "我的签署", "我的电子签署",
    "电子签配置", "合同签署配置", "签署回调日志", "签署任务管理", "文件验签", "企业实名认证",
    "个人实名认证", "企业电子印章", "我的电子印章", "静默签", "数智签", "用印申请",
    "合同属性配置", "状态调整申请", "通用合同期初", "防伪水印", "合同防伪水印",
    "财务合同台账", "线下签署回传", "回传确认", "签署区映射", "SIGN_FLOW_UPDATE",
    "SIGN_FLOW_COMPLETE", "bizId", "FKHT", "scm_data_clm_light", "clmContract",
    "经销协议", "服务采购合同", "物理印章管理", "批量转签", "企业签", "个人签",
]
for _w in DOMAIN_WORDS:
    jieba.add_word(_w)


def tokenize(text: str) -> list[str]:
    if not text:
        return []
    toks = []
    for t in jieba.lcut(text.lower()):
        t = t.strip()
        if not t or re.fullmatch(r"[\W_]+", t):
            continue
        toks.append(t)
    return toks


def extract_doc_ids_from_evidence(ev_ids) -> list[str]:
    docs = []
    for ev in ev_ids or []:
        s = ev.replace("EV:", "")
        doc = s.split("::")[0]
        if doc and doc not in docs:
            docs.append(doc)
    return docs


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return (mat / norms).astype(np.float32)


class CLMKnowledgeBase:
    """
    Read-only loader for structured general CLM knowledge base JSONL files.
    Reads only general structured artifacts (never raw/ or project/ data):
      - normalized/chunks.jsonl (only retrieval_usable=True)
      - corpus/knowledge_cards.jsonl
      - graph/nodes.jsonl, edges.jsonl, conflicts.jsonl, evidence_map.jsonl
      - ontology/entity_synonyms.json
    """

    def __init__(
        self,
        kb_dir: str,
        cache_dir: str = "./cache",
        model_cache_dir: str = "./models/fastembed",
        threads: int = 8,
    ):
        self.kb_dir = os.path.abspath(kb_dir)
        self.cache_dir = os.path.abspath(cache_dir)
        self.model_cache_dir = os.path.abspath(model_cache_dir)
        os.makedirs(self.cache_dir, exist_ok=True)
        os.makedirs(self.model_cache_dir, exist_ok=True)

        # Load structured general JSONL files (read-only)
        self.chunks = []
        self.chunk_by_id = {}
        with open(os.path.join(self.kb_dir, "normalized/chunks.jsonl"), "r", encoding="utf-8") as f:
            for line in f:
                c = json.loads(line)
                self.chunk_by_id[c["chunk_id"]] = c
                if c.get("retrieval_usable", True):
                    self.chunks.append(c)
        self.chunk_id_to_usable_idx = {c["chunk_id"]: i for i, c in enumerate(self.chunks)}

        with open(os.path.join(self.kb_dir, "corpus/knowledge_cards.jsonl"), "r", encoding="utf-8") as f:
            self.cards = [json.loads(l) for l in f]
        self.card_id_to_idx = {c["card_id"]: i for i, c in enumerate(self.cards)}

        with open(os.path.join(self.kb_dir, "graph/nodes.jsonl"), "r", encoding="utf-8") as f:
            self.nodes = [json.loads(l) for l in f]
        self.node_by_id = {n["entity_id"]: n for n in self.nodes}

        with open(os.path.join(self.kb_dir, "graph/edges.jsonl"), "r", encoding="utf-8") as f:
            self.edges = [json.loads(l) for l in f]

        with open(os.path.join(self.kb_dir, "graph/conflicts.jsonl"), "r", encoding="utf-8") as f:
            self.conflicts = [json.loads(l) for l in f]
        self.conflict_by_id = {c["conflict_id"]: c for c in self.conflicts}

        self.ev_map = {}
        ev_path = os.path.join(self.kb_dir, "graph/evidence_map.jsonl")
        if os.path.exists(ev_path):
            with open(ev_path, "r", encoding="utf-8") as f:
                for line in f:
                    e = json.loads(line)
                    self.ev_map[e["evidence_id"]] = e

        self.alias_to_canonical = {}
        syn_path = os.path.join(self.kb_dir, "ontology/entity_synonyms.json")
        if os.path.exists(syn_path):
            with open(syn_path, "r", encoding="utf-8") as f:
                syn = json.load(f)
            for r in syn.get("alignment_rules", []):
                cid = r.get("canonical_id")
                cname = r.get("canonical_name", "")
                for al in r.get("aliases", []):
                    self.alias_to_canonical[al.lower()] = (cid, cname)

        self.out_edges = defaultdict(list)
        self.in_edges = defaultdict(list)
        for e in self.edges:
            self.out_edges[e["subject"]].append(e)
            self.in_edges[e["object"]].append(e)

        self.entity_to_conflicts = defaultdict(list)
        for cf in self.conflicts:
            for eid in cf.get("entity_ids", []):
                self.entity_to_conflicts[eid].append(cf)

        # BM25 indexes
        self.card_bm25 = BM25Okapi([
            tokenize(f"{c.get('title','')} {c.get('card_type','')} {' '.join(c.get('keywords',[]))} {c.get('content','')}")
            for c in self.cards
        ])
        self.chunk_bm25 = BM25Okapi([
            tokenize(f"{c.get('title','')} {c.get('section_path','')} {c.get('text','')}")
            for c in self.chunks
        ])

        # Local ONNX Embedding & Reranker
        self.embedder = TextEmbedding("BAAI/bge-small-zh-v1.5", cache_dir=self.model_cache_dir, threads=threads)
        self.reranker = TextCrossEncoder("BAAI/bge-reranker-v2-m3-int8", cache_dir=self.model_cache_dir, threads=threads)

        # Load or auto-build vector caches
        self.card_embs = self._load_or_build_embs(
            os.path.join(self.cache_dir, "card_embs.npy"),
            [f"{c.get('title','')} | {c.get('card_type','')} | {c.get('content','')[:600]}" for c in self.cards],
        )
        self.chunk_embs = self._load_or_build_embs(
            os.path.join(self.cache_dir, "chunk_embs.npy"),
            [f"{c.get('title','')} | {c.get('section_path','')} | {c.get('text','')[:500]}" for c in self.chunks],
        )

    def _load_or_build_embs(self, npy_path: str, texts: list[str]) -> np.ndarray:
        if os.path.exists(npy_path):
            arr = np.load(npy_path)
            if arr.shape[0] == len(texts):
                return _l2_normalize(arr)
        vecs = np.asarray(list(self.embedder.embed(texts, batch_size=64)), dtype=np.float32)
        vecs = _l2_normalize(vecs)
        np.save(npy_path, vecs)
        return vecs

    def embed_query(self, query: str) -> np.ndarray:
        v = np.asarray(list(self.embedder.embed([BGE_QUERY_PREFIX + query]))[0], dtype=np.float32)
        norm = float(np.linalg.norm(v))
        return v / norm if norm > 0 else v

    def rerank(self, query: str, docs: list[str]) -> list[float]:
        if not docs:
            return []
        return [float(s) for s in self.reranker.rerank(query, docs)]

    def expand_query_with_synonyms(self, query: str) -> str:
        ql = query.lower()
        extras = []
        for alias, (_cid, cname) in self.alias_to_canonical.items():
            if len(alias) >= 2 and alias in ql and cname and cname.lower() not in ql:
                extras.append(cname)
        return query if not extras else query + " " + " ".join(extras[:3])

    def _chunk_item(self, idx: int, score: float, via: str) -> dict:
        c = self.chunks[idx]
        return {
            "item_id": c["chunk_id"], "item_type": "chunk", "doc_id": c["doc_id"],
            "doc_ids": [c["doc_id"]], "title": c.get("title", ""), "section": c.get("section_path", ""),
            "text": c.get("text", ""), "score": float(score), "via": via,
        }

    def _card_item(self, idx: int, score: float, via: str) -> dict:
        c = self.cards[idx]
        doc_ids = extract_doc_ids_from_evidence(c.get("evidence_ids", []))
        return {
            "item_id": c["card_id"], "item_type": "card",
            "doc_id": doc_ids[0] if doc_ids else c["card_id"], "doc_ids": doc_ids,
            "title": c.get("title", ""), "section": c.get("card_type", ""),
            "text": c.get("title", "") + "\n" + c.get("content", ""),
            "entity_ids": c.get("entity_ids", []), "evidence_ids": c.get("evidence_ids", []),
            "score": float(score), "via": via,
        }
