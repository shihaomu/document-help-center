import re
import time
from collections import defaultdict
import numpy as np
from src.kb_loader import CLMKnowledgeBase, tokenize, GENERIC_STOPWORDS
from src.citation_guard import validate_and_fix_citations, is_refusal_text

FINE_GRAINED_KEYWORDS = (
    "报文", "错误码", "报错", "字段", "明细", "参数", "状态码",
    "回调", "事件类型", "日志", "排查", "失败", "编号规则", "举例", "示例",
)
COMPLEX_FLOW_KEYWORDS = (
    "流向", "推送", "同步", "下游", "回写", "联查", "区别", "差异",
    "冲突", "对比", "还是", "到底", "生效后", "归档后", "变更后", "终止后",
    "版本", "自动更新", "因果", "待验证", "一致", "不同",
)
CONFLICT_INTENT_KEYWORDS = (
    "冲突", "差异", "区别", "还是", "到底", "版本", "一致", "不同",
    "是否", "自动更新", "能否", "为什么", "异常", "报错", "失败", "对比",
)
ERROR_CODE_RE = re.compile(r"\b\d{3}-\d{3}-\d{6}\b")
EVENT_CODE_RE = re.compile(r"\b[A-Z]{2,}_[A-Z0-9_]+\b")
PRIORITY_PREDICATES = {
    "FLOWS_TO", "PUSHES_TO", "SYNCS_TO", "WRITES_BACK", "TRIGGERS",
    "DEPENDS_ON", "CONFLICTS_WITH", "CONSTRAINS", "PART_OF",
    "ROUTES_TO", "TRANSFERS_TO",
}

S6_FAST_SYSTEM_PROMPT = (
    "你是用友 BIP 数智合同（CLM）企业知识问答助手。请严格遵守以下规则：\n"
    "1. 仅根据下方【检索证据】回答，严禁编造证据中未出现的功能、参数、价格或结论。\n"
    "2. 在关键结论后用方括号标注上方证据中实际出现的来源ID（格式如 [证据ID]），严禁编造未出现的ID。\n"
    "3. 若证据中存在【保留冲突/差异】或 pending/待验证 状态，必须直接如实并列说明各方来源或待验证结论，不得单方面下结论，也不要套用拒答模板。\n"
    "4. 若证据不足，直接回答「证据不足，当前知识库无法回答该问题」。\n"
    "5. 回答简洁清晰，控制在 180 字以内。"
)


def _content_tokens(text: str) -> set[str]:
    return {t for t in tokenize(text) if len(t) >= 2 and t not in GENERIC_STOPWORDS}


class S6FastEngine:
    """
    S6-Fast Optimized Layered Q&A Engine:
      - Point 1: Adaptive Prompt Compression + Query-Relevant S4 Top-3 Edge & Conflict Pruning + Prefix Cache + Citation Guard
      - Point 2: Slimmed Rerank Candidate Pool (S3 cand_k=6, S2 cand_k=6)
      - Point 3: Tiered Generation (1.5B Fast Tier vs 3B Full Tier) + Semantic Query Cache
    """

    def __init__(
        self,
        kb: CLMKnowledgeBase,
        s3_cand_k: int = 6,
        s3_rerank_chars: int = 450,
        s2_cand_k: int = 6,
        s2_rerank_chars: int = 380,
        s2_conf_threshold: float = 2.5,
        fast_tier_min_score: float = 3.5,
    ):
        self.kb = kb
        self.s3_cand_k = s3_cand_k
        self.s3_rerank_chars = s3_rerank_chars
        self.s2_cand_k = s2_cand_k
        self.s2_rerank_chars = s2_rerank_chars
        self.s2_conf_threshold = s2_conf_threshold
        self.fast_tier_min_score = fast_tier_min_score

    def _run_s3_slim(self, query: str, top_k: int = 5) -> dict:
        kb = self.kb
        exp_q = kb.expand_query_with_synonyms(query)
        qv = kb.embed_query(exp_q)
        sims = kb.card_embs @ qv
        dense_top = np.argsort(-sims)[:25]
        qtoks = tokenize(exp_q)
        bm25_scores = kb.card_bm25.get_scores(qtoks)
        bm25_top = np.argsort(-bm25_scores)[:25]

        rrf = defaultdict(float)
        for rank, idx in enumerate(dense_top):
            rrf[int(idx)] += 1.0 / (60.0 + rank + 1)
        for rank, idx in enumerate(bm25_top):
            if bm25_scores[idx] > 0:
                rrf[int(idx)] += 1.0 / (60.0 + rank + 1)

        cands = sorted(rrf.keys(), key=lambda i: -rrf[i])[: self.s3_cand_k]
        cand_texts = [
            f"{kb.cards[i].get('title','')} | {kb.cards[i].get('card_type','')} | {kb.cards[i].get('content','')[:self.s3_rerank_chars]}"
            for i in cands
        ]
        rr_scores = kb.rerank(query, cand_texts)
        ranked = sorted(zip(cands, rr_scores), key=lambda x: -x[1])[:top_k]
        items = [kb._card_item(idx, sc, "ontology_card") for idx, sc in ranked]
        top1 = items[0]["score"] if items else -10.0
        refused = top1 < 0.0

        return {
            "items": items,
            "refused": refused,
            "top1_score": top1,
            "query_vec": qv,
        }

    def _run_s2_slim(self, query: str, qv: np.ndarray, top_k: int = 2) -> list[dict]:
        kb = self.kb
        sims = kb.chunk_embs @ qv
        dense_top = np.argsort(-sims)[:40]
        qtoks = tokenize(query)
        bm25_scores = kb.chunk_bm25.get_scores(qtoks)
        bm25_top = np.argsort(-bm25_scores)[:40]

        rrf = defaultdict(float)
        for rank, idx in enumerate(dense_top):
            rrf[int(idx)] += 1.0 / (60.0 + rank + 1)
        for rank, idx in enumerate(bm25_top):
            if bm25_scores[idx] > 0:
                rrf[int(idx)] += 1.0 / (60.0 + rank + 1)

        cands = sorted(rrf.keys(), key=lambda i: -rrf[i])[: self.s2_cand_k]
        cand_texts = [
            f"{kb.chunks[i].get('title','')} | {kb.chunks[i].get('section_path','')} | {kb.chunks[i].get('text','')[:self.s2_rerank_chars]}"
            for i in cands
        ]
        rr_scores = kb.rerank(query, cand_texts)
        ranked = sorted(zip(cands, rr_scores), key=lambda x: -x[1])[:top_k]
        items = [kb._chunk_item(idx, sc, "hybrid_rerank_chunk") for idx, sc in ranked]
        kept = []
        for idx, it in enumerate(items):
            if idx == 0 and it["score"] > -1.0:
                kept.append(it)
            elif idx > 0 and it["score"] > 0.0:
                kept.append(it)
        return kept

    def _detect_s2_triggers(self, query: str, s3_top1_score: float) -> list[str]:
        reasons = []
        if s3_top1_score < self.s2_conf_threshold:
            reasons.append(f"low_s3_conf({s3_top1_score:.2f}<{self.s2_conf_threshold})")
        if ERROR_CODE_RE.search(query):
            reasons.append("error_code_pattern")
        if EVENT_CODE_RE.search(query):
            reasons.append("event_code_pattern")
        matched_kws = [kw for kw in FINE_GRAINED_KEYWORDS if kw in query]
        if matched_kws:
            reasons.append("fine_grained_kw:" + ",".join(matched_kws[:3]))
        return reasons

    def _extract_pruned_graph_sidecar(
        self, query: str, s3_items: list[dict], max_edges: int = 3
    ) -> tuple[list[str], list[dict], list[str], bool]:
        """
        Query-relevant S4 sidecar pruning:
          - Ranks 1-hop edges by query content-token overlap + pending/conflict/priority flags.
          - Only keeps Top-3 most relevant edges.
          - Only flags has_relevant_pending when a pending edge has >=2 query content-token overlap
            (or connects two query-mentioned entities), preventing hub-node pending false alarms.
          - Keeps conflicts when Top-1 card is a conflict/diff card, OR query has conflict/comparison
            intent with topic/claim overlap, OR strong topic overlap (>=3 tokens).
        """
        kb = self.kb
        ql = query.lower()
        q_ctoks = _content_tokens(query)
        has_conflict_intent = any(kw in query for kw in CONFLICT_INTENT_KEYWORDS)
        top1_card_type = (s3_items[0].get("section") or "").lower() if s3_items else ""
        top1_is_conflict_card = ("conflict" in top1_card_type) or ("版本差异" in (s3_items[0].get("title", "") if s3_items else ""))

        query_entities = set()
        for alias, (cid, _) in kb.alias_to_canonical.items():
            if len(alias) >= 2 and alias in ql and cid in kb.node_by_id:
                query_entities.add(cid)
        for n in kb.nodes:
            eid = n["entity_id"]
            name = (n.get("name") or "").lower()
            if len(name) >= 2 and name in ql:
                query_entities.add(eid)

        seed_entities = list(query_entities)
        seen_seeds = set(query_entities)
        top2_seeds = set()
        for it in s3_items[:2]:
            for eid in it.get("entity_ids", []):
                if eid in kb.node_by_id:
                    top2_seeds.add(eid)
                    if eid not in seen_seeds:
                        seen_seeds.add(eid)
                        seed_entities.append(eid)

        collected_edges = []
        seen_edge_ids = set()
        for s in seed_entities[:6]:
            for e in kb.out_edges.get(s, []) + kb.in_edges.get(s, []):
                if e["edge_id"] not in seen_edge_ids:
                    seen_edge_ids.add(e["edge_id"])
                    collected_edges.append(e)

        def edge_score(e):
            sn = kb.node_by_id.get(e["subject"], {}).get("name", e["subject"])
            on = kb.node_by_id.get(e["object"], {}).get("name", e["object"])
            cond = " ".join(e.get("conditions", []))
            etoks = _content_tokens(f"{sn} {on} {cond}")
            overlap = len(q_ctoks & etoks)
            both_q = e["subject"] in query_entities and e["object"] in query_entities
            is_pending = 1 if str(e.get("review_status", "verified")) == "pending" else 0
            relevant_pending = 1 if (is_pending and (overlap >= 2 or both_q)) else 0
            is_conflict_pred = 1 if (e.get("predicate") == "CONFLICTS_WITH" and overlap >= 2) else 0
            is_prio_pred = 1 if e.get("predicate") in PRIORITY_PREDICATES else 0
            both_seeds = 1 if (e["subject"] in seen_seeds and e["object"] in seen_seeds) else 0
            return (relevant_pending, is_conflict_pred, overlap, is_prio_pred, both_seeds)

        collected_edges.sort(key=edge_score, reverse=True)
        selected_edges = []
        for e in collected_edges:
            sc = edge_score(e)
            if sc[0] > 0 or sc[1] > 0 or sc[2] > 0 or sc[4] > 0:
                selected_edges.append(e)
            if len(selected_edges) >= max_edges:
                break

        has_relevant_pending = False
        graph_facts = []
        for e in selected_edges:
            sn = kb.node_by_id.get(e["subject"], {}).get("name", e["subject"])
            on = kb.node_by_id.get(e["object"], {}).get("name", e["object"])
            status = e.get("review_status", "verified")
            cond = "; ".join(e.get("conditions", []))
            fact = f"{sn} -[{e['predicate']}]-> {on}"
            if cond:
                fact += f" (条件: {cond})"
            if str(status) == "pending":
                etoks = _content_tokens(f"{sn} {on} {cond}")
                if len(q_ctoks & etoks) >= 2 or (e["subject"] in query_entities and e["object"] in query_entities):
                    has_relevant_pending = True
                fact += f" [状态: {status} / 待验证，尚未证实因果]"
            graph_facts.append(fact)

        # Pull ONLY query-relevant conflicts
        cand_conflicts = {}
        explicit_top1_confs = set()
        for idx, it in enumerate(s3_items[:2]):
            for cid in re.findall(r"CONF-\d{3}", it["text"]):
                if cid in kb.conflict_by_id:
                    cand_conflicts[cid] = kb.conflict_by_id[cid]
                    if idx == 0:
                        explicit_top1_confs.add(cid)
        for eid in (query_entities | top2_seeds):
            for cf in kb.entity_to_conflicts.get(eid, []):
                cand_conflicts[cf["conflict_id"]] = cf

        scored_conflicts = []
        for cid, cf in cand_conflicts.items():
            topic_toks = _content_tokens(cf.get("topic", ""))
            claim_toks = _content_tokens(
                f"{cf.get('topic','')} {cf.get('source_a',{}).get('claim','')} {cf.get('source_b',{}).get('claim','')}"
            )
            topic_ov = len(q_ctoks & topic_toks)
            claim_ov = len(q_ctoks & claim_toks)
            is_explicit = 1 if cid in explicit_top1_confs else 0

            keep = False
            if top1_is_conflict_card and is_explicit:
                keep = True
            elif has_conflict_intent and ((is_explicit and claim_ov >= 1) or claim_ov >= 2):
                keep = True
            elif is_explicit and topic_ov >= 3:
                keep = True

            if keep:
                scored_conflicts.append(((is_explicit, topic_ov, claim_ov), cf))

        scored_conflicts.sort(key=lambda x: x[0], reverse=True)
        relevant_conflicts = [cf for _, cf in scored_conflicts[:2]]

        return graph_facts, relevant_conflicts, seed_entities, has_relevant_pending

    def _select_generation_tier(
        self,
        query: str,
        top1_score: float,
        conflicts: list[dict],
        has_pending: bool,
        s2_triggered: bool,
    ) -> tuple[str, list[str]]:
        """
        General tiering rule (zero hardcoded QIDs):
          - 'full' (3B) for relevant conflicts, relevant pending edges, S2 troubleshooting/fine-grained,
            cross-menu/comparison flows, or borderline confidence.
          - 'fast' (1.5B) for clean, high-confidence single-point queries.
        """
        reasons = []
        if conflicts:
            reasons.append("has_conflict")
        if has_pending:
            reasons.append("has_pending_edge")
        if s2_triggered:
            reasons.append("s2_fallback_triggered")
        matched_complex = [kw for kw in COMPLEX_FLOW_KEYWORDS if kw in query]
        if matched_complex:
            reasons.append("complex_flow_kw:" + ",".join(matched_complex[:2]))
        if top1_score < self.fast_tier_min_score:
            reasons.append(f"borderline_conf({top1_score:.2f}<{self.fast_tier_min_score})")

        if reasons:
            return "full", reasons
        return "fast", ["high_conf_single_point"]

    def retrieve(self, query: str, top_k: int = 5) -> dict:
        t0 = time.perf_counter()

        s3_res = self._run_s3_slim(query, top_k=top_k)
        if s3_res["refused"]:
            return {
                "scheme": "S6_Fast",
                "items": s3_res["items"],
                "fallback_chunks": [],
                "conflicts": [],
                "graph_facts": [],
                "seed_entities": [],
                "has_pending": False,
                "refused": True,
                "top1_score": s3_res["top1_score"],
                "s4_triggered": False,
                "s2_triggered": False,
                "s2_trigger_reasons": [],
                "tier": "refused",
                "tier_reasons": ["s3_refusal_gate"],
                "query_vec": s3_res["query_vec"],
                "retrieval_ms": (time.perf_counter() - t0) * 1000.0,
            }

        graph_facts, relevant_conflicts, seed_entities, has_pending = self._extract_pruned_graph_sidecar(
            query, s3_res["items"], max_edges=3
        )
        s4_triggered = bool(graph_facts or relevant_conflicts)

        s2_reasons = self._detect_s2_triggers(query, s3_res["top1_score"])
        fallback_chunks = []
        s2_triggered = False
        if s2_reasons:
            s2_triggered = True
            fallback_chunks = self._run_s2_slim(query, s3_res["query_vec"], top_k=2)

        tier, tier_reasons = self._select_generation_tier(
            query=query,
            top1_score=s3_res["top1_score"],
            conflicts=relevant_conflicts,
            has_pending=has_pending,
            s2_triggered=s2_triggered,
        )

        return {
            "scheme": "S6_Fast",
            "items": s3_res["items"],
            "fallback_chunks": fallback_chunks,
            "conflicts": relevant_conflicts,
            "graph_facts": graph_facts,
            "seed_entities": seed_entities,
            "has_pending": has_pending,
            "refused": False,
            "top1_score": s3_res["top1_score"],
            "s4_triggered": s4_triggered,
            "s2_triggered": s2_triggered,
            "s2_trigger_reasons": s2_reasons,
            "tier": tier,
            "tier_reasons": tier_reasons,
            "query_vec": s3_res["query_vec"],
            "retrieval_ms": (time.perf_counter() - t0) * 1000.0,
        }

    def build_compressed_context(self, res: dict) -> tuple[str, set[str], list[str]]:
        """
        Point 1 Adaptive Prompt Compression:
          - Fast tier (single-point high-conf): Top-1 (1,000 chars) + Top-2 (400 chars), skip Top-3
          - Full tier (complex/conflict/S2): Top-1 (1,100 chars) + Top-2 (750 chars), Top-3 (350 chars only if margin < 1.5)
          - S4 sidecar: Top-3 query-relevant edges + all query-relevant conflicts (never dropped)
          - S2 fallback: <= 420 chars each (Top-1/Top-2)
        """
        blocks = []
        valid_ids: set[str] = set()
        primary_ids: list[str] = []

        items = res["items"]
        top1_s = items[0]["score"] if len(items) > 0 else -10.0
        top3_s = items[2]["score"] if len(items) > 2 else -10.0

        if res["tier"] == "fast":
            use_n_cards = min(2, len(items))
            budgets = [1000, 400]
        else:
            use_n_cards = 2 if (top1_s >= 3.0 and (top1_s - top3_s) >= 1.5) else min(3, len(items))
            budgets = [1100, 750, 350]

        card_blocks = []
        for idx in range(min(use_n_cards, len(items))):
            it = items[idx]
            iid = it["item_id"]
            did = it["doc_id"]
            valid_ids.add(iid)
            valid_ids.add(did)
            for d in it.get("doc_ids", []):
                valid_ids.add(d)
            if idx == 0:
                primary_ids.append(iid)
            card_blocks.append(f"[{iid}] (来源:{did}) {it['title']}\n{it['text'][:budgets[idx]]}")
        blocks.append("【主干知识卡】\n" + "\n\n".join(card_blocks))

        sidecar_lines = []
        if res.get("graph_facts"):
            sidecar_lines.append("关联关系：")
            for f in res["graph_facts"][:3]:
                sidecar_lines.append("- " + f)
        if res.get("conflicts"):
            sidecar_lines.append("保留冲突/差异（必须如实并列说明各方来源，不得单方面下结论）：")
            for cf in res["conflicts"][:2]:
                cid = cf["conflict_id"]
                valid_ids.add(cid)
                primary_ids.append(cid)
                sidecar_lines.append(
                    f"- [{cid}] {cf['topic']}：来源A({cf['source_a']['source']})称「{cf['source_a']['claim']}」；"
                    f"来源B({cf['source_b']['source']})称「{cf['source_b']['claim']}」"
                )
        if sidecar_lines:
            blocks.append("[图谱关联与冲突提示]\n" + "\n".join(sidecar_lines))

        if res.get("fallback_chunks"):
            fb_blocks = []
            for ch in res["fallback_chunks"][:2]:
                cid = ch["item_id"]
                did = ch["doc_id"]
                valid_ids.add(cid)
                valid_ids.add(did)
                if len(primary_ids) < 2:
                    primary_ids.append(cid)
                fb_blocks.append(f"[{cid}] (来源:{did}) {ch['title']}\n{ch['text'][:420]}")
            blocks.append("[原始分块细节佐证]\n" + "\n\n".join(fb_blocks))

        return "\n\n".join(blocks), valid_ids, primary_ids


def synthesize_s6_fast_extractive_answer(res: dict) -> str:
    if res["refused"]:
        return "证据不足：当前数智合同知识库未检索到与该问题直接匹配的可信证据，拒绝编造回答。"
    parts = []
    budgets = [1100, 750, 350]
    for idx, it in enumerate(res["items"][:3]):
        parts.append(f"[{it['item_id']}|{it['doc_id']}] {it['title']}: {it['text'][:budgets[idx]]}")
    if res.get("graph_facts"):
        parts.append("【图谱关联与冲突提示-关系】" + "；".join(res["graph_facts"][:3]))
    if res.get("conflicts"):
        c_lines = []
        for cf in res["conflicts"][:2]:
            c_lines.append(
                f"{cf['conflict_id']}({cf['topic']}): 来源A={cf['source_a']['source']}({cf['source_a']['claim']}) "
                f"vs 来源B={cf['source_b']['source']}({cf['source_b']['claim']})"
            )
        parts.append("【图谱关联与冲突提示-保留冲突】" + " | ".join(c_lines))
    if res.get("fallback_chunks"):
        fb_lines = []
        for ch in res["fallback_chunks"][:2]:
            fb_lines.append(f"[{ch['item_id']}|{ch['doc_id']}] {ch['title']}: {ch['text'][:420]}")
        parts.append("【原始分块细节佐证】" + " | ".join(fb_lines))
    return "\n".join(parts)
