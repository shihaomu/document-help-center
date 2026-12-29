#!/usr/bin/env python3
"""
YonBIP CLM S6-Fast Local Q&A CLI
Supports single-question mode (--q "...") and interactive REPL mode.
100% local execution — zero external LLM API calls.
"""
import argparse
import os
import sys
import time
import llama_cpp
from llama_cpp import Llama

from src.kb_loader import CLMKnowledgeBase
from src.s6_fast_engine import S6FastEngine, S6_FAST_SYSTEM_PROMPT
from src.citation_guard import validate_and_fix_citations
from src.semantic_cache import SemanticQueryCache, compute_kb_fingerprint


class S6FastQAApp:
    def __init__(
        self,
        kb_dir: str,
        model_dir: str = "./models",
        cache_dir: str = "./cache",
        threads: int = 8,
        n_gpu_layers: int = 0,
        use_semantic_cache: bool = True,
        cache_threshold: float = 0.96,
    ):
        self.kb_dir = os.path.abspath(kb_dir)
        self.model_dir = os.path.abspath(model_dir)
        self.cache_dir = os.path.abspath(cache_dir)
        self.threads = threads
        self.n_gpu_layers = n_gpu_layers
        self.use_semantic_cache = use_semantic_cache

        self.kb = CLMKnowledgeBase(
            kb_dir=self.kb_dir,
            cache_dir=self.cache_dir,
            model_cache_dir=os.path.join(self.model_dir, "fastembed"),
            threads=threads,
        )
        self.engine = S6FastEngine(self.kb)
        self.kb_hash = compute_kb_fingerprint(self.kb_dir)
        self.sem_cache = (
            SemanticQueryCache(
                cache_path=os.path.join(self.cache_dir, "semantic_cache.json"),
                threshold=cache_threshold,
            )
            if use_semantic_cache
            else None
        )
        self._llm_fast = None
        self._llm_full = None

    def _get_llm(self, tier: str) -> Llama:
        llm_dir = os.path.join(self.model_dir, "llm")
        if tier == "fast":
            if self._llm_fast is None:
                p = os.path.join(llm_dir, "qwen2.5-1.5b-instruct-q4_k_m.gguf")
                if not os.path.exists(p):
                    raise FileNotFoundError(f"Missing 1.5B model: {p}. Run: python scripts/setup_models.py")
                self._llm_fast = Llama(
                    model_path=p,
                    n_ctx=3072,
                    n_threads=self.threads,
                    n_batch=512,
                    n_gpu_layers=self.n_gpu_layers,
                    verbose=False,
                )
                if hasattr(llama_cpp, "LlamaRAMCache"):
                    self._llm_fast.set_cache(llama_cpp.LlamaRAMCache(capacity_bytes=256 * 1024 * 1024))
            return self._llm_fast
        else:
            if self._llm_full is None:
                p = os.path.join(llm_dir, "qwen2.5-3b-instruct-q4_k_m.gguf")
                if not os.path.exists(p):
                    raise FileNotFoundError(f"Missing 3B model: {p}. Run: python scripts/setup_models.py")
                self._llm_full = Llama(
                    model_path=p,
                    n_ctx=3072,
                    n_threads=self.threads,
                    n_batch=512,
                    n_gpu_layers=self.n_gpu_layers,
                    verbose=False,
                )
                if hasattr(llama_cpp, "LlamaRAMCache"):
                    self._llm_full.set_cache(llama_cpp.LlamaRAMCache(capacity_bytes=256 * 1024 * 1024))
            return self._llm_full

    def ask(self, question: str) -> dict:
        t0 = time.perf_counter()

        # 1) Semantic Cache check
        raw_qv = self.kb.embed_query(question)
        if self.sem_cache is not None:
            hit = self.sem_cache.lookup(raw_qv, self.kb_hash)
            if hit is not None:
                payload = hit["payload"]
                return {
                    "answer": payload["answer"],
                    "citations": payload.get("citations", []),
                    "tier": "cache_hit",
                    "cached_from_tier": payload.get("tier"),
                    "cache_similarity": hit["cache_similarity"],
                    "refused": payload.get("refused", False),
                    "retrieval_ms": 0.0,
                    "gen_ms": 0.0,
                    "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }

        # 2) Layered S6-Fast retrieval
        res = self.engine.retrieve(question, top_k=5)
        if res["refused"]:
            answer = "证据不足：当前数智合同知识库未检索到与该问题直接匹配的可信证据，无法回答该问题。"
            result = {
                "answer": answer,
                "citations": [],
                "tier": "refused",
                "refused": True,
                "retrieval_ms": round(res["retrieval_ms"], 1),
                "gen_ms": 0.0,
                "total_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }
        else:
            t_gen = time.perf_counter()
            ctx, valid_ids, primary_ids = self.engine.build_compressed_context(res)
            user_msg = f"【检索证据】\n{ctx}\n\n【用户问题】\n{question}\n\n请严格基于上述证据作答："
            llm = self._get_llm(res["tier"])
            out = llm.create_chat_completion(
                messages=[
                    {"role": "system", "content": S6_FAST_SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                ],
                max_tokens=220,
                temperature=0.0,
            )
            raw_answer = out["choices"][0]["message"]["content"].strip()
            guard = validate_and_fix_citations(raw_answer, valid_ids, primary_ids, force_refusal=False)
            gen_ms = (time.perf_counter() - t_gen) * 1000.0
            result = {
                "answer": guard["answer"],
                "citations": guard["final_cites"],
                "tier": res["tier"],
                "tier_reasons": res["tier_reasons"],
                "s2_triggered": res["s2_triggered"],
                "conflicts": [c["conflict_id"] for c in res["conflicts"]],
                "prompt_tokens": out.get("usage", {}).get("prompt_tokens", 0),
                "refused": False,
                "retrieval_ms": round(res["retrieval_ms"], 1),
                "gen_ms": round(gen_ms, 1),
                "total_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }

        if self.sem_cache is not None:
            self.sem_cache.put(
                query=question,
                query_vec=raw_qv,
                kb_hash=self.kb_hash,
                payload={
                    "answer": result["answer"],
                    "citations": result["citations"],
                    "tier": result["tier"],
                    "refused": result["refused"],
                },
            )
        return result


def print_result(res: dict):
    print("\n" + "=" * 60)
    print(res["answer"])
    print("-" * 60)
    meta = [
        f"层级={res['tier']}",
        f"总耗时={res['total_ms']}ms",
        f"检索={res['retrieval_ms']}ms",
        f"生成={res['gen_ms']}ms",
    ]
    if res.get("citations"):
        meta.append("来源=" + ",".join(res["citations"]))
    if res.get("cache_similarity"):
        meta.append(f"缓存相似度={res['cache_similarity']}")
    print(" | ".join(meta))
    print("=" * 60)


def _repo_root() -> str:
    return os.path.dirname(os.path.abspath(__file__))


def main():
    parser = argparse.ArgumentParser(description="YonBIP 数智合同 S6-Fast 本地问答 CLI")
    parser.add_argument(
        "--kb-dir",
        default=os.path.join(_repo_root(), "kb_data"),
        help="结构化通用知识库根目录（默认仓库内 ./kb_data，包含 corpus/ graph/ normalized/ ontology/）",
    )
    parser.add_argument("--q", "--question", dest="question", default=None, help="单次提问模式；省略则进入交互模式")
    parser.add_argument("--model-dir", default="./models", help="本地模型目录（默认 ./models）")
    parser.add_argument("--cache-dir", default="./cache", help="向量与语义缓存目录（默认 ./cache）")
    parser.add_argument("--threads", type=int, default=os.cpu_count() or 8, help="CPU 线程数")
    parser.add_argument("--n-gpu-layers", type=int, default=0, help="GPU 卸载层数（纯 CPU 填 0，有 GPU 建议填 -1）")
    parser.add_argument("--no-cache", action="store_true", help="禁用语义查询缓存")
    args = parser.parse_args()

    app = S6FastQAApp(
        kb_dir=args.kb_dir,
        model_dir=args.model_dir,
        cache_dir=args.cache_dir,
        threads=args.threads,
        n_gpu_layers=args.n_gpu_layers,
        use_semantic_cache=not args.no_cache,
    )

    if args.question:
        res = app.ask(args.question)
        print_result(res)
        return

    print("用友 BIP 数智合同（CLM）S6-Fast 本地问答助手已就绪。输入问题回车即可，输入 exit 退出。")
    while True:
        try:
            q = input("\n问题> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已退出。")
            break
        if not q or q.lower() in {"exit", "quit", "q"}:
            print("已退出。")
            break
        res = app.ask(q)
        print_result(res)


if __name__ == "__main__":
    main()
