#!/usr/bin/env python3
"""
YonBIP CLM S6-Fast Q&A CLI
Supports single-question mode (--q "...") and interactive REPL mode.
Backends: local 1.5B/3B GGUF, or any OpenAI-compatible LLM API.
"""
import argparse
import hashlib
import os
import sys
import time

from functools import cached_property
from pathlib import Path
from src.atomic_rules import AtomicRules
from src.kb_loader import CLMKnowledgeBase
from src.citation_guard import is_refusal_text, sanitize_internal_paths
from src.s6_fast_engine import S6FastEngine, S6_FAST_SYSTEM_PROMPT, S6_FAST_API_SYSTEM_PROMPT
from src.citation_guard import validate_and_fix_citations
from src.semantic_cache import SemanticQueryCache, compute_kb_fingerprint
from src.llm_api import DEFAULT_API_MAX_TOKENS, OpenAICompatClient, load_dotenv, resolve_llm_config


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
        backend: str = "local",
        api_base_url: str = "",
        api_key: str = "",
        api_model: str = "",
    ):
        self.kb_dir = os.path.abspath(kb_dir)
        self.model_dir = os.path.abspath(model_dir)
        self.cache_dir = os.path.abspath(cache_dir)
        self.threads = threads
        self.n_gpu_layers = n_gpu_layers
        self.use_semantic_cache = use_semantic_cache
        self.backend = backend
        self.api_base_url = api_base_url
        self.api_key = api_key
        self.api_model = api_model

        self.rules = (AtomicRules(Path(self.kb_dir))
                      if (Path(self.kb_dir) / "corpus/atomic_rules.jsonl").exists() else None)
        namespace = f"rules-v1:{backend}:{api_model}:{api_base_url}:{compute_kb_fingerprint(self.kb_dir)}"
        self.kb_hash = hashlib.sha256(namespace.encode()).hexdigest()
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
        self._api_client = None

    @cached_property
    def kb(self):
        # Rules can run even if retrieval weights have not been downloaded.
        return CLMKnowledgeBase(
            kb_dir=self.kb_dir,
            cache_dir=self.cache_dir,
            model_cache_dir=os.path.join(self.model_dir, "fastembed"),
            threads=self.threads,
        )

    @cached_property
    def engine(self):
        return S6FastEngine(self.kb)

    def _get_api_client(self) -> OpenAICompatClient:
        if self._api_client is None:
            self._api_client = OpenAICompatClient(
                base_url=self.api_base_url,
                api_key=self.api_key,
                model=self.api_model,
            )
        return self._api_client

    def _get_llm(self, tier: str):
        # Import llama_cpp only for the local GGUF backend.
        import llama_cpp
        from llama_cpp import Llama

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

    def _generate(
        self,
        messages: list[dict],
        tier: str,
        stream: bool = False,
        on_token=None,
    ) -> dict:
        if self.backend == "api":
            return self._get_api_client().chat(
                messages=messages,
                max_tokens=DEFAULT_API_MAX_TOKENS,
                temperature=0.0,
                stream=stream,
                on_token=on_token,
            )

        llm = self._get_llm(tier)
        out = llm.create_chat_completion(
            messages=messages,
            max_tokens=220,
            temperature=0.0,
        )
        raw_answer = out["choices"][0]["message"]["content"].strip()
        return {
            "content": raw_answer,
            "usage": out.get("usage") or {},
            "raw": out,
        }

    def ask(self, question: str, stream: bool = False, on_token=None) -> dict:
        t0 = time.perf_counter()

        # Evaluate conditions before vector search or generative APIs.
        decision = self.rules.answer(question) if self.rules else None
        if decision is not None:
            elapsed = round((time.perf_counter() - t0) * 1000, 2)
            return {**decision, "backend": "offline", "tier": "rules",
                    "refused": decision["status"] == "unverified", "streamed": False,
                    "retrieval_ms": elapsed, "total_ms": elapsed, "gen_ms": 0.0,
                    "guard_rewritten": False}

        # Similar questions can differ in a single negation, number or version.
        # Use exact repeats only for this application's generated answers.
        if self.sem_cache is not None:
            raw_qv = self.kb.embed_query(question)
            hit = self.sem_cache.lookup(raw_qv, self.kb_hash, exact_query=question)
            if hit is not None:
                payload = hit["payload"]
                return {
                    "answer": payload["answer"],
                    "citations": payload.get("citations", []),
                    "tier": "cache_hit",
                    "cached_from_tier": payload.get("tier"),
                    "cache_similarity": hit["cache_similarity"],
                    "refused": payload.get("refused", False),
                    "backend": self.backend,
                    "retrieval_ms": 0.0,
                    "gen_ms": 0.0,
                    "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "streamed": False,
                    "guard_rewritten": False,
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
                "backend": self.backend,
                "retrieval_ms": round(res["retrieval_ms"], 1),
                "gen_ms": 0.0,
                "total_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "streamed": False,
                "guard_rewritten": False,
            }
        else:
            t_gen = time.perf_counter()
            ctx, valid_ids, primary_ids = self.engine.build_compressed_context(res)
            if self.backend == "evidence":
                return {"answer": "以下为检索资料，需结合实际版本和配置核对。\n" + sanitize_internal_paths(ctx),
                        "citations": [], "tier": "evidence", "backend": "evidence",
                        "refused": False, "retrieval_ms": res["retrieval_ms"], "gen_ms": 0.0,
                        "total_ms": round((time.perf_counter()-t0)*1000, 1),
                        "streamed": False, "guard_rewritten": False}
            has_pending_source = "【FAQ 摘要，原文待核】" in ctx
            if has_pending_source and self.backend == "api":
                # Never send locally added support-group summaries to an external backend.
                return {"answer":"匹配到待核实的本机资料，已停止外发。请改用本机查询。",
                        "citations":[],"tier":"local_only","backend":"offline","refused":True,
                        "retrieval_ms":res["retrieval_ms"], "gen_ms":0.0,
                        "total_ms":(time.perf_counter()-t0)*1000,"streamed":False,"guard_rewritten":False}
            user_msg = f"【检索证据】\n{ctx}\n\n【用户问题】\n{question}\n\n请严格基于上述证据作答："
            use_stream = bool(stream and self.backend == "api")
            sys_prompt = S6_FAST_API_SYSTEM_PROMPT if self.backend == "api" else S6_FAST_SYSTEM_PROMPT
            out = self._generate(
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_msg},
                ],
                tier=res["tier"],
                stream=use_stream,
                on_token=on_token if use_stream else None,
            )
            raw_answer = (out.get("content") or "").strip()
            guard = validate_and_fix_citations(raw_answer, valid_ids, primary_ids, force_refusal=False)
            gen_ms = (time.perf_counter() - t_gen) * 1000.0
            result = {
                "answer": ("涉及 FAQ 摘要，原文待核。\n" if has_pending_source else "") + guard["answer"],
                "citations": guard["final_cites"],
                "tier": "api" if self.backend == "api" else res["tier"],
                "tier_reasons": res["tier_reasons"],
                "s2_triggered": res["s2_triggered"],
                "conflicts": [c["conflict_id"] for c in res["conflicts"]],
                "prompt_tokens": (out.get("usage") or {}).get("prompt_tokens", 0),
                "refused": is_refusal_text(guard["answer"]),
                "backend": self.backend,
                "retrieval_ms": round(res["retrieval_ms"], 1),
                "gen_ms": round(gen_ms, 1),
                "total_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "streamed": use_stream,
                "guard_rewritten": guard["answer"] != raw_answer,
                "raw_answer": raw_answer,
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
    streamed = bool(res.get("streamed"))
    print("\n" + "=" * 60)
    if streamed and res.get("guard_rewritten"):
        print("[引用校验后]")
        print(res["answer"])
    elif not streamed:
        print(res["answer"])
    print("-" * 60)
    meta = [
        f"后端={res.get('backend', 'local')}",
        f"层级={res['tier']}",
        f"总耗时={res['total_ms']}ms",
        f"检索={res['retrieval_ms']}ms",
        f"生成={res['gen_ms']}ms",
    ]
    if res.get("rule_ids"):
        meta.append("规则=" + ",".join(res["rule_ids"]))
    if res.get("citations"):
        meta.append("来源=" + ",".join(res["citations"]))
    if res.get("cache_similarity"):
        meta.append(f"缓存相似度={res['cache_similarity']}")
    print(" | ".join(meta))
    print("=" * 60)


def _repo_root() -> str:
    return os.path.dirname(os.path.abspath(__file__))


def _make_prompt_reader():
    """Create an interactive line reader with proper CJK Backspace/editing on macOS/Linux."""
    try:
        from prompt_toolkit import PromptSession
        from prompt_toolkit.history import InMemoryHistory

        session = PromptSession(history=InMemoryHistory())

        def _read(prompt_text: str) -> str:
            return session.prompt(prompt_text)

        return _read
    except Exception:
        return input


def _print_stream_token(token: str):
    sys.stdout.write(token)
    sys.stdout.flush()


def main():
    parser = argparse.ArgumentParser(description="YonBIP 数智合同 S6-Fast 问答 CLI")
    parser.add_argument(
        "--kb-dir",
        default=os.path.join(_repo_root(), "kb_data"),
        help="结构化通用知识库根目录（默认仓库内 ./kb_data，包含 corpus/ graph/ normalized/ ontology/）",
    )
    parser.add_argument("positional_question", nargs="?", default=None, help="可选：直接传入单条问题")
    parser.add_argument("--q", "--question", dest="question", default=None, help="单次提问模式；省略则进入交互模式")
    parser.add_argument("--model-dir", default="./models", help="本地模型目录（默认 ./models）")
    parser.add_argument("--cache-dir", default="./cache", help="向量与语义缓存目录（默认 ./cache）")
    parser.add_argument("--threads", type=int, default=os.cpu_count() or 8, help="CPU 线程数")
    parser.add_argument("--n-gpu-layers", type=int, default=0, help="GPU 卸载层数（纯 CPU 填 0，有 GPU 建议填 -1）")
    parser.add_argument("--no-cache", action="store_true", help="禁用语义查询缓存")
    parser.add_argument(
        "--backend",
        choices=["auto", "api", "local", "evidence"],
        default="auto",
        help="生成后端：evidence（只在本机返回规则和检索资料）/ auto（默认，有 API 配置则走 API，否则本地 GGUF）/ api / local",
    )
    parser.add_argument("--base-url", default=None, help="OpenAI 兼容 API Base URL，例如 https://api.deepseek.com 或 http://127.0.0.1:11434/v1")
    parser.add_argument("--api-key", default=None, help="API Key；本地 Ollama / 内网 vLLM 可留空")
    parser.add_argument("--model", default=None, help="API 模型名，例如 deepseek-chat / qwen-plus / gpt-4o-mini")
    parser.add_argument("--no-stream", action="store_true", help="API 模式下关闭 SSE 流式输出")
    args = parser.parse_args()

    if args.backend != "evidence":
        load_dotenv()
    cfg = resolve_llm_config(
        backend=args.backend,
        base_url=args.base_url,
        api_key=args.api_key,
        model=args.model,
        load_env_file=False,
    )

    app = S6FastQAApp(
        kb_dir=args.kb_dir,
        model_dir=args.model_dir,
        cache_dir=args.cache_dir,
        threads=args.threads,
        n_gpu_layers=args.n_gpu_layers,
        use_semantic_cache=not args.no_cache,
        backend=cfg["backend"],
        api_base_url=cfg["base_url"],
        api_key=cfg["api_key"],
        api_model=cfg["model"],
    )

    stream = (cfg["backend"] == "api") and (not args.no_stream)

    single_q = args.question or args.positional_question
    if single_q:
        if stream:
            print()
        res = app.ask(single_q, stream=stream, on_token=_print_stream_token if stream else None)
        print_result(res)
        return

    mode = {"api": "API", "local": "本地 GGUF", "evidence": "本地规则和证据"}[cfg["backend"]]
    print(f"用友 BIP 数智合同（CLM）S6-Fast 问答助手已就绪（后端={mode}）。输入问题回车即可，输入 exit 退出。")
    read_line = _make_prompt_reader()
    while True:
        try:
            q = read_line("\n问题> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已退出。")
            break
        if not q or q.lower() in {"exit", "quit", "q"}:
            print("已退出。")
            break
        if stream:
            print()
        res = app.ask(q, stream=stream, on_token=_print_stream_token if stream else None)
        print_result(res)


if __name__ == "__main__":
    main()
