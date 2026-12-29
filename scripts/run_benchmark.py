#!/usr/bin/env python3
"""
Run S6-Fast retrieval (Layer A) and optional real local LLM (Layer B) benchmark
against a provided --kb-dir.
"""
import argparse
import json
import os
import statistics
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
from ask import S6FastQAApp
from src.llm_api import load_dotenv, resolve_llm_config
from src.s6_fast_engine import synthesize_s6_fast_extractive_answer


def _load_jsonl(path: str) -> list:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _default_questions(kb_dir: str) -> list:
    questions = _load_jsonl(os.path.join(kb_dir, "evaluation/test_set.jsonl"))
    extra_path = os.path.join(kb_dir, "evaluation/extra_test_set.jsonl")
    if os.path.exists(extra_path):
        questions.extend(_load_jsonl(extra_path))
    return questions


def main():
    load_dotenv()
    parser = argparse.ArgumentParser(description="运行 S6-Fast 本地评测")
    parser.add_argument(
        "--kb-dir",
        default=os.path.join(REPO_ROOT, "kb_data"),
        help="结构化知识库根目录（默认仓库内 ./kb_data）",
    )
    parser.add_argument(
        "--test-set",
        default=None,
        help="测试集 JSONL 路径（默认同时加载 <kb-dir>/evaluation/test_set.jsonl 与 extra_test_set.jsonl）",
    )
    parser.add_argument("--model-dir", default="./models")
    parser.add_argument("--cache-dir", default="./cache")
    parser.add_argument("--threads", type=int, default=os.cpu_count() or 8)
    parser.add_argument("--n-gpu-layers", type=int, default=0)
    parser.add_argument("--with-llm", action="store_true", help="同时运行真实本地 LLM 生成评测（较耗时）")
    parser.add_argument("--llm-limit", type=int, default=8, help="LLM 评测题目数量上限（默认 8）")
    parser.add_argument(
        "--backend",
        choices=["auto", "api", "local"],
        default="auto",
        help="生成后端：auto / api / local",
    )
    parser.add_argument("--base-url", default=None, help="OpenAI 兼容 API Base URL")
    parser.add_argument("--api-key", default=None, help="API Key；本地 Ollama / 内网 vLLM 可留空")
    parser.add_argument("--model", default=None, help="API 模型名")
    args = parser.parse_args()

    questions = _load_jsonl(args.test_set) if args.test_set else _default_questions(args.kb_dir)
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
        use_semantic_cache=False,
        backend=cfg["backend"],
        api_base_url=cfg["base_url"],
        api_key=cfg["api_key"],
        api_model=cfg["model"],
    )

    hits, mrrs, ref_ok, false_ref, times = [], [], [], [], []
    tier_counts = {"fast": 0, "full": 0, "refused": 0}
    for q in questions:
        res = app.engine.retrieve(q["question"], top_k=5)
        times.append(res["retrieval_ms"])
        tier_counts[res["tier"]] = tier_counts.get(res["tier"], 0) + 1
        if q.get("answerable", True):
            false_ref.append(1 if res["refused"] else 0)
            gdocs = set(q.get("gold_docs", []))
            hit, rr = 0, 0.0
            for rank, it in enumerate(res["items"][:5], 1):
                if set(it.get("doc_ids", [it["doc_id"]])) & gdocs:
                    hit = 1
                    if rr == 0.0:
                        rr = 1.0 / rank
            hits.append(hit)
            mrrs.append(rr)
        else:
            ref_ok.append(1 if res["refused"] else 0)

    print("=== Layer A Retrieval Summary ===")
    print(f"Questions: {len(questions)} | Hit@5: {sum(hits)/max(len(hits),1)*100:.2f}% | MRR@5: {sum(mrrs)/max(len(mrrs),1):.4f}")
    print(f"Refusal Acc: {sum(ref_ok)/max(len(ref_ok),1)*100:.1f}% | False Refusal: {sum(false_ref)/max(len(false_ref),1)*100:.1f}% | P50: {statistics.median(times):.1f} ms")
    print(f"Tier split: {tier_counts}")

    if args.with_llm:
        print(f"\n=== Layer B LLM Generation backend={cfg['backend']} (first {args.llm_limit} questions) ===")
        gen_times = []
        for q in questions[: args.llm_limit]:
            out = app.ask(q["question"], stream=False)
            if out["gen_ms"] > 0:
                gen_times.append(out["gen_ms"])
            print(f"[{q['qid']}] tier={out['tier']} ret={out['retrieval_ms']}ms gen={out['gen_ms']}ms cites={out['citations']}")
            print("  " + out["answer"].replace("\n", " ")[:120])
        if gen_times:
            print(f"Cold LLM P50: {statistics.median(gen_times)/1000:.2f}s")


if __name__ == "__main__":
    main()
