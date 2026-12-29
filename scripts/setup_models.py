#!/usr/bin/env python3
"""
Download S6-Fast models into ./models/:
  - BAAI/bge-small-zh-v1.5 (ONNX embedding)
  - BAAI/bge-reranker-v2-m3-int8 (INT8 ONNX cross-encoder reranker)
  - Qwen/Qwen2.5-1.5B-Instruct-GGUF (qwen2.5-1.5b-instruct-q4_k_m.gguf, Fast tier)
  - Qwen/Qwen2.5-3B-Instruct-GGUF (qwen2.5-3b-instruct-q4_k_m.gguf, Full tier)

Use --retrieval-only to download only the lightweight retrieval models
(~650 MB) when generating answers through an OpenAI-compatible API.
"""
import argparse
import os
import time
from fastembed import TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
from huggingface_hub import hf_hub_download


def main():
    parser = argparse.ArgumentParser(description="下载 S6-Fast 所需本地模型")
    parser.add_argument("--model-dir", default="./models", help="模型保存目录（默认 ./models）")
    parser.add_argument("--threads", type=int, default=os.cpu_count() or 8)
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="仅下载检索/重排模型（约 650 MB），跳过 1.5B/3B GGUF 生成模型",
    )
    args = parser.parse_args()

    fe_dir = os.path.abspath(os.path.join(args.model_dir, "fastembed"))
    llm_dir = os.path.abspath(os.path.join(args.model_dir, "llm"))
    os.makedirs(fe_dir, exist_ok=True)

    t0 = time.time()
    emb = TextEmbedding("BAAI/bge-small-zh-v1.5", cache_dir=fe_dir, threads=args.threads)
    _ = list(emb.embed(["测试向量模型加载"]))
    print(f"[OK] BAAI/bge-small-zh-v1.5 ready in {time.time()-t0:.1f}s")

    t1 = time.time()
    rr = TextCrossEncoder("BAAI/bge-reranker-v2-m3-int8", cache_dir=fe_dir, threads=args.threads)
    _ = list(rr.rerank("合同中心", ["合同中心汇总了13类合同数据"]))
    print(f"[OK] BAAI/bge-reranker-v2-m3-int8 ready in {time.time()-t1:.1f}s")

    if args.retrieval_only:
        print("\n检索模型已就绪（已跳过本地 GGUF）。接入 API 后可运行: python ask.py --backend api")
        return

    os.makedirs(llm_dir, exist_ok=True)
    for repo, fn in [
        ("Qwen/Qwen2.5-1.5B-Instruct-GGUF", "qwen2.5-1.5b-instruct-q4_k_m.gguf"),
        ("Qwen/Qwen2.5-3B-Instruct-GGUF", "qwen2.5-3b-instruct-q4_k_m.gguf"),
    ]:
        t2 = time.time()
        p = hf_hub_download(repo_id=repo, filename=fn, local_dir=llm_dir)
        print(f"[OK] {fn} ready in {time.time()-t2:.1f}s -> {p}")

    print("\n所有本地模型已就绪，可运行: python ask.py --backend local")


if __name__ == "__main__":
    main()
