#!/usr/bin/env python3
"""
Download all required 100% local models for S6-Fast into ./models/:
  - BAAI/bge-small-zh-v1.5 (ONNX embedding)
  - BAAI/bge-reranker-v2-m3-int8 (INT8 ONNX cross-encoder reranker)
  - Qwen/Qwen2.5-1.5B-Instruct-GGUF (qwen2.5-1.5b-instruct-q4_k_m.gguf, Fast tier)
  - Qwen/Qwen2.5-3B-Instruct-GGUF (qwen2.5-3b-instruct-q4_k_m.gguf, Full tier)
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
    args = parser.parse_args()

    fe_dir = os.path.abspath(os.path.join(args.model_dir, "fastembed"))
    llm_dir = os.path.abspath(os.path.join(args.model_dir, "llm"))
    os.makedirs(fe_dir, exist_ok=True)
    os.makedirs(llm_dir, exist_ok=True)

    t0 = time.time()
    emb = TextEmbedding("BAAI/bge-small-zh-v1.5", cache_dir=fe_dir, threads=args.threads)
    _ = list(emb.embed(["测试向量模型加载"]))
    print(f"[OK] BAAI/bge-small-zh-v1.5 ready in {time.time()-t0:.1f}s")

    t1 = time.time()
    rr = TextCrossEncoder("BAAI/bge-reranker-v2-m3-int8", cache_dir=fe_dir, threads=args.threads)
    _ = list(rr.rerank("合同中心", ["合同中心汇总了13类合同数据"]))
    print(f"[OK] BAAI/bge-reranker-v2-m3-int8 ready in {time.time()-t1:.1f}s")

    for repo, fn in [
        ("Qwen/Qwen2.5-1.5B-Instruct-GGUF", "qwen2.5-1.5b-instruct-q4_k_m.gguf"),
        ("Qwen/Qwen2.5-3B-Instruct-GGUF", "qwen2.5-3b-instruct-q4_k_m.gguf"),
    ]:
        t2 = time.time()
        p = hf_hub_download(repo_id=repo, filename=fn, local_dir=llm_dir)
        print(f"[OK] {fn} ready in {time.time()-t2:.1f}s -> {p}")

    print("\n所有本地模型已就绪，可运行: python ask.py --kb-dir <知识库目录>")


if __name__ == "__main__":
    main()
