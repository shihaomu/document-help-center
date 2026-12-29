# 用友 BIP 数智合同（CLM）本地知识问答引擎（S6-Fast）

本仓库提供面向用友 BIP 数智合同（CLM）企业知识库的 **100% 本地化分层问答引擎（S6-Fast）**，基于「**本体知识卡主干（S3）+ 图谱只读侧挂（S4）+ 细粒度分块按需兜底（S2）**」架构，并集成 **Prompt 自适应压缩、Prefix Cache、确定性引用校验、1.5B/3B 分层生成与本地语义缓存**。

> **保密与数据边界说明**：本仓库包含代码、评测报告，以及脱敏后的结构化通用知识库 `kb_data/`（知识卡、图谱、分块、本体与评测集）。不包含内部原始文档（`raw/`）、现网截图或客户项目专属数据（`project/`）。`--kb-dir` 默认指向仓库内的 `./kb_data`。

---

## 一、架构与 S6-Fast 优化亮点

1. **三层检索与唯一拒答门控**
   - **主干（S3 知识卡+本体）**：BM25 + `bge-small-zh-v1.5` RRF 融合后取 **Top-6** 经 `bge-reranker-v2-m3-int8` 重排，并独占主拒答门控（守住 100% 不可答拒答与 0% 误拒答）。
   - **侧挂（S4 图谱只读增强）**：按问题词重叠度剪枝保留 **Top-3** 相关 1 跳关系边 + 相关 `conflicts.jsonl` 保留冲突与 `pending` 待验证标记。
   - **兜底（S2 细粒度分块）**：仅在低置信度、报错码/回调事件或字段/排查类问题时按需触发 Top-2 原始分块，绝不挤占主干知识卡排序。
2. **低耗时优化（纯 CPU 冷启动 P50 降幅 43.1%，热缓存 4.1 ms）**
   - **自适应上下文压缩 + Prefix Cache**：平均 Prompt Token 压缩约 **40%**，并开启 `llama.cpp` `LlamaRAMCache` 复用系统提示词 KV。
   - **确定性引用校验（`src/citation_guard.py`）**：自动清除未检索到的幻觉引用 ID，并在模型漏标方括号时补全已检索主干来源，引用忠实度达 **100%**。
   - **1.5B / 3B 分层生成**：高置信单点功能/菜单/规则题走 `Qwen2.5-1.5B-Instruct`，跨菜单流向/冲突/故障排查题走 `Qwen2.5-3B-Instruct`。
   - **本地语义缓存（`src/semantic_cache.py`）**：基于归一化向量（`cosine >= 0.96`）与知识库内容指纹 `kb_hash` 做本地缓存，重复/高频问题 **< 10 ms** 返回。

---

## 二、S1–S6-Fast 基准评测对比总览

在同一冻结知识库（156 张通用知识卡 / 169 节点 / 182 边 / 14 冲突 / 3,064 有效分块，30 题检索集 + 8 题纯 CPU 本地 LLM 真实问答）上的对比结果：

| 方案 | 30 题 Hit@5 | MRR@5 | Cit@3 | 30 题拒答 / 误拒答 | 30 题检索 P50 | 8 题 LLM 要点覆盖 | LLM 引用忠实度 | LLM 冲突保留 | 纯 CPU 冷启动 LLM P50 | 热缓存 P50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S1. 纯向量分块 RAG | 76.92% | 0.555 | 34.62% | 75% / 0% | 15.9 ms | 42.9% | - | 0.0% | 12.70 s | - |
| S2. 混合+重排分块 RAG | 92.31% | 0.769 | 44.87% | 50% / 0% | 1,980 ms | 57.1% | - | 0.0% | 15.20 s | - |
| S3. 知识卡+本体 RAG | 100.00% | 0.981 | 79.49% | 100% / 0% | 1,642 ms | 75.0% | 42.9% | 50.0% | 24.09 s | - |
| S4. GraphRAG | 92.31% | 0.835 | 61.54% | 100% / 19.2% | 1,760 ms | 71.4% | - | 50.0% | 24.40 s | - |
| S5. 路由混池混合 RAG | 100.00% | 0.942 | 78.21% | 75% / 0% | 2,070 ms | 66.4% | 57.1% | 50.0% | 22.04 s | - |
| S6. 分层（S3+S4+S2） | 100.00% | 0.981 | 79.49% | 100% / 0% | 1,554 ms | 80.71% | 71.43% | 100.0% | 34.57 s | - |
| **S6-Fast（本仓库）** | **100.00%** | **0.981** | **83.33%** | **100% / 0%** | **1,155 ms** | **87.86%** | **100.00%** | **100.0%** | **19.68 s**（1.5B 层 **14.78 s**） | **4.09 ms** |

完整逐题对比见 `reports/s6_fast_report.md`、`reports/s6_vs_s3_s5_report.md` 与 `reports/qa_benchmark_report.md`。

---

## 三、快速上手（本地运行）

克隆仓库后即可使用内置的 `./kb_data`，无需再单独准备知识库目录。

```bash
git clone https://github.com/shihaomu/document-help-center.git
cd document-help-center
pip install -r requirements.txt
python scripts/setup_models.py
python ask.py
```

### 1. 环境准备（Python 3.10+）

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

> **GPU 加速说明**：若本机有 NVIDIA GPU（CUDA）或 Apple Silicon（Metal），安装对应加速版 `llama-cpp-python` 后，在运行 `ask.py` 时加 `--n-gpu-layers -1`，冷启动整段生成可从纯 CPU 的 ~19s 降至 **1–2 秒内**。

### 2. 下载本地模型（仅首次需要，约 3.6 GB）

```bash
python scripts/setup_models.py
```

### 3. 结构化知识库目录（默认 `./kb_data`）

仓库已内置脱敏后的结构化通用知识库，`--kb-dir` 默认指向 `./kb_data`。目录包含以下只读文件：

```text
kb_data/
├── manifest.jsonl
├── corpus/knowledge_cards.jsonl
├── graph/nodes.jsonl
├── graph/edges.jsonl
├── graph/conflicts.jsonl
├── graph/evidence_map.jsonl
├── normalized/chunks.jsonl
├── ontology/entity_synonyms.json
├── evaluation/test_set.jsonl
├── evaluation/extra_test_set.jsonl
└── node-study/数智合同全节点功能与数据流向全景手册.md
```

首次运行会自动在 `./cache/` 下生成 `card_embs.npy` 与 `chunk_embs.npy` 向量缓存。

### 4. 单次提问与交互式问答

```bash
# 交互式问答 CLI（默认使用 ./kb_data）
python ask.py

# 单次提问
python ask.py --q "合同中心目前汇总了哪些来源的合同数据？"

# GPU 加速模式
python ask.py --n-gpu-layers -1
```

### 5. 运行本地评测

```bash
# 仅跑检索评测（Layer A；默认加载 test_set.jsonl + extra_test_set.jsonl）
python scripts/run_benchmark.py

# 检索 + 本地大模型真实生成评测（Layer A + B）
python scripts/run_benchmark.py --with-llm --llm-limit 8
```
