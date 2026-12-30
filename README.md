# 用友 BIP 数智合同 · 规则问答与分层检索

系统先检查用户给出的业务条件。能够由规则回答时，直接返回结论、来源和摘句。没有对应规则时，完整问答入口继续使用 S6-Fast 的知识卡、图谱和原始分块。

公开版本包含 20 条附原文的规则，覆盖电子签转签、变更锁定、用印申请、回传确认、导出、配置、状态调整等场景。对合同水印范围和财务台账版本号两个存在分歧的问题，保留差异或标出待验证。

## 立即试用

使用 Python 3.10 或更高版本。在项目目录运行以下命令，无需网络、向量模型或 API Key。macOS 也可双击「启动规则问答.command」。

~~~bash
python3 rules_cli.py --evidence "企业签的待办批量转给两个人可以吗？"
python3 rules_cli.py --evidence "线下签署关闭用印申请，开启回传确认，怎么操作？"
python3 rules_cli.py --json "合同正在变更，可以终止吗？"
python3 rules_cli.py --check
~~~

第一题会指出批量任务必须转给同一个人，并定位到 OD-035 第 29 页。第二题分别判断两个开关，关闭用印申请允许直接回传，开启回传确认仍要求人工确认。第三题返回规则编号、识别到的事实、业务结论和原文。

| 输入情况 | 输出行为 |
| --- | --- |
| 条件充分 | 返回命中的业务规则及来源 |
| 缺少开关状态 | 并列说明不同设置的结果，提示核对配置 |
| 存在阻断条件 | 指出限制和原因。未发现阻断不等于有权限执行 |
| 指定版本缺少依据 | 返回 unverified，避免跨版本外推 |
| 文档与实测存在分歧 | 同时保留两方依据或明确待验证 |
| 仅有本机 FAQ 摘要 | 标记原文待核，只引用卡片。规则 CLI 的 --strict 会拒绝这类结论 |
| 没有对应规则 | 规则 CLI 提示未命中。完整入口继续检索 |

## 在本机运行完整问答

首次安装需要取得依赖和检索模型。已有环境可复用原有 Python 和 --model-dir。

~~~bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/setup_models.py --retrieval-only
python ask.py --backend evidence --q "合同中心目前汇总了哪些来源的合同数据？"
~~~

- **evidence** 在本机执行规则，未命中时展示检索资料，无需生成模型。macOS 的「启动本地问答.command」尝试使用已有环境和模型，默认离线。仅命中规则时可通过上面的独立规则 CLI 跳过加载检索模型。
- **local** 需要安装 requirements-local.txt 并运行 python scripts/setup_models.py 下载本地 GGUF。按问题复杂度使用 Qwen2.5 1.5B 或 3B。
- **api** 接受 OpenAI 兼容接口。在本机设置 LLM_BASE_URL、LLM_MODEL 及所需的 LLM_API_KEY。未命中规则时问题及检索材料可能发送给配置的服务，请先确认使用权限。勿提交 .env。开启流式时校验在输出完成后进行，建议审阅时加 --no-stream。
- **auto** 根据接口配置选择 API 或本地 GGUF。只需要查资料时请显式使用 evidence。

~~~bash
python ask.py --backend local --q "合同中心在哪？"
python ask.py --backend api --no-stream --q "合同中心在哪？"
~~~

## 维护与校验

[规则库](kb_data/corpus/atomic_rules.jsonl) 每行一条规则。[规则引擎](src/atomic_rules.py) 识别有限范围的中文问法，校验来源、版本和事实，也可以通过结构化调用跳过文本识别。

~~~python
from src.atomic_rules import AtomicRules

rules = AtomicRules("kb_data")
print(rules.evaluate("stamp", {"stamp_enabled": False}))
print(rules.evaluate("transfer", {"party": "enterprise", "batch": True,
                                   "same_recipient": False}, version="6.0"))
~~~

conditions 内所有已给定的条件必须一致。缺少事实时保留可能的分支。block_if 表示证据支持的阻断条件。evaluate 接收规范版本号，例如 6.0。原文引用记录 evidence_id 与精确摘句，加载时检查编号、分块、可检索状态、权限标记和摘句。摘句存在不保证自然语言结论正确，新增规则仍需业务审核。增加主题时同时补充问法识别及正反用例。

本机扩展目录 kb_data/local/ 被 Git 忽略，可选用 knowledge_cards.jsonl、atomic_rules.jsonl 和 rule_cases.jsonl。chunk_overrides.jsonl 提供本机分块替换，不能改变文档、权限范围或可检索状态。缺少原文的摘要用 card_only 和 pending_evidence_ids 标注。受信任的单机环境是当前适用范围，不提供多租户鉴权。

更新语料后请重启服务。向量缓存按有序内容与模型命名。生成结果只复用相同后端、知识库和完全相同的提问，避免一个否定词、数量或版本改变导致误用旧答案。

## 测试和指标

~~~bash
python3 rules_cli.py --check
python -m unittest discover -s tests -v
python scripts/test_llm_api_mock.py
python scripts/run_benchmark.py --backend local
~~~

--check 会核对证据并运行规则用例，含应命中、应保留条件、应拒绝跨版本外推和应回到检索的问题。--check --strict 还会因缺少原文的 FAQ 返回失败状态。测试和检索依赖 requirements.txt。模拟 API 脚本使用本地回环端口，受限环境可用单元测试中的进程内 HTTP 模拟。

检索使用 BM25 与 BGE 向量召回、RRF 融合和交叉编码重排，必要时追加原始分块。图谱补充一跳关系、例外和冲突适用条件。scripts/run_benchmark.py 的检索环节直接测试检索器，Hit@5 以来源文档为单位。规则回归、文档命中和生成答案正确性应分别评测。reports/ 保存历史实验，其候选数量、阈值与引用策略不同。历史百分比不能代表本版的实际准确率。引用后处理只清除已识别格式中的无效编号，不再为没有引用的结论自动添加来源。
