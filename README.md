# 用友 BIP 数智合同 · 规则问答与分层检索

系统先检查用户给出的业务条件。能够由规则回答时，直接返回结论、来源和摘句。没有对应规则时，完整问答入口继续使用 S6-Fast 的知识卡、图谱和原始分块。

公开版本有 34 条附原文的规则。其中 20 条直接维护，14 条由提取程序从原文重建。覆盖电子签转签、变更锁定、用印、签章、回传、自动定稿、无文件合同起草、配置修改和删除等场景。合同水印范围、财务台账版本号和其他型正文附件数量存在不同口径，问答会显示差异或提示待验证。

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

## 从文档提取业务规则

macOS 双击「启动规则提取.command」即可扫描并打开本机复核页。也可在项目目录执行以下命令。提取和问答仅依赖 Python 标准库。

~~~bash
python3 rule_pipeline.py
python3 rules_cli.py --evidence "自动定稿关闭了，审批后怎么办？"
python3 rules_cli.py --evidence "其他型正文附件一行最多几个？"
~~~

第一题命中关闭分支，返回手工定稿的依据。第二题中，HC-009 的 C002 写了不限制文件个数，C003 又有最多 10 个的括注。系统引用两段原文，保留限制范围尚未确认的提示。明确型有独立依据，仍可以回答。曾经仅依据摘要的附件数量与自定义上限规则不再参与判断。

### 复核与发布

打开 cache/rule-mining/review.html，按状态筛选或搜索原文、候选编号和问法。点开摘句可以查看来源、版本、权限和字符区间。该页面是只读快照。原句能被定位只说明引用可以核验。复核时还要检查主语、前置条件、例外和适用版本。

| 状态 | 处理办法 |
| --- | --- |
| 待复核 | 对照原文和适用场景，选同文档、同权限的知识卡并绑定具体问法。无匹配卡时需先补卡 |
| 缺证据映射 | 检查 evidence_map 的编号、来源、类型、文档、权限和版本，不可直接发布 |
| 须查上下文 | 检查关联差异、OCR 或实测记录，不可直接发布 |
| 结论冲突 | 比对同组原句，禁止单独发布。已绑定的附件冲突会在问答中并列披露 |
| 已有规则 / 已发布 | 已有原文规则覆盖，或通过复核记录加载 |
| 已驳回 | 不参与问答。撤销本机决定后可重新复核 |

以下示例以「合同识别规则」为例。先在复核页确认候选编号、卡片和原文，核实后再执行。发布会重新读取原文并校验，不从 HTML 或缓存导入结论。--question 可以重复使用。执行后刷新页面，重启已运行的问答程序。

~~~bash
python3 rule_pipeline.py approve C-e7c320f2f243c753 --card-id CARD-0017 --question "合同识别规则要在什么状态下才可以删除？"
python3 rules_cli.py --evidence "合同识别规则要在什么状态下才可以删除？"
python3 rule_pipeline.py revoke C-e7c320f2f243c753
~~~

使用 python3 rule_pipeline.py reject 候选编号 驳回候选。revoke 只撤销本机决定。共享记录在 [rule_reviews.jsonl](kb_data/corpus/rule_reviews.jsonl)，本机增量记录在 kb_data/local/rule_reviews.jsonl。两者都保存候选编号和复核决定，发布记录还包括卡片编号和问法。原文、权限、版本或提取结果发生变化会使原编号失效。新增冲突、证据断开或卡片不匹配也会暂停相关提取规则。此时复核页列出失效编号，扫描和 --check 返回非零退出码。

### 增量更新与边界

- 输入为 normalized/chunks.jsonl 及其本机覆盖。程序只处理已标记可检索且来源类型、权限范围符合要求的片段。扫描按片段内容和元数据摘要复用上次提取结果，每次重算证据、冲突与复核状态。使用 python3 rule_pipeline.py --full 强制全量扫描。
- 生成目录 cache/rule-mining/ 同时包含 candidates.jsonl、conflicts.jsonl 和 state.json。原文位置按 Python 字符索引从零计数，包含起点、不含终点。缓存、复核页、本机决定均可能含内部材料，默认不提交。
- 识别范围包括成对的是否开关、状态前提、条件限制和部分数量约束。同一片段重复的原句取首处。冲突检测比较权限、版本、对象、字段、条件和动作相同的候选，检查允许与禁止相反、限额差异等情况。表达不同的同义句可能漏检，文字差异也可能触发待核提示。
- 新提取规则默认按绑定问法匹配。对已复核的开关分支和部分状态、删除条件提供额外识别。问答启动时会从当前语料重建已发布规则。该步骤不依赖扫描缓存。扫描不改动原始分块、知识卡、证据映射或向量索引。

## 对比规则提取和模型提取

[离线基线报告](reports/semantic_baseline.md) 记录了 18 份公开帮助文档中 28 段原文的提取结果。试验标注覆盖 45 条业务事实，另有 4 道无依据问题。纯规则命中 19 条，漏掉 26 条。样本刻意包含并列操作、例外和组合条件，不能据此推算全库表现。当前没有已完成的模型成绩。

### 在本机运行

仅需 Python 3.10 或更高版本，无需安装向量库或本地大模型。macOS 双击「启动模型评测.command」会对固定样本调用项目配置的模型。启动器优先读取当前项目的 .env，找不到时尝试 ~/document-help-center/.env，再使用环境变量。请在启动前核对接口、模型和可用额度。密钥仅保存在本机，不要把它填进命令行参数或提交到 Git。

~~~bash
# 纯规则基线，全程离线
python3 semantic_benchmark.py

# 对照评测，读取项目 .env 或环境变量
python3 semantic_benchmark.py --api

# 如果原项目有独立配置文件，可指定文件路径
python3 semantic_benchmark.py --api --env-file "$HOME/document-help-center/.env"
~~~

使用项目已有的 OpenAI 兼容客户端，要求在同一配置来源内明确设置 LLM_BASE_URL（HTTPS）、LLM_MODEL、LLM_API_KEY，不会自动更换模型或服务。首次对照最多顺序发送 28 个请求。每次只提交系统提示、公开业务主题和一段公开原文。参考标注、评测问题、本机 FAQ 与本机覆盖不进入请求。

单次请求默认超时 120 秒，可用 --timeout 调整。响应截断、格式错误或连接失败会停止评分。重跑时按接口、模型、提示词、正文及来源摘要复用已完成的响应。--fresh 会忽略缓存，产生新请求。报告只记录本轮实际请求的用量。

| 本机文件 | 内容 |
| --- | --- |
| cache/semantic-eval/report.md | 最新逐题报告。运行未完成时仅显示纯规则结果 |
| cache/semantic-eval/result.json | 每组预测、命中与漏提、证据检查、冲突和问答选择 |
| cache/semantic-eval/review.jsonl | 待检查的候选及原文位置。模型未完成时只包含基线 |
| cache/semantic-eval/responses/ | 逐段缓存的已核验字段及拒绝原因，不保留原始接口响应 |

### 评测口径

- [样本清单](kb_data/evaluation/semantic/inputs.jsonl) 固定了文档片段、字符区间和摘要。[参考标注](kb_data/evaluation/semantic/gold.jsonl) 单独保存。全量引用发生变化时先复核标注，不要直接刷新摘要。
- 纯规则直接调用现有 extract。模型只返回动作、条件、效果类型、结果和原句。程序核对公开权限、来源、版本、证据编号及逐字引用，拒绝伪造的片段编号或原文。字符区间从 0 开始，左闭右开。
- 合并组按样本、动作、条件归并。效果类型不一致、数量或赋值结果不同的候选进入冲突列表。不同表述可能造成漏合并或误报，需要复核。所有实验输出均与正式规则库隔离。
- 采用一对一最大匹配，片段和效果类型须相同，动作、条件、结果须覆盖标注词组。允许同义词组时使用竖线分隔备选词。每条预测最多记一次命中。模型组对证据无效的条目按多提计数。精确率为命中数除以预测数，召回率为命中数除以标注数，F1 为二者的调和平均数。
- 问答环节禁止读取正确答案来选候选。三组都按动作、主题及条件的相邻双字重合度检索，最高分并列时拒答。命中要求所选事实和来源符合标注。这里没有调用生产 RAG 或生成模型撰写答案。

### 扩展到整段公开文档

运行 python3 semantic_benchmark.py --all-public 可离线扫描当前有完整映射的 134 个公开帮助中心片段。需要在本机对这些整段资料调用项目模型时，再显式加 --api，最多发送 134 个请求。结果单独写入 cache/semantic-public/，没有对应标注时不计算指标。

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
