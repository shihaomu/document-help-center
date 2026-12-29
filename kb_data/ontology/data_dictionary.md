# YonBIP 数智合同（CLM）领域本体与数据字典（Pilot v1.1）

## 1. 设计原则
- 本体是知识图谱的 Schema，而非图谱实例本身。
- 所有类、属性、关系、同义词与禁止合并规则均基于已采集的帮助中心文档（47 篇）、OneDrive 场景方案/培训手册（30 份）及云领集团系统实测观察（OBS-001~OBS-004：含初期调研、42 节点全量只读实测与流向验证、应用平台电子签配置 9 页面实测及 12-28 实测观察）。
- 明确区分文档证据 (document) 与系统实测观察 (system_observation)。

## 2. 本体类别（7 大类）
| 类别ID | 中文名 | 前缀 | 核心说明 | 关键约束 |
| --- | --- | --- | --- | --- |
| BusinessObject | 业务对象 | BO: | 数智合同全生命周期中被创建、审批、签署、履约、变更或查询的核心业务实体。 | 必须至少关联一条原始文档或系统实测证据 ID |
| BusinessScenario | 业务场景 | SCEN: | 合同全生命周期中的端到端业务场景（如 CLM-01 合同缔约、CLM-02 合同履约、CLM-03 合同数据查询与分析）。 | lifecycle_stage 必须属于 {合同准备, 合同缔约, 合同履约, 查询与分析} |
| SystemFeature | 系统功能 | FEAT: | YonBIP 数智合同及上下游云服务的模块、菜单、功能节点、按钮与关键字段。 | feature_kind 必须属于 {module, menu, button, field, report}; 同名不同业务域菜单不得合并（如 数智合同-合同中心 vs 费控/财务会计-合同台账） |
| BusinessRule | 业务规则 | RULE: | 约束菜单操作、字段显隐、状态流转、编号生成、数据权限和跨模块推送的规则。 | rule_type 必须属于 {precondition, validation, calculation, state_transition, exception, permission, integration} |
| Process | 流程与状态 | PROC: | 业务流程、流程节点、操作步骤以及合同/单据状态值。 | process_kind 必须属于 {workflow, step, state} |
| UserRole | 用户角色 | ROLE: | 在数智合同中承担起草、审批、签署、变更、台账管理或配置职责的角色。 | 无 |
| KnowledgeEvidence | 知识证据 | EV: | 可追溯至原始文档、章节/幻灯片页码、版本及系统实测记录的最小证据引用。 | evidence_type 必须属于 {document, system_observation} |

## 3. 允许的关系类型（11 类有向语义关系）
| 关系谓词 | 中文语义 | 定义域 | 值域 | 说明 |
| --- | --- | --- | --- | --- |
| MANAGES | 管理 | SystemFeature | BusinessObject | 菜单/模块管理业务对象 |
| OPERATES_ON | 操作 | SystemFeature | BusinessObject | 功能/按钮操作业务对象 |
| DEPENDS_ON | 依赖前置条件 | SystemFeature, Process | BusinessRule, Process, SystemFeature | 操作或节点依赖前置条件/配置/权限 |
| PRODUCES | 产生数据 | SystemFeature, Process | BusinessObject | 操作产生新单据、编号或记录 |
| FLOWS_TO | 数据流向下游菜单 | SystemFeature, BusinessObject | SystemFeature, BusinessObject | 数据从一个菜单/对象流向下游菜单/对象 |
| TRIGGERS_STATE | 触发状态变化 | SystemFeature, Process | Process | 操作触发业务对象状态跃迁 |
| HAS_PERMISSION | 拥有操作权限 | UserRole | SystemFeature | 角色拥有菜单或按钮操作权限 |
| CONSTRAINS | 约束操作 | BusinessRule | SystemFeature, Process, BusinessObject | 业务规则约束操作、字段或状态流转 |
| PART_OF | 属于 | SystemFeature, Process, BusinessScenario | SystemFeature, BusinessScenario, Process | 菜单归属模块或步骤归属流程 |
| CONFIGURES | 配置控制 | SystemFeature | BusinessRule, SystemFeature | 基础准备/配置节点控制下游业务行为 |
| SUPPORTED_BY | 由原始证据支持 | BusinessObject, BusinessScenario, SystemFeature, BusinessRule, Process, UserRole | KnowledgeEvidence | 知识事实与原始证据的追溯关系 |

## 4. 实体对齐与禁止合并规则
### 4.1 规范名称与同义词对齐
| 规范实体ID | 规范名称 | 同义词/别名 | 对齐依据 |
| --- | --- | --- | --- |
| FEAT:HC:HC-003 | 合同中心 | 合同中心(ContractCenter), CLM合同中心, 合同综合查询 | 财务云->数智合同->合同中心->合同中心 |
| FEAT:HC:HC-007 | 合同属性配置 | 合同配置, CLM合同配置 | 帮助中心标题为合同配置，菜单路径为合同属性配置(CLMContractConfiguration) |
| FEAT:HC:HC-006 | 合同变更类别 | 合同变更类型 | 帮助中心目录名为合同变更类别，文档标题为合同变更类型 |
| FEAT:HC:HC-013 | 合同审查分类 | 合同审核分类 | 帮助中心目录名为合同审查分类，文档标题为合同审核分类 |
| FEAT:HC:HC-014 | 合同审查方案 | 合同审核方案 | 帮助中心目录名为合同审查方案，文档标题为合同审核方案 |
| FEAT:HC:HC-015 | 合同审查项 | 合同审核项 | 帮助中心目录名为合同审查项，文档标题为合同审核项 |
| FEAT:HC:HC-031 | 合同审批 | 审批中心-合同审批 | 数智合同->合同缔约中心->合同审批 |
| FEAT:HC:HC-034 | 我的签署 | 合同签署(我的签署) | 帮助中心文档标题为合同签署，目录为我的签署 |
| FEAT:HC:HC-047 | 签署管理 | 合同签署(签署管理) | 帮助中心文档标题为合同签署，目录为通用合同缔约/签署管理 |
| FEAT:MENU:FinanceContractLedger | 财务合同台账(费控云/财务会计) | 合同台账(FKHT), 费控合同台账, 合同查询(财务会计), 收入合同/支出合同(原名) | 帮助中心 HC-044 明确说明财务合同台账（原：收入合同、支出合同），系统实测证实费控云与财务会计合同查询指向同一 FKHT 台账 |

### 4.2 同名异义禁止合并清单
- **FEAT:HC:HC-003 (数智合同/合同中心)** vs **FEAT:MENU:FinanceContractLedger (费控云&财务会计/合同台账 FKHT)**：帮助中心二级目录 ContractTZ 曾命名为合同台账，但其下属合同中心是业财法统一查询视图；费控云/财务会计的合同台账承载 FKHT 支出/付款计划与财务履约，两者写入条件与业务含义完全不同，禁止合并。
- **FEAT:HC:HC-034 (我的签署)** vs **FEAT:HC:HC-047 (签署管理)**：两篇帮助中心文档标题均为合同签署，但我的签署面向个人待签/已签任务，签署管理面向管理员查看电子签全量状态，禁止合并。
- **FEAT:HC:HC-044 (我的合同)** vs **FEAT:HC:HC-045 (合同管理)**：我的合同面向创建人/承办人本人维度；合同管理面向管理员全量视图并受合同信息对象数据权限控制，禁止合并。
- **FEAT:HC:HC-028 (我的变更)** vs **FEAT:HC:HC-026 (合同变更)**：我的变更仅管理本人为创建人/承办人的变更单；合同变更为通用合同变更全量视图，禁止合并。
