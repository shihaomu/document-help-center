"""Local-only CLM rule lookup. Missing facts stay unknown, never truthy by default."""
from collections import defaultdict
from pathlib import Path
import json
import re
import unicodedata


def rows(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def indexed(items, key):
    result = {}
    for item in items:
        if item[key] in result:
            raise ValueError(f"重复编号 {item[key]}")
        result[item[key]] = item
    return result


def corpus(root, filename):
    paths = (root / "corpus" / filename, root / "local" / filename)
    return [row for path in paths if path.exists() for row in rows(path)]


def read_chunks(root):
    data = indexed(rows(root / "normalized/chunks.jsonl"), "chunk_id")
    overrides = root / "local/chunk_overrides.jsonl"
    if overrides.exists():
        for key, row in indexed(rows(overrides), "chunk_id").items():
            if any(data[key][k] != row[k] for k in ("doc_id", "permission_scope", "retrieval_usable")):
                raise ValueError(f"不允许覆盖来源或访问范围 {key}")
            data[key] = row
    return data


def _switch(q, label):
    # Match only the switch's own clause. "没走" is an observation, not a setting.
    off = r"关闭|关掉|没有开启|未开启|没开启|未启用|没启用|禁用|不开启|不启用|取消勾选|未勾选"
    on = r"开启|启用|打开|勾选"
    values = set()
    for c in re.split(r"[,，。；;、]|(?:但是|同时|并且)", q):
        for m in re.finditer(rf"({off}|{on})(?:了|的是)?(?:线下签署)?{label}|{label}(?:开关)?(?:已经|设置为|设为|已|是|为)?({off}|{on}|是|否)", c):
            value = m[1] or m[2]
            if value == "是" and c[m.end():].startswith("否"):
                continue
            if re.search(r"是否|怎么|如何|需不需要|要不要|需要|可以|能否", c[:m.start()]) or c[m.end():].startswith(("吗","了没","还是")):
                continue
            values.add(bool(re.fullmatch(on + "|是",value)))
    return values.pop() if len(values) == 1 else None


def _route(q):
    """Conservative single-topic routing. Broad/compound questions stay with RAG."""
    def has(pattern):
        return bool(re.search(pattern, q))

    if has(r"报价|多少钱|定价|故障码|价格|几次|多少次|上周|昨天|排期|改版|记录数|谁操作|工单|接口|劳动合同|工资|转签历史|薪酬|怎么配置|在哪配置|在哪里配置|操作路径"):
        return []
    if has("水印") and has("下载|防篡改|篡改"):
        return [("watermark", {})]
    if has("变更") and not has("变更失败|变更前") and has("fkht|财务合同台账|费控") and has("版本"):
        return [("ledger", {})]
    if has("转签|(?:企业签|个人签|签署任务).{0,10}批量转给") and not has("相对方|签署方式|怎么操作|入口|按钮|查询|短信|通知|撤回|在哪|日志|费用|权限"):
        facts = {}
        personal, enterprise = has("个人签|个人主体"), has("企业签|企业主体")
        if personal != enterprise:
            facts["party"] = "personal" if personal else "enterprise"
        if has("已完成签署|已经签署完成|已经签完|已签完|已签署|签署已完成") and not has("未签|尚未"):
            facts["completed"] = True
        if has("批量|多笔|多份|多个任务"):
            facts["batch"] = True
            if has("不同的人|不同人|两个人|多人|不同的经办人|多个经办人|分别转给") and not has("是否|必须|只能"):
                facts["same_recipient"] = False
        if has("(未|没有|没|未完成|尚未|没完成)(经过|通过|进行|完成|做过)?实名") and not has("发起人|原经办人"):
            facts["verified"] = False
        return [("transfer", facts)]
    if has("变更") and has("冻结|终止|办结|锁定") and not has("状态调整|必填|怎么排查|排查处理|填写原因|失败之前|完成之前|权限|日志|怎么办|流程"):
        facts = {}
        if has("未完成|没完成|正在变更|变更中|变更进行中|变更期间|已发起变更|发起了变更"):
            facts["active"] = True
        elif has("变更(已经|已)?(完成|失败|成功|生效)") and not has("未失败|未成功|尚未"):
            facts["active"] = False
        return [("lock", facts)]
    if has("变更生效") and has("状态调整") and not has("推送|同步|回写"):
        return [("change", {})]
    if has("生效|冻结|办结|终止") and has("填.{0,3}原因") and not has("变更|排查"):
        return [("reason", {})]
    if has("线下") and has("签署管理|我的签署") and has("看不到|查不到|找不到|显示|进入"):
        return [("offline", {})]
    if has("线下") and has("用印|回传确认|人工确认") and not has("完整流程|签订日期|报错|节点路径|签署管理"):
        topics = []
        for pattern, topic, field, label in [
            ("用印", "stamp", "stamp_enabled", "用印申请"),
            ("回传确认|人工确认", "return", "confirm_enabled", "回传确认")
        ]:
            if has(pattern):
                val = _switch(q, label)
                topics.append((topic, {} if val is None else {field:val}))
        return topics
    if has("导出") and has("合同中心|合同管理") and has("勾选|没选|未选|没点|选择|选中") and not has("报表|字段|已勾选|已经选|都勾了|权限"):
        return [("export", {"menu":menu}) for name,menu in (("合同中心","center"),("合同管理","management")) if name in q]
    if has("合同属性配置") and has("重复|添加|几次|两次|唯一|只能配置|适用范围|已配置"):
        return [("config", {})]
    if has("起草|变更制单") and has("子表") and has("交集|展示|显示|显隐|看不到") and not has("金额|关联项目"):
        return [("table", {})]
    if has("合并回传") and has("数量|附件|校验"):
        return [("merge", {})]
    if has("正文附件") and has("多少|几个|几份|上限|数量|最多|能传|能上传|限制"):
        fields = {}
        if has("非明确型|其他型|其它型"):
            if not has("(?<!非)明确型"):
                fields["file_type"] = "other"
        elif has("明确型"):
            fields["file_type"] = "explicit"
        return [("file",fields)] + ([("limit",{})] if has("自定义|改成|指定") else [])
    if has("到期|结束日期") and has("终止") and has("自动|自己"):
        return [("end",{})]
    if has("合同金额|主表金额") and has("不可编辑|不能录入|不能改|改不了|无法输入|为0|无法编辑|手动录入"):
        facts = {}
        if has("未启用|没有开启|没开|关闭") and has("物料|标的物"):
            facts['details'] = False
        elif has("开启了|已启用|启用了") and has("物料|标的物"):
            facts['details'] = True
        return [("amount",facts)]
    return []


class AtomicRules:
    def __init__(self, root):
        root = Path(root)
        self.rules = indexed(corpus(root,"atomic_rules.jsonl"),"rule_id")
        self.groups = defaultdict(list)
        self.cards = indexed(corpus(root,"knowledge_cards.jsonl"),"card_id")
        self.chunks = read_chunks(root)
        self.evidence = indexed(rows(root/"graph/evidence_map.jsonl"),"evidence_id")
        self.conflicts = indexed(rows(root/"graph/conflicts.jsonl"),"conflict_id")
        entities = indexed(rows(root/"graph/nodes.jsonl"),"entity_id")
        self.allowed = defaultdict(dict)
        for rule in self.rules.values():
            card = self.cards[rule['card_id']]
            if rule['permission_scope'] != card['permission_scope'] or set(rule['entity_ids']) - entities.keys():
                raise ValueError(f"规则实体或范围错误 {rule['rule_id']}")
            if rule.get('conflict_id') and rule['conflict_id'] not in self.conflicts:
                raise ValueError(f"缺少差异记录 {rule['rule_id']}")
            if rule['review_status'] == 'card_only':
                if not rule.get('pending_evidence_ids') or rule['pending_evidence_ids'] != card['evidence_ids']:
                    raise ValueError(f"待核来源不匹配 {rule['rule_id']}")
            elif rule['review_status'] == 'source_linked' and rule.get('evidence'):
                for ref in rule['evidence']:
                    e = self.evidence[ref['evidence_id']]
                    chunk = self.chunks[e['chunk_id']]
                    if (not chunk['retrieval_usable'] or e["doc_id"] != chunk['doc_id']
                            or ref['evidence_id'] != "EV:" + chunk["chunk_id"]
                            or e.get("permission_scope") != chunk.get("permission_scope")
                            or not ref['quote'] or ref['quote'] not in chunk['text']):
                        raise ValueError(f"规则原文无法核验 {rule['rule_id']}")
            else:
                raise ValueError(f"缺少已关联证据 {rule['rule_id']}")
            topic = rule['topic']
            self.groups[topic].append(rule)
            for field,value in {**rule['conditions'],**rule.get('block_if',{})}.items():
                self.allowed[topic].setdefault(field,set()).add(value)

    def _resolved(self,eid):
        e=self.evidence.get(eid)
        c=self.chunks.get(e['chunk_id']) if e else None
        return c and c['retrieval_usable'] and e['doc_id']==c['doc_id']

    def audit(self):
        unresolved = [c for c in self.cards.values() if not c.get('evidence_ids') or
                      not all(self._resolved(e) for e in c['evidence_ids'])]
        faq = [c for c in unresolved if c['card_type']=='官方FAQ卡']
        return dict(cards=len(self.cards),rules=len(self.rules),
                    source_linked=sum(r["review_status"]=="source_linked" for r in self.rules.values()),
                    usable_chunks=sum(c['retrieval_usable'] for c in self.chunks.values()),
                    unresolved_regular_cards=len(unresolved)-len(faq),unresolved_faq_cards=len(faq),
                    unresolved_faq_references=len({e for c in faq for e in c['evidence_ids'] if not self._resolved(e)}),
                    broken_mappings=sum(not self._resolved(e) for e in self.evidence))

    def evaluate(self,topic,facts,version=None,strict=False):
        """Structured API. All specified conditions are ANDed. Omitted facts are unknown."""
        if topic not in self.groups:
            raise ValueError(f"未知主题 {topic}")
        for k,v in facts.items():
            options=self.allowed[topic].get(k)
            if not options or not (type(v) is bool and all(type(x) is bool for x in options)
                                   or isinstance(v,str) and v in options):
                raise ValueError(f"非法条件 {k}={v}")
        rules=self.groups[topic]
        versions={r['version'] for r in rules if r['version']}
        if version and versions and version not in versions:
            return self.unknown("仅有 "+"/".join(sorted(versions))+" 版本依据，无法确认所问版本。")
        if version and not versions and not all(
                version == '6.0' and '6.0' in (self.cards[r['card_id']].get('version') or '')
                for r in rules):
            return self.unknown("现有依据未明确覆盖所问版本，请查对应版本文档。")
        matched=[r for r in rules if (not version or r['version'] in (None,version)) and
                 all(k not in facts or facts[k]==v for k,v in r["conditions"].items())]
        if not matched:
            return self.unknown("当前条件没有匹配的规则。")
        if topic=="transfer" and facts.get("party")=="personal":
            matched=[r for r in matched if r["conditions"].get("party")=="personal"]
        status="matched"
        clauses, citations, evidence=[],[],[]
        if not version and versions:
            if len(versions)>1:
                clauses.append("请按实际版本区分。")
                status="conditional"
            else:
                clauses.append("依据 YonBIP "+next(iter(versions))+" 资料。")
        if any(set(r['conditions'])-facts.keys() for r in matched):
            status="conditional"
            if topic in ("stamp","return"):
                clauses.append("请核对当前合同类型的【合同属性配置】。")
        if any(r.get("block_if") and all(facts.get(k)==v for k,v in r['block_if'].items()) for r in matched):
            status="blocked"
            clauses.insert(0,"当前条件不支持该操作。")
        for r in matched:
            if r["review_status"]=="card_only":
                if strict:
                    return self.unknown("只有待核实的 FAQ 摘要，严格模式下不作结论。")
                if status!='provisional':
                    clauses.append("FAQ 摘要，原文待核。")
                status='provisional'
                ids=[r['card_id']]
            else:
                ids=[]
                for ref in r['evidence']:
                    meta=self.evidence[ref["evidence_id"]]
                    ids.append(meta["chunk_id"])
                    evidence.append(dict(**ref,location=meta.get('location'),title=meta['title']))
            if r.get("conflict_id"):
                ids.append(r['conflict_id'])
                state=self.conflicts[r['conflict_id']]['review_status']
                status='pending' if state.startswith('pending') else 'conflict'
            citations.extend(ids)
            clauses.append(r['conclusion']+''.join('['+key+']' for key in ids))
        return dict(answer='\n'.join(clauses),status=status,rule_ids=[r['rule_id'] for r in matched],
                    citations=list(dict.fromkeys(citations)),evidence=evidence,topic=topic,facts=facts)

    @staticmethod
    def unknown(reason):
        return dict(status='unverified',answer=reason,citations=[],rule_ids=[],evidence=[])

    def answer(self,question,strict=False):
        q=re.sub(r"\s+","",unicodedata.normalize('NFKC',question)).lower()
        routes=_route(q)
        if not routes or any(topic not in self.groups for topic,_ in routes):
            return None
        versions=set(re.findall(r'v?3[_-]?r6|r6|v\d+(?:\.\d+)*|(?<!\d)\d+\.\d+(?=版|合并|个人签|企业签)',q))
        versions={'R6' if v.endswith('r6') else {'5.0':'5','6':'6.0'}.get(v.lstrip('v'),v.lstrip('v')) for v in versions}
        if len(versions)>1 and not (versions=={'5','R6'} and routes[0][0]=='merge'):
            return self.unknown("请分别查询各版本，当前不能确认跨版本结论。")
        version=next(iter(versions)) if len(versions)==1 else None
        results=[self.evaluate(topic,facts,version,strict) for topic,facts in routes]
        if len(results)==1:
            return results[0]
        return dict(status=next((r['status'] for r in results if r['status']!='matched'),'matched'),
                    answer='\n'.join(dict.fromkeys(r['answer'] for r in results)),
                    **{key:[v for r in results for v in r[key]] for key in ('citations','rule_ids','evidence')})
