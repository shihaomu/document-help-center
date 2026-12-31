"""Mine traceable proposals from normalized chunks. No network or LLM required."""
from __future__ import annotations

from collections import defaultdict, Counter
import hashlib
import json
import re
import unicodedata


# Bump on any grammar change so cached extractions cannot survive it.
GRAMMAR = "clm-2"
SCOPES = {"公开文档", "企业内部-产品运营", "企业内部-实测记录"}
SWITCH = re.compile(
    r'(?P<label>(?:[\u4e00-\u9fff]{1,12})?是否(?:开启|启用|允许|支持|需要|使用)?[\u4e00-\u9fffA-Za-z0-9]{2,20})'
    r'[”"]?\s*[:：]\s*[【“「"]是[】”」"]\s*[:：]?\s*(?:代表)?(?P<yes>.+?)'
    r'[；;。]\s*[【“「"]否[】”」"]\s*[:：]?\s*(?:代表)?(?P<no>.+)'
)
CLAUSE = re.compile(
    r'(?:如果|若|当(?!前))(?P<if>[^；;。！？\n]{2,64}?)[，,]\s*(?:则|就)?'
    r'(?P<modal>不允许|不支持|不能|禁止|不可|无法|必须|需要|允许|支持|可以|可进行|可)'
    r'(?P<value>[^；;。！？\n]{1,95})'
)
MODAL = {
    "不允许":"deny", "不支持":"deny", "不能":"deny", "禁止":"deny", "不可":"deny",
    "无法":"deny", "必须":"require", "需要":"require", "允许":"allow", "支持":"allow",
    "可以":"allow", "可进行":"allow", "可":"allow",
}
STATE = re.compile(r"(停用态|启用态|草稿态|开立态|已审批|未审批|已生效)时才(?:可以|能|可)(?:进行)?(编辑|删除|修改|撤回)(?:[和与及、](编辑|删除|修改|撤回))?(?:操作)?")
UNIQUE = re.compile(r"(?:同一|一)个([^，,。；;：:\s]{2,16})[，,]?只能(?:有|添加)(?:一|1)(?:个|条|次)([^，,。；;！\n]{2,35})")
QUANTITY = re.compile(r"(?:最多|至多|不能超过|不超过|上限为)\s*(\d{1,5})\s*(个|条|份|天|次|人|小时|分钟)")
BODY = re.compile(r"[^\n\r]+")
BULLET = re.compile(r"^(?:(?:[-•*]|\d{1,2}[.、])\s*)+")
SENTENCE = re.compile(r"[^。！？；;\n]+")
SYMBOLS = re.compile(r"[\s*：:“”【】、，,。；;/]+")
OPPOSITES = {"deny", "allow"}


def digest(data):
    raw = json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def normalize(s):
    return SYMBOLS.sub("", unicodedata.normalize("NFKC", s)).lower()


def question_key(q):
    return re.sub(r"[\s，,。?？!！]+", "", unicodedata.normalize("NFKC", q)).lower()


def eligible(c):
    return (c.get("retrieval_usable") is True and c.get("permission_scope") in SCOPES
            and c.get("evidence_type") in ("document", "system_observation")
            and c.get("chunk_id", "").startswith(str(c.get("doc_id")) + "::"))


def extract(c):
    if not eligible(c):
        return []
    text = c["text"]
    result = []
    seen = set()
    title = c["title"]
    directory = c.get("directory") or ""
    subject = directory.split("/")[-1].strip() if c["source"] == "帮助中心" and "/" in directory else title
    signature = digest(c)

    def add(kind, field, conditions, action, effect, outcome, conclusion, start, end):
        quote = text[start:end]
        if not quote.strip() or not field or not outcome:
            return
        row = dict(kind=kind, subject=subject, field=field, conditions=conditions,
                   action=action, effect=effect, outcome=outcome, conclusion=conclusion,
                   quote=quote, start=start, end=end, chunk_id=c["chunk_id"], doc_id=c["doc_id"],
                   evidence_id="EV:"+c["chunk_id"], source=c["source"], title=title,
                   scope=c["permission_scope"], version=c.get("product_version") or "unknown",
                   location=c.get("section_path") or c.get("page_or_slide") or "",
                   source_digest=signature)
        # Repeated page headers and OCR lines in one chunk share the first citation.
        key = (kind, field, tuple(sorted(conditions.items())), action, effect, outcome, quote.strip())
        if key in seen:
            return
        seen.add(key)
        row["candidate_id"] = "C-" + digest(row)[:16]
        result.append(row)

    for line in BODY.finditer(text):
        raw = line.group()
        if (len(raw) > 900 or raw.lstrip().startswith(("!", "|", "http", "![", "#"))
                or "http://" in raw or "https://" in raw):
            continue
        s = BULLET.sub("", raw.strip()).replace("**", "").strip()
        if not s:
            continue
        begin, end = line.span()
        m = SWITCH.search(s)
        if m:
            field = re.sub("^.*?是否(?:开启|启用|允许|支持|需要|使用)?", "", m["label"])
            for flag, key in [(True,"yes"),(False,"no")]:
                branch = m[key].strip(" 。；;")
                if branch:
                    add("switch", field, {"enabled":flag}, "配置结果", "assign", branch,
                        f"{field}设为{'是' if flag else '否'}时，{branch}。", begin, end)
            continue
        if "是否" in s and re.search(r"[【“「][是否][】”」]",s):
            continue

        # Preserve the full line for attachment categories. The second clause
        # often inherits both the category and the business object.
        if "正文附件" in s and re.search("其他型|其他[”」]|非明确型",s):
            other = re.split(r"非明确型|其他型|其他[”」]",s,maxsplit=1)[1]
            amount = QUANTITY.search(other)
            value = None
            if amount:
                value = amount[1]
            elif re.search(r"不限制.{0,14}(个数|数量)|数量不限", other):
                value = "不限"
            if value:
                add("limit","正文附件",{"category":"其他型"},"上传数量","limit",value,
                    "其他型正文附件的上传数量" + ("不限。" if value=="不限" else f"最多为 {value} 个。"),
                    begin,end)
            if "明确型" in s and "非明确型" not in s and re.search(r"只能选择\s*1个合同文件",s):
                add("limit","正文附件",{"category":"明确型"},"上传数量","limit","1",
                    "明确型正文附件只能选择 1 个合同文件。",begin,end)
            if value:
                continue

        for piece in SENTENCE.finditer(raw):
            p = BULLET.sub("",piece.group().strip()).replace("**","").strip()
            if not 4 <= len(p) <= 220 or "？" in raw or "?" in raw:
                continue
            i, j = begin+piece.start(), begin+piece.end()
            state = STATE.search(p)
            if state:
                for action in filter(None, state.groups()[1:]):
                    add("state",subject,{"action":action},action,"require",state[1],
                        f"{subject}只有在{state[1]}才可以{action}。",i,j)
                continue
            unique = UNIQUE.search(p)
            if unique:
                add("limit",unique[2],{"per":unique[1]},"数量","limit","1",unique[0]+"。",i,j)
                continue
            m = CLAUSE.search(p)
            if m:
                cond = m["if"].strip(" ，,")
                value = m["value"].strip(" ，,。.")
                if not value or value.startswith(("能","是","以","通过以下")):
                    continue
                op = re.split("[，,（(]",value)[0].strip()
                op = re.sub(r"^(?:进行|执行)", "", op)
                if not op:
                    continue
                # Keep the whole clause (including any qualifiers before 如果).
                add("condition",subject,{"when":cond},op,MODAL[m["modal"]],
                    m["modal"]+value,p.rstrip(".")+"。",i,j)
                continue
            amount = QUANTITY.search(p)
            if amount and len(p) <= 120:
                field = re.split(r"[，,：:]",p[:amount.start()])[-1].strip() or subject
                add("limit",field,{},amount[2],"limit",amount[1],p+"。",i,j)
    return result


def same_scope_key(r):
    return (r["scope"],r["version"],normalize(r["subject"]),normalize(r["field"]),
            tuple(sorted(r["conditions"].items())),normalize(r["action"]))


def verify(c, item, evidence):
    m = evidence.get(item["evidence_id"])
    if not m:
        return False
    return (item["evidence_id"] == "EV:" + c["chunk_id"]
            and m.get("chunk_id") == item["chunk_id"] == c["chunk_id"]
            and m.get("doc_id") == item["doc_id"] == c["doc_id"]
            and m.get("permission_scope") == c["permission_scope"] == item["scope"]
            and m.get("source") == c["source"]
            and m.get("version") == c.get("product_version")
            and m.get("evidence_type") == c["evidence_type"]
            and item["quote"] == c["text"][item["start"]:item["end"]]
            and bool(item["quote"].strip()))


def scan(chunks, evidence, previous=None, existing=(), conflicts=()):
    previous = previous or {}
    old = previous.get("memo",{}) if previous.get("grammar")==GRAMMAR else {}
    indexed_refs = defaultdict(list)
    for rule in existing:
        for ref in rule.get("evidence",[]):
            indexed_refs[ref["evidence_id"]].append((rule["rule_id"],ref["quote"]))
    linked = defaultdict(set)
    for cf in conflicts:
        for ref in [cf[side]["evidence_id"] for side in ("source_a","source_b")] + cf.get("extra_evidence_ids",[]):
            linked[ref].add(cf["conflict_id"])

    memo, items, groups = {}, [], defaultdict(list)
    reused = 0
    for key, c in chunks.items():
        if not eligible(c):
            continue
        h = digest(c)
        if old.get(key,{}).get("signature") == h:
            extracted = old[key]["proposals"]
            reused += 1
        else:
            extracted = extract(c)
        memo[key] = dict(signature=h,proposals=extracted)
        for item in extracted:
            ref = item["evidence_id"]
            found = verify(c,item,evidence)
            known = [rid for rid, quote in indexed_refs[ref] if
                     normalize(quote) in normalize(item["outcome"] if item["kind"]=="switch" else item["quote"])]
            flags = sorted(linked[ref])
            state = ("unmapped" if not found else "covered" if known else
                     "context" if flags or c["evidence_type"]=="system_observation"
                     or "[图片OCR]" in c["text"] else "pending")
            r = dict(item,state=state,verified=found,known=known,related_conflicts=flags)
            items.append(r)
            groups[same_scope_key(r)].append(r)

    collisions = []
    for group in groups.values():
        effects = {x["effect"] for x in group}
        values = {normalize(x["outcome"]) for x in group}
        if (OPPOSITES <= effects or
                (len(values)>1 and effects in ({"limit"},{"assign"},{"require"}))):
            members = sorted(x["candidate_id"] for x in group)
            collision_id = "DIFF-" + digest(members)[:10]
            collisions.append(dict(id=collision_id, members=members))
            for x in group:
                x.update(state="conflict",conflict=collision_id)
    stats = dict(eligible=len(memo),extracted=len(memo)-reused,reused=reused,
                 added=len(memo.keys()-old.keys()),deleted=len(old.keys()-memo.keys()),
                 modified=len(memo.keys() & old.keys())-reused,
                 candidates=len(items),verified=sum(x["verified"] for x in items),
                 states=dict(Counter(x["state"] for x in items)))
    return dict(grammar=GRAMMAR,memo=memo,stats=stats,items=items,conflicts=collisions)


def publish(snapshot, decisions, cards):
    """Recreate released rules exclusively from fresh extractions and pinned reviews."""
    by_id = {r["candidate_id"]:r for r in snapshot["items"]}
    seen, stale, released, queries, alerts = set(), [], [], {}, []
    for d in decisions:
        cid = d["candidate_id"]
        if cid in seen:
            raise ValueError(f"重复复核 {cid}")
        seen.add(cid)
        if d["decision"] not in ("accept","reject","disclose"):
            raise ValueError("未知复核状态")
        if d["decision"]=="reject":
            continue
        r = by_id.get(cid)
        if d["decision"]=="disclose":
            peers = [by_id.get(k) for k in [cid]+d["others"]]
            if len(set([cid]+d["others"])) != len(peers):
                raise ValueError("重复的冲突证据")
            if r and d.get("route") == "file" and (r["field"] != "正文附件"
                    or r["conditions"] != {"category": "其他型"}):
                raise ValueError("附件冲突与指定场景不匹配")
            if (len(peers)<2 or not all(a and a["verified"] and a.get("conflict") for a in peers)
                    or len({a["conflict"] for a in peers})!=1
                    or set(a["candidate_id"] for a in peers) !=
                       {x["candidate_id"] for x in snapshot["items"] if x.get("conflict")==r["conflict"]}):
                stale.append(cid)
            else:
                alerts.append(peers)
            continue
        card = cards.get(d["card_id"])
        if (not r or r["state"]!="pending" or not card or r["scope"]!=card["permission_scope"]
                or not any(k.startswith("EV:"+r["doc_id"]+"::") for k in card["evidence_ids"])):
            stale.append(cid)
            continue
        rule_id = "AUTO-" + cid[2:]
        topic = "auto/" + cid
        if r["kind"] == "switch":
            topic = "switch/" + digest([r["chunk_id"], r["field"], r["scope"], r["version"]])[:16]
        version = re.fullmatch(r"(?:YonBIP\s*)?V?(\d+(?:\.\d+)?|R6)", r["version"], re.I)
        version = version[1].upper() if version else None
        version = {"5.0": "5", "6": "6.0"}.get(version, version)
        if not isinstance(d.get("questions"), list) or not d["questions"]:
            raise ValueError(f"未绑定问法 {cid}")
        for q in d.get("questions",[]):
            key = question_key(q)
            if not key or key in queries:
                raise ValueError(f"问法重复或为空 {key}")
            queries[key] = (topic,r["conditions"])
        released.append(dict(rule_id=rule_id,topic=topic,card_id=d["card_id"],product=card["product"],
                             module=card["module"],permission_scope=r["scope"],entity_ids=card["entity_ids"],
                             conditions=r["conditions"],conclusion=r["conclusion"],version=version,
                             review_status="source_linked",kind=r["kind"],field=r["field"],
                             block_if=r["conditions"] if r["effect"] == "deny" else {},
                             evidence=[dict(evidence_id=r["evidence_id"],quote=r["quote"])]))
    return dict(rules=released,stale=stale,queries=queries,alerts=alerts)
