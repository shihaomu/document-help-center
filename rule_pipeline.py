"""Offline review queue for candidate business rules. Only explicit decisions persist."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from html import escape
import json
import os
from pathlib import Path
import tempfile

from src.atomic_rules import _route, corpus, indexed, read_chunks, rows
from src.rule_mining import publish, scan

HERE = Path(__file__).resolve().parent
STATES = {
    "conflict": "结论冲突", "pending": "待复核", "context": "须查上下文",
    "unmapped": "缺证据映射", "published": "已发布", "covered": "已有规则", "reject": "已驳回",
}
KINDS = {"state":"状态限制", "limit":"数量限制", "switch":"开关", "condition":"条件句"}


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def lines(items):
    return "".join(encode(x) + "\n" for x in items)


def write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as f:
        try:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
            f.close()
            os.replace(f.name, path)
        finally:
            Path(f.name).unlink(missing_ok=True)


@contextmanager
def review_lock(path):
    """Serialize local edits without leaving stale PID files on macOS/Linux."""
    import fcntl
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def review_items(snapshot, reviews, cards, published):
    decisions = indexed(reviews, "candidate_id")
    blocked = set(published["stale"])
    disclosed = {x["candidate_id"] for group in published["alerts"] for x in group}
    for x in snapshot["items"]:
        cid = x["candidate_id"]
        d = decisions.get(cid, {})
        state = x["state"]
        if d.get("decision") == "accept" and cid not in blocked:
            state = "published"
        elif d.get("decision") == "reject" and state != "conflict":
            state = "reject"
        choices = [k for k,c in cards.items() if x["scope"] == c["permission_scope"]
                   and any(t.startswith("EV:"+x["doc_id"]+"::") for t in c["evidence_ids"])]
        yield dict(x, review_state=state, matching_cards=choices, disclosed=cid in disclosed,
                   questions=d.get("questions", []), selected_card=d.get("card_id"))


def render(snapshot, reviews, cards, published):
    items = list(review_items(snapshot, reviews, cards, published))
    counts = Counter(x["review_state"] for x in items)
    stats = snapshot["stats"]
    filters = "".join(f'<button data-filter="{key}">{label} <b>{counts[key]}</b></button>'
                      for key,label in STATES.items() if counts[key])
    articles = []
    items.sort(key=lambda x: (list(STATES).index(x["review_state"]), x.get("conflict","")))
    for x in items:
        state = x["review_state"]
        cid = x["candidate_id"]
        hint = ""
        if x["disclosed"]:
            hint = "问答同时引用双方原文，暂停给出统一结论"
        elif x["known"]:
            hint = "已有规则 " + "、".join(x["known"])
        elif x["related_conflicts"]:
            hint = "相关差异 " + "、".join(x["related_conflicts"])
        elif state == "pending":
            hint = ("可关联 " + "、".join(x["matching_cards"]) if x["matching_cards"]
                    else "尚无同文档、同权限的知识卡")
        elif state == "published":
            hint = x["selected_card"] + " · " + " / ".join(x["questions"])
        elif state == "unmapped":
            hint = "先检查证据编号、版本、来源和权限，当前不能发布"
        elif state == "context":
            hint = "需检查实测或 OCR 上下文，当前不能发布"
        elif state == "conflict":
            hint = "请先核对差异，禁止单独发布"
        source = " · ".join(str(v) for v in (x["source"],x["title"],x["location"],x["version"],x["scope"]) if v)
        link = x.get("conflict", "") or cid
        marker = "已核对摘句" if x["verified"] else "映射待核"
        details = "open" if state == "conflict" else ""
        articles.append(f'''<article data-state="{state}" id="{escape(cid)}">
<div class="top"><span>{STATES[state]}</span> {KINDS[x["kind"]]} · {escape(x["subject"])}
<code>{escape(link)}</code></div>
<h2>{escape(x["conclusion"])}</h2><div class="hint">{escape(hint)}</div>
<details {details}><summary>{marker}　{escape(x["chunk_id"])}　{escape(source)}</summary>
<blockquote>{escape(x["quote"])}</blockquote>
<div class="foot">{escape(cid)} · 字符 [{x["start"]}, {x["end"]}) · {escape(x["evidence_id"])}</div>
</details></article>''')
    stale = ("以下记录的来源或适用条件已变化，已暂停使用　" + "、".join(published["stale"])
             if published["stale"] else "")
    title = f'{stats["eligible"]:,} 个可检索片段 · {stats["verified"]} 条候选已核对摘句 · {len(snapshot["conflicts"])} 组冲突'
    template = (HERE/"src/rule_review.html").read_text(encoding="utf-8")
    return (template.replace("@SUMMARY@", title).replace("@TOTAL@", str(len(items)))
            .replace("@FILTERS@", filters).replace("@STALE@", escape(stale))
            .replace("@ARTICLES@", "\n".join(articles)))


def process(root, out, action="scan", cid=None, card_id=None, questions=None, full=False):
    if action not in ("scan","approve","reject","revoke"):
        raise ValueError("未知操作")
    cache = out / "state.json"
    previous = None
    if not full and action == "scan" and cache.exists():
        try:
            previous = json.loads(cache.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            previous = None
    cards = indexed(corpus(root, "knowledge_cards.jsonl"), "card_id")
    snapshot = scan(read_chunks(root), indexed(rows(root/"graph/evidence_map.jsonl"), "evidence_id"),
                    previous, corpus(root, "atomic_rules.jsonl"), rows(root/"graph/conflicts.jsonl"))
    shared = root/"corpus/rule_reviews.jsonl"
    path = root/"local/rule_reviews.jsonl"
    default = rows(shared) if shared.exists() else []
    local = indexed(rows(path) if path.exists() else [], "candidate_id")
    if action == "revoke":
        if cid not in local:
            raise ValueError("只能撤销已保存的本机复核记录")
        local.pop(cid)
    elif action in ("approve", "reject"):
        if cid in local or any(x["candidate_id"] == cid for x in default):
            raise ValueError("已有复核记录，不能覆盖")
        candidate = next((x for x in snapshot["items"] if x["candidate_id"] == cid), None)
        if not candidate:
            raise ValueError("候选不存在或原文已改变，请重新扫描")
        if action == "approve":
            if candidate["state"] != "pending" or not questions or not card_id:
                raise ValueError("仅可发布待复核候选，并需提供知识卡及问法")
            if any(_route("".join(q.split()).lower()) for q in questions):
                raise ValueError("问法已由现有主题处理，请换用更具体的问法")
            local[cid] = dict(candidate_id=cid, decision="accept", card_id=card_id, questions=questions)
        else:
            local[cid] = dict(candidate_id=cid, decision="reject")
    reviews = default + list(local.values())
    published = publish(snapshot, reviews, cards)
    if action == "approve" and cid in published["stale"]:
        raise ValueError("卡片与原始文档或权限不符，未保存")
    html = render(snapshot, reviews, cards, published)
    items = list(review_items(snapshot, reviews, cards, published))
    if action != "scan":
        write(path, lines(local.values()))
    write(cache, encode({k:snapshot[k] for k in ("grammar","memo")}))
    write(out/"candidates.jsonl", lines(items))
    write(out/"conflicts.jsonl", lines(snapshot["conflicts"]))
    write(out/"review.html", html)
    return dict(stats=snapshot["stats"], items=items, stale=published["stale"],
                conflicts=len(snapshot["conflicts"]), published=len(published["rules"]))


def main():
    p = argparse.ArgumentParser(description="离线提取、核验与复核原子业务规则")
    p.add_argument("--kb-dir", type=Path, default=HERE/"kb_data")
    p.add_argument("--out", type=Path, help="复核页与缓存目录，默认使用知识库上一级的 cache/rule-mining")
    p.add_argument("--full", action="store_true", help="忽略历史提取缓存")
    sub = p.add_subparsers(dest="action")
    sub.add_parser("scan", help="增量扫描")
    for name, help_text in (("approve","发布本机候选"),("reject","驳回本机候选"),("revoke","撤销本机复核")):
        cmd = sub.add_parser(name, help=help_text)
        cmd.add_argument("candidate_id")
        if name == "approve":
            cmd.add_argument("--card-id", required=True)
            cmd.add_argument("--question", action="append", required=True, help="可重复指定")
    args = p.parse_args()
    out = args.out or args.kb_dir.resolve().parent/"cache/rule-mining"
    try:
        with review_lock(args.kb_dir/"local/.rule_reviews.lock"):
            result = process(args.kb_dir, out, args.action or "scan", getattr(args,"candidate_id",None),
                             getattr(args,"card_id",None), getattr(args,"question",None), args.full)
    except (ValueError, OSError, KeyError) as exc:
        p.error(str(exc))
    stats = result["stats"]
    print(f'片段 {stats["eligible"]}　提取 {stats["extracted"]}　复用 {stats["reused"]}　'
          f'新增 {stats["added"]}　变更 {stats["modified"]}　移除 {stats["deleted"]}')
    print(f'候选 {stats["candidates"]}　已核对摘句 {stats["verified"]}　冲突 {result["conflicts"]} 组')
    counts = Counter(x["review_state"] for x in result["items"])
    print("　".join(f"{v} {counts[k]}" for k,v in STATES.items()))
    print(out/"review.html")
    if result["stale"]:
        print("复核已失效", *result["stale"])
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
