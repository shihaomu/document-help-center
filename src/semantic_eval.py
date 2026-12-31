"""Evaluate fixed evidence-bound predictions, with no LLM as judge."""
from __future__ import annotations

from .atomic_rules import indexed, rows
from .rule_mining import normalize
from .semantic_mining import EFFECTS, UnitError


def contains(text, term):
    return any(normalize(token) in normalize(text) for token in term.split("|") if token)


def load_gold(root, units):
    labels = rows(root/"evaluation/semantic/gold.jsonl")
    indexed(labels,"id")
    sources = indexed(units,"id")
    if {x["unit"] for x in labels} != sources.keys():
        raise UnitError("参考标注未覆盖当前样本集")
    for g in labels:
        terms = [g["action"], *g["condition"], *g["result"]]
        if g["effect"] != "none" and (g["effect"] not in EFFECTS or
                not all(contains(sources[g["unit"]]["text"],t) for t in terms)):
            raise UnitError(f'{g["id"]} 参考标注无法回溯到原文')
    return labels


def matches(row, gold):
    return (row["unit"] == gold["unit"] and row["effect"] == gold["effect"]
            and contains(row["action"],gold["action"])
            and all(contains(row["condition"],t) for t in gold["condition"])
            and all(contains(row["result"],t) for t in gold["result"]))


def align(predictions, gold):
    """Maximum one-to-one matching. Compound claims can earn at most one TP."""
    links = [[i for i,g in enumerate(gold) if matches(x,g)] for x in predictions]
    owners = {}

    def add(p, visited):
        for g in links[p]:
            if g in visited:
                continue
            visited.add(g)
            if g not in owners or add(owners[g], visited):
                owners[g] = p
                return True
        return False

    for p in range(len(links)):
        add(p,set())
    return owners


def grams(text):
    t = normalize(text)
    return {t[i:i+2] for i in range(len(t)-1)}


def select(question, predictions):
    """One shared, non-generative reader. It sees no answer key or reference ID."""
    q = grams(question)
    scores = []
    for x in predictions:
        action = grams(x["action"])
        hits = len(action & q)
        if not hits or hits / len(action) < .5:
            continue
        subject = grams(x["subject"])
        conditions = grams(x["condition"])
        context = len(q & (subject | conditions) - action)
        branch = x["effect"] in ("on","off")
        if branch:
            on = any(s in question for s in ("开启","设为是","启用"))
            off = any(s in question for s in ("未开启","关闭","设为否","未启用"))
            if not on and not off or (x["effect"] == "off") != off:
                continue
        if not branch and context == 0 and hits < 3:
            continue
        score = 2*hits/len(action) + hits + context
        scores.append((score,x))
    scores.sort(key=lambda pair:pair[0],reverse=True)
    if not scores or (len(scores)>1 and scores[0][0]==scores[1][0]):
        return None
    return scores[0][1]


def evaluate(gold, predictions, invalid=()):
    facts = [g for g in gold if g["effect"] != "none"]
    owners = align(predictions,facts)
    tp, n, total = len(owners),len(predictions)+len(invalid),len(facts)
    used = set(owners.values())
    qa = []
    for g in gold:
        found = select(g["question"],predictions)
        negative = g["effect"]=="none"
        correct = found is None if negative else bool(found and matches(found,g))
        qa.append(dict(id=g["id"], question=g["question"], correct=correct, negative=negative,
                       selected=found))
    return dict(tp=tp,fp=n-tp,fn=total-tp,invalid=len(invalid),
                precision=tp/n if n else None,recall=tp/total if total else None,
                f1=2*tp/(n+total) if n+total else None,
                answerable=total,negative_total=len(gold)-total,
                answered=sum(not q["negative"] and q["selected"] is not None for q in qa),
                qa_hits=sum(not q["negative"] and q["correct"] for q in qa),
                abstentions=sum(q["negative"] and q["correct"] for q in qa),
                misses=[g["id"] for i,g in enumerate(facts) if i not in owners],
                unmatched=[x for i,x in enumerate(predictions) if i not in used],qa=qa)
