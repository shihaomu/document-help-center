"""Evaluate rule, model and hybrid extraction on the same pinned public inputs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from rule_pipeline import lines, write
from src.rule_mining import digest
from src.semantic_eval import evaluate, load_gold
from src.semantic_mining import (SYSTEM, UnitError, api_config, collect, fuse, load_units,
                                 rule_candidates)

HERE = Path(__file__).resolve().parent
LABELS = {"rules":"纯规则", "llm":"仅模型", "hybrid":"规则与模型合并"}


def rate(n):
    return "—" if n is None else f"{n:.1%}"


def report(data, gold):
    out = ["# 数智合同业务规则提取对照实验", "",
           f'本次使用 {data["units"]} 段公开帮助文档，来自 {data["documents"]} 份文档。'
           f'共标注 {data["facts"]} 条业务事实，另有 {data["negatives"]} 道无依据问题。',
           "", data["status"], "",
           "| 方法 | 命中 | 多提 | 漏提 | 精确率 | 召回率 | F1 | 问答命中 | 无依据拒答 |",
           "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for key,label in LABELS.items():
        r = data["scores"].get(key)
        if r is None:
            out.append(f"| {label} | 未完成 | — | — | — | — | — | — | — |")
            continue
        out.append(f'| {label} | {r["tp"]} | {r["fp"]} | {r["fn"]} | {rate(r["precision"])} | '
                   f'{rate(r["recall"])} | {rate(r["f1"])} | {r["qa_hits"]}/{r["answerable"]} | '
                   f'{r["abstentions"]}/{r["negative_total"]} |')
    if "usage" in data:
        u = data["usage"]
        out += ["", f'本轮请求 {u["requested"]} 次，复用 {u["cached"]} 条缓存，'
                f'接口返回的用量合计 {u["reported_tokens"]} tokens，耗时 {u["seconds"]:.2f} 秒。'
                "用量只统计本轮新请求，接口未报告的用量不计入。", "",
                f'模型返回中有 {data["scores"]["llm"]["invalid"]} 条无法通过证据检查，'
                f'合并时另隔离了 {len(data["conflicts"])} 条候选。']
        a,b = (set(data["scores"][k]["misses"]) for k in ("rules","hybrid"))
        out += ["", f'合并后补回 {len(a-b)} 条，丢失 {len(b-a)} 条。']
    out += ["", "## 结果怎么读", "",
            "- 样本由项目维护者选取，包含开关、必要条件、例外、数量、并列动作和纯介绍。部分句式来自已开发的规则，结果不能外推至全部文档。",
            "- 只比较自动提取器，不计入已维护的知识卡、人工规则或历史问答。动作、条件和结果按参考词组核对，类型与片段必须一致。一条预测最多匹配一条事实，重复预测及证据无效的记录计入多提。词组匹配仍可能误判语义。",
            "- 问答使用同一个词组检索器从全部候选中选第一条，同分或证据不足时拒答。命中要求返回的业务事实与出处同时符合标注。这衡量候选支持问答的能力，不代表生产问答或生成答案的正确率。",
            "- 标注为本项目试验性标注，未经过独立业务专家复标。模型候选只供复核，不自动写入正式问答。",
            "", "## 逐题检查", "",
            "“未提取”表示未命中目标事实。“未回答”表示已提取但检索器未选出答案。“错选”表示命中了其他候选。",
            "", "| 编号 | 原文片段 | 问题 | 纯规则 | 仅模型 | 合并 |", "| --- | --- | --- | --- | --- | --- |"]
    for i,g in enumerate(gold):
        cells = [g["id"],data["sources"][g["unit"]],g["question"].replace("|",r"\|")]
        for key in LABELS:
            m = data["scores"].get(key)
            if not m:
                cells.append("—")
                continue
            q = m["qa"][i]
            if q["correct"]:
                value = "正确拒答" if q["negative"] else "命中"
            elif q["selected"]:
                value = "错选" if not q["negative"] else "误答"
            else:
                value = "未提取" if q["id"] in m["misses"] else "未回答"
            cells.append(value)
        out.append("| "+" | ".join(cells)+" |")
    out += ["", "## 复现", "", "在项目目录运行 python3 semantic_benchmark.py 复现纯规则结果。"
            "使用 --api 并提供项目配置才能计算模型和合并结果。", "",
            f'样本与标注摘要为 {data["benchmark"]}，提示词摘要为 {data["prompt"]}。']
    return "\n".join(out)+"\n"


def run(root, out, *, api=False, env_file=None, fresh=False, all_public=False, timeout=120, progress=None):
    units = load_units(root, all_public=all_public)
    gold = [] if all_public else load_gold(root,units)
    baseline = rule_candidates(units)
    data = dict(units=len(units),sources={u["id"]:u["chunk_id"] for u in units},
                documents=len({u["chunk"]["doc_id"] for u in units}),
                facts=sum(g["effect"]!="none" for g in gold),
                negatives=sum(g["effect"]=="none" for g in gold),
                benchmark=digest([[(u["id"],u["source_digest"],u["start"],u["text"]) for u in units],gold])[:16],
                prompt=digest(SYSTEM)[:16],status="仅运行了纯规则。未调用模型，模型和合并结果留空。",
                scores={}, candidates={"rules":baseline})
    if not all_public:
        data["scores"]["rules"] = evaluate(gold,baseline)

    def save():
        if not all_public:
            write(out/"report.md",report(data,gold))
        write(out/"result.json",json.dumps(data,ensure_ascii=False,indent=2)+"\n")
        write(out/"review.jsonl",lines(data["candidates"].get("hybrid",baseline)))

    if not api:
        save()
        return data
    data["status"]="模型评测未完成，仅展示纯规则结果。"
    save()
    try:
        cfg = api_config(env_file)
        data["model"] = cfg["model"]
        records = collect(units,cfg,out/"responses",fresh=fresh,timeout=timeout,progress=progress)
    except UnitError as exc:
        data["status"] = "模型评测未完成。"+str(exc)
        save()
        raise
    model = records.pop("records")
    invalid = records.pop("invalid")
    hybrid, blocked = fuse(baseline,model)
    data.update(usage=records,rejected=invalid,conflicts=blocked,
                status=f'已完成，模型为 {cfg["model"]}。所有模型候选仅供复核。')
    data["candidates"].update(llm=model,hybrid=hybrid)
    if not all_public:
        data["scores"]["llm"] = evaluate(gold,model,invalid)
        data["scores"]["hybrid"] = evaluate(gold,hybrid,invalid)
    save()
    return data


def show_progress(calls, cached, total):
    print(f"完成 {calls+cached}/{total}　新请求 {calls}　复用 {cached}",flush=True)


def main():
    p = argparse.ArgumentParser(description="公开样本的业务规则提取对照评测，默认离线")
    p.add_argument("--api",action="store_true",help="向项目配置的模型逐段发送公开原文")
    p.add_argument("--env-file",type=Path,help="读取指定配置文件，默认读取项目 .env 或环境变量")
    p.add_argument("--fresh",action="store_true",help="忽略模型缓存，重新请求全部样本")
    p.add_argument("--all-public",action="store_true",help="单独提取有映射的整段公开帮助文档，不评分")
    p.add_argument("--timeout",type=int,default=120,help="每次请求超时秒数")
    args = p.parse_args()
    if (args.fresh and not args.api) or args.timeout<=0:
        p.error("--fresh 仅用于 --api，超时秒数须大于零")
    out = HERE/"cache"/("semantic-public" if args.all_public else "semantic-eval")
    env_file = args.env_file or (HERE/".env" if (HERE/".env").exists() else None)
    if args.api:
        print("将向项目配置的服务发送公开帮助中心原文。首次运行可能产生接口费用。",flush=True)
    try:
        data=run(HERE/"kb_data",out,api=args.api,env_file=env_file,fresh=args.fresh,
                 all_public=args.all_public,timeout=args.timeout,progress=show_progress)
    except UnitError as exc:
        print("未完成",exc)
        if not args.all_public and (out/"report.md").exists():
            print("上次写入的报告",out/"report.md")
        return 1
    except (OSError,ValueError,KeyError,TypeError):
        print("评测未完成，请检查数据、模型配置或缓存。")
        return 1
    print(data["status"])
    if args.all_public:
        for k,x in data["candidates"].items():
            print(LABELS[k], len(x))
        print(out/"review.jsonl")
    else:
        for key,m in data["scores"].items():
            print(f'{LABELS[key]}　精确率 {rate(m["precision"])}　召回率 {rate(m["recall"])}　'
                  f'F1 {rate(m["f1"])}　问答命中 {m["qa_hits"]}/{m["answerable"]}　'
                  f'无依据拒答 {m["abstentions"]}/{m["negative_total"]}')
        print(out/"report.md")
    return 0


if __name__=="__main__":
    raise SystemExit(main())
