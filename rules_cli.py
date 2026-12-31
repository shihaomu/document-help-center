"""Run CLM rule decisions without loading any embedding model or API credentials."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from src.atomic_rules import AtomicRules, rows


def check_cases(rules, root):
    cases = rows(root / "evaluation/rule_cases.jsonl")
    local = root / "local/rule_cases.jsonl"
    if local.exists():
        cases.extend(rows(local))
    failed = 0
    for case in cases:
        ans = rules.answer(case["q"])
        if case.get("fallback"):
            ok = ans is None
        else:
            ok = (ans is not None and set(case.get("ids", [])) <= set(ans["rule_ids"])
                  and not set(case.get("exclude", [])) & set(ans["rule_ids"])
                  and case.get("contains", "") in ans["answer"]
                  and case.get("status", ans["status"]) == ans["status"])
        if not ok:
            failed += 1
            print("失败", case["q"], ans)
    print(f"用例通过 {len(cases)-failed}/{len(cases)}")
    return failed


def main():
    p = argparse.ArgumentParser(description="数智合同 · 离线规则问答")
    p.add_argument("question", nargs="?")
    p.add_argument("--kb-dir", type=Path, default=Path(__file__).resolve().parent / "kb_data")
    p.add_argument("--strict", action="store_true", help="不使用只有摘要的规则")
    p.add_argument("--json", action="store_true", help="输出结构化结果")
    p.add_argument("--evidence", action="store_true", help="列出来源位置和核验原句")
    p.add_argument("--check", action="store_true", help="运行完整性检查与规则回归用例")
    args = p.parse_args()
    rules = AtomicRules(args.kb_dir)
    if args.check:
        report = rules.audit()
        print(json.dumps(report, ensure_ascii=False, indent=2))
        failures = check_cases(rules, args.kb_dir)
        return int(bool(failures or report["broken_mappings"] or report["unresolved_regular_cards"]
                        or report["stale_reviews"]
                        or (args.strict and report["unresolved_faq_cards"])))

    def run(q):
        reply = rules.answer(q, strict=args.strict)
        if not reply:
            reply = dict(status="fallback", answer="此问题未命中专用规则，可在完整问答中检索相关资料。",
                         rule_ids=[], evidence=[], citations=[])
        if args.json:
            print(json.dumps(reply, ensure_ascii=False, indent=2))
            return
        print(reply["answer"])
        if args.evidence:
            for ref in reply["evidence"]:
                print(f"  {ref['evidence_id']}  {ref['title']} · {ref['location']}")
                print(f"  “{ref['quote']}”")
            if reply["rule_ids"]:
                print("  规则编号", ", ".join(reply["rule_ids"]))

    if args.question:
        run(args.question)
        return 0
    print(f"数智合同 · 本机规则问答  |  {len(rules.rules)} 条规则  |  输入 q 退出")
    print("例如「企业签能批量转给两个人吗」「线下签署关闭用印申请，开启回传确认，怎么操作？」")
    while True:
        try:
            q = input("\n问题 > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in {"q", "quit", "exit", "退出"}:
            break
        if q:
            run(q)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
