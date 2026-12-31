import json
from pathlib import Path
import shutil
import tempfile
import unittest

from rule_pipeline import process, render
from src.atomic_rules import AtomicRules, rows
from src.rule_mining import scan, publish
from test_rule_mining import sample, run


class Pipeline(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name) / "kb"
        self.out = Path(folder.name) / "output"
        shutil.copytree("kb_data", self.root, ignore=shutil.ignore_patterns("local", "raw"))
        self.local = self.root / "local/rule_reviews.jsonl"

    def test_scan_approve_revoke_and_invalid(self):
        original = process(self.root, self.out)
        again = process(self.root, self.out)
        self.assertEqual(again["stats"]["reused"], original["stats"]["eligible"])
        self.assertEqual(again["stats"]["extracted"], 0)
        self.assertIn("其他型", (self.out/"review.html").read_text())
        self.assertEqual(len(rows(self.out/"candidates.jsonl")), original["stats"]["candidates"])
        candidate = next(x for x in again["items"] if x["chunk_id"] == "HC-017::C003"
                         and x["kind"] == "state" and x["action"] == "删除")
        cid = candidate["candidate_id"]
        q = "合同识别规则测试问法，什么状态可以删除？"
        args = (self.root, self.out, "approve", cid)
        self.assertIsNone(AtomicRules(self.root).answer(q))
        with self.assertRaises(ValueError):
            process(*args, "CARD-0016", [q])
        self.assertFalse(self.local.exists())
        process(*args, "CARD-0017", [q])
        self.assertIn("停用态", AtomicRules(self.root).answer(q)["answer"])
        self.assertEqual(len(rows(self.local)), 1)
        with self.assertRaises(ValueError):
            process(self.root, self.out, "revoke", "C-9dcf684b63794182")
        process(self.root, self.out, "revoke", cid)
        self.assertIsNone(AtomicRules(self.root).answer(q))
        process(self.root, self.out, "reject", cid)
        self.assertEqual(rows(self.local)[0]["decision"], "reject")

    def test_stale_conflict_never_falls_back_to_faq_limit(self):
        path = self.root/"normalized/chunks.jsonl"
        text = path.read_text()
        self.assertIn("不限制当前文件性质的文件数量（最多10个）", text)
        path.write_text(text.replace("不限制当前文件性质的文件数量（最多10个）",
                                     "不限制当前文件性质的文件数量（最多20个）"))
        kb = AtomicRules(self.root)
        self.assertTrue(kb.audit()["stale_reviews"])
        self.assertEqual(kb.evaluate("file", {"file_type":"other"})["status"], "unverified")
        self.assertEqual(kb.answer("其他型正文附件最多几个？")["status"], "unverified")

    def test_wrong_version_and_escaped_excerpt(self):
        c = sample("如果班次已被引用，则禁止删除</script><script>alert(1)</script>。")
        s = run([c])
        self.assertNotIn("</script><script>alert", render(s, [], {}, publish(s, [], {})))
        ev = {"EV:"+c["chunk_id"]:dict(c, version="V4")}
        self.assertEqual(scan({c["chunk_id"]:c}, ev)["items"][0]["state"], "unmapped")

    def test_repeated_identical_statement_keeps_first_offset(self):
        line = "如果班次已被引用，则禁止删除。"
        s = run([sample(line + "\n" + line)])
        self.assertEqual(len(s["items"]), 1)
        self.assertEqual(s["items"][0]["start"], 0)
