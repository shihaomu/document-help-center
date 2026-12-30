from pathlib import Path
import json
import unittest
from src.atomic_rules import AtomicRules

ROOT = Path(__file__).resolve().parents[1] / "kb_data"

class Rules(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rules = AtomicRules(ROOT)

    def test_queries(self):
        cases = (ROOT / "evaluation/rule_cases.jsonl").read_text().splitlines()
        if (ROOT / "local/rule_cases.jsonl").exists():
            cases += (ROOT / "local/rule_cases.jsonl").read_text().splitlines()
        for row in cases:
            case = json.loads(row)
            with self.subTest(q=case["q"]):
                result = self.rules.answer(case["q"])
                if case.get("fallback"):
                    self.assertIsNone(result)
                    continue
                self.assertIsNotNone(result)
                self.assertTrue(set(case.get("ids", [])) <= set(result['rule_ids']),result)
                self.assertFalse(set(case.get("exclude", [])) & set(result['rule_ids']))
                self.assertIn(case.get("contains", ""),result['answer'])
                if "status" in case:
                    self.assertEqual(case["status"],result["status"],result["answer"])
                if result["status"] == "provisional":
                    self.assertIn("原文待核",result["answer"])
                    self.assertNotIn("GRP-",result['answer'])
                if result['status'] not in ('unverified','provisional'):
                    self.assertTrue(result['citations'])
                    self.assertTrue(all(x in result['answer'] for x in result['citations']))

    def test_conditions(self):
        a=self.rules.evaluate("stamp",{"stamp_enabled":False})
        self.assertEqual(a['rule_ids'],['STAMP-OFF'])
        self.assertEqual(self.rules.evaluate("stamp",{})['status'],'conditional')
        with self.assertRaises(ValueError):
            self.rules.evaluate("stamp",{"stamp_enabled":"false"})

    def test_evidence(self):
        self.assertEqual(self.rules.audit()["broken_mappings"],0)
        self.assertEqual(self.rules.audit()["unresolved_regular_cards"],0)

    def test_missing_evidence_rejected(self):
        import tempfile, shutil
        with tempfile.TemporaryDirectory() as tmp:
            kb=Path(tmp)/"kb"
            shutil.copytree(ROOT,kb)
            p=kb/"corpus/atomic_rules.jsonl"
            p.write_text(p.read_text().replace("经办人是个人的不支持转签","并不存在的原文"))
            with self.assertRaisesRegex(ValueError,"规则原文无法核验"):
                AtomicRules(kb)
