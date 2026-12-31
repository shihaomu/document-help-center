import unittest
from unittest.mock import patch

from src.atomic_rules import AtomicRules
from src.rule_mining import extract, scan, publish


def sample(text, key="HC-602::C001", version="V5", scope="公开文档"):
    return dict(chunk_id=key, doc_id=key.split("::")[0], title="考勤方案",
                text=text, permission_scope=scope, product_version=version,
                source="帮助中心", evidence_type="document", retrieval_usable=True)


def run(items, prev=None):
    evidence = {"EV:" + c["chunk_id"]: {**c, "version": c["product_version"]} for c in items}
    return scan({x["chunk_id"]:x for x in items}, evidence, previous=prev)


class Extract(unittest.TestCase):
    def test_unseen_switch_and_original_offsets(self):
        c = sample("设置说明\n- “是否开启跨天排班”：【是】代表允许次日下班；【否】代表仅允许当日下班。")
        a = extract(c)
        self.assertEqual(len(a), 2)
        self.assertEqual({x["conditions"]["enabled"] for x in a}, {True, False})
        self.assertEqual({x["field"] for x in a}, {"跨天排班"})
        for x in a:
            self.assertEqual(c["text"][x["start"]:x["end"]], x["quote"])
        self.assertNotEqual(a[0]["outcome"], a[1]["outcome"])

    def test_incomplete_switch_and_permissions(self):
        self.assertEqual(extract(sample("是否启用考勤：【是】代表允许补卡。")), [])
        c = sample("如果班次已被引用，则不允许删除。")
        self.assertEqual(extract(c)[0]["effect"], "deny")
        for patch_fields in (dict(retrieval_usable=False),dict(permission_scope="项目资料"),
                             dict(permission_scope=""),dict(permission_scope="其他客户")):
            self.assertFalse(extract(dict(c,**patch_fields)))

    def test_cross_doc_conflict_scope_and_incremental(self):
        a = sample("如果班次已被引用，则不允许删除。")
        b = sample("如果班次已被引用，则允许删除。", "HC-603::C001")
        first = run([a,b])
        self.assertEqual(len(first["conflicts"]), 1)
        self.assertTrue(all(r["state"] == "conflict" for r in first["items"]))
        with patch("src.rule_mining.extract",side_effect=AssertionError("cache must be reused")):
            same = run([a,b],first)
        self.assertEqual(same["stats"]["reused"],2)
        v = run([a,dict(b,product_version="V6")],first)
        self.assertFalse(v["conflicts"])
        self.assertEqual(v["stats"]["reused"],1)
        self.assertFalse(run([a,dict(b,permission_scope="企业内部-产品运营")])["conflicts"])
        after = run([a],v)
        self.assertEqual(after["stats"]["deleted"],1)
        self.assertEqual(len(after["items"]),1)
        self.assertFalse(after["conflicts"])

    def test_same_length_change_invalidates_approval(self):
        item = sample("如果班次已被引用，则不允许删除。")
        a = run([item])
        ref = a["items"][0]
        cards = {"CARD-0111":dict(card_id="CARD-0111",permission_scope="公开文档",entity_ids=[],
                                   evidence_ids=["EV:HC-602::C001"],module="CLM", product="YonBIP")}
        decision=dict(candidate_id=ref["candidate_id"],decision="accept",card_id="CARD-0111",
                      questions=["被引用的班次能删除吗？"])
        self.assertEqual(len(publish(a,[decision],cards)["rules"]),1)
        changed = run([dict(item,text="如果班次已被引用，则不允许修改。")],a)
        pub = publish(changed,[decision],cards)
        self.assertFalse(pub["rules"])
        self.assertEqual(len(pub["stale"]),1)
        conflict = run([item,sample("如果班次已被引用，则允许删除。","HC-999::C002")],a)
        self.assertFalse(publish(conflict,[decision],cards)["rules"])

    def test_missing_or_mismatched_evidence(self):
        c=sample("如果班次已被引用，则不允许删除。")
        for e in [{},{"EV:HC-602::C001":dict(c,doc_id="other")}]:
            s=scan({c["chunk_id"]:c},e)
            self.assertEqual(s["items"][0]["state"],"unmapped")

    def test_no_promotion_from_duplicate_or_unrelated_card(self):
        a=sample("如果班次已被引用，则不允许删除。")
        s=run([a])
        d=dict(decision="accept",candidate_id=s["items"][0]["candidate_id"],
               card_id="CARD-0001",questions=["班次可以删吗"])
        unrelated={"CARD-0001":dict(permission_scope="公开文档",evidence_ids=["EV:HC-333::C001"])}
        self.assertFalse(publish(s,[d],unrelated)["rules"])
        with self.assertRaises(ValueError):
            publish(s,[d,d],unrelated)


class Corpus(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kb=AtomicRules("kb_data")

    def test_real_rules(self):
        for q,yes,no in [
            ("开启自动定稿后，审批通过要手动点定稿吗？","自动完成","手动点击"),
            ("合同自动定稿关闭了，审批后怎么办？","手动点击","自动完成"),
            ("无文件合同起草开关关闭后可以不传文件吗？","有合同文件模式","无合同文件模式"),
            ("合同文件配置已经被起草引用，可以删吗？","不允许删除","可以删除"),
            ("合同变更类别要在什么状态才能编辑？","停用","启用态也能"),
        ]:
            with self.subTest(q=q):
                a=self.kb.answer(q)
                self.assertIsNotNone(a)
                self.assertIn(yes,a["answer"])
                self.assertNotIn(no,a["answer"])
                self.assertTrue(a["evidence"])
        self.assertIsNone(self.kb.answer("自动定稿按钮在哪配置，如何给员工授权？"))

    def test_both_sides_and_version(self):
        self.assertEqual(self.kb.answer("是否开启自动定稿？")["status"],"conditional")
        self.assertEqual(self.kb.answer("V7 开启自动定稿后还要手点吗？")["status"],"unverified")
        a=self.kb.answer("其他型正文附件一行最多几个？")
        self.assertEqual(a["status"],"conflict")
        self.assertIn("不限制",a["answer"])
        self.assertIn("最多10个",a["answer"])
        self.assertNotIn("智能合同文本审核",a["answer"])
        self.assertTrue({"HC-009::C002","HC-009::C003"} <= set(a["citations"]))

    def test_variants_and_conservative_routing(self):
        for q,phrase in [("签章未开启还要签字吗？","不需要签署"),
                         ("请问当前启用的合同变更类别可以删除吗？","停用态"),
                         ("合同敏感词库处于启用态，能修改吗？","停用态"),
                         ("如果合同文件配置被起草引用了，能不能删？","不允许删除"),
                         ("自动定稿没有打开，审批后怎么办？","手动点击")]:
            with self.subTest(q=q):
                a = self.kb.answer(q)
                self.assertIsNotNone(a)
                self.assertIn(phrase,a["answer"])
        for q in ["开启自动定稿后，办理流程怎么走？","合同类型开启自动定稿和回传确认后怎么操作",
                  "合同文件配置没有被起草引用，能删除吗？","合同敏感词库的删除记录在哪里？",
                  "开启签章后，签章费用是多少？","启用签章怎么设置权限？"]:
            with self.subTest(q=q):
                self.assertIsNone(self.kb.answer(q))

    def test_file_facts_and_limits(self):
        both = self.kb.evaluate("file", {}, strict=True)
        self.assertEqual(both["status"], "conflict")
        self.assertIn("1 个合同文件",both["answer"])
        self.assertEqual(self.kb.evaluate("file", {"file_type":"explicit"})["status"], "matched")
        self.assertEqual(self.kb.evaluate("file", {"file_type":"other"}, version="8")["status"], "unverified")
        with self.assertRaises(ValueError):
            self.kb.evaluate("file", {"file_type":"misc"})
        self.assertEqual(self.kb.answer("明确型正文附件数量上限能自定义吗？")["status"], "unverified")
