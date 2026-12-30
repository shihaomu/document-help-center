import unittest
from unittest.mock import patch
from pathlib import Path
from ask import S6FastQAApp
from src.atomic_rules import AtomicRules
from src.s6_fast_engine import normalize_query_for_retrieval
from src.semantic_cache import compute_kb_fingerprint
import tempfile
from types import SimpleNamespace

class Integration(unittest.TestCase):
    def test_version_kept(self):
        self.assertIn('V3R6',normalize_query_for_retrieval('V3R6 怎么开通？'))

    def test_cache_hash_includes_rules(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"corpus/atomic_rules.jsonl"
            p.parent.mkdir()
            p.write_text('first')
            h=compute_kb_fingerprint(d)
            p.write_text('other')
            self.assertNotEqual(h,compute_kb_fingerprint(d))

    def test_rules_before_retrieval_and_api(self):
        with patch("ask.CLMKnowledgeBase") as kb:
            app=S6FastQAApp('kb_data',backend='api',use_semantic_cache=False)
            a=app.ask('个人签可以转签吗？')
            self.assertEqual(a['tier'],'rules')
            self.assertIn('OD-035::C029',a['citations'])
            kb.return_value.embed_query.assert_not_called()
            app.engine.retrieve=lambda *args,**kwargs:dict(refused=True,retrieval_ms=1)
            self.assertTrue(app.ask("昨日账单金额是多少？")['refused'])

    def test_pending_conflict_uses_rule(self):
        from src.s6_fast_engine import S6FastEngine
        from src.kb_loader import conflict_index
        ar=AtomicRules('kb_data')
        node='FEAT:HC:HC-010'
        kb=SimpleNamespace(alias_to_canonical={},nodes=[dict(entity_id=node,name="合同防伪水印")],
                           node_by_id={node:{}},out_edges={},in_edges={},
                           conflict_by_id=ar.conflicts,entity_to_conflicts=conflict_index(ar.conflicts.values()))
        _,conflicts,_,_=S6FastEngine(kb)._extract_pruned_graph_sidecar("合同防伪水印下载和在线预览是否有区别？",[])
        self.assertIn('CONF-014',[c['conflict_id'] for c in conflicts])

    def test_unrelated_conflicts_not_injected(self):
        from src.s6_fast_engine import S6FastEngine
        from src.kb_loader import conflict_index
        ar=AtomicRules('kb_data')
        c=ar.conflicts['CONF-006']
        node=c['entities'][0]
        kb=SimpleNamespace(alias_to_canonical={},nodes=[dict(entity_id=node,name="合同中心")],
                           node_by_id={node:{}},out_edges={},in_edges={},
                           conflict_by_id=ar.conflicts,entity_to_conflicts=conflict_index([c]))
        _,conflicts,_,_=S6FastEngine(kb)._extract_pruned_graph_sidecar("合同中心是否支持采购合同按权限查询？",[])
        self.assertEqual(conflicts,[])

    def test_license_fee_requires_pricing_source(self):
        from src.s6_fast_engine import S6FastEngine
        app = S6FastEngine(None)
        items=[dict(text="统一入口支持管理销售合同，演示金额500元。")]
        fake=dict(items=items, refused=False, top1_score=5,query_vec=None)
        with patch.object(app,'_run_s3_slim',return_value=fake):
            res=app.retrieve("企业版并发用户每年的许可费是多少元？")
        self.assertTrue(res["refused"])

    def test_configuration_difference_requires_its_own_topic(self):
        from src.s6_fast_engine import S6FastEngine
        from src.kb_loader import conflict_index
        ar=AtomicRules("kb_data")
        c=dict(ar.conflicts['CONF-012'],topic_terms=[["签署密码","意愿认证密码"]])
        node=c["entities"][0]
        kb=SimpleNamespace(alias_to_canonical={},nodes=[],node_by_id={node:{}},out_edges={},in_edges={},
                           conflict_by_id={c["conflict_id"]:c},entity_to_conflicts=conflict_index([c]))
        items=[{"text":"差异 CONF-012","section":"版本差异卡","title":"版本差异","entity_ids":[node]}]
        get=S6FastEngine(kb)._extract_pruned_graph_sidecar
        self.assertEqual(get("电子签的签署回调失败，怎么办？", items)[1],[])
        self.assertEqual(get("个人业务里的签署密码在哪里？", items)[1],[c])

    def test_rules_are_consulted_without_loading_models(self):
        with patch("ask.CLMKnowledgeBase",side_effect=AssertionError("unexpected model load")):
            app=S6FastQAApp('kb_data',backend='evidence',use_semantic_cache=False)
            self.assertEqual(app.ask("线下签署开启了用印申请，直接回传行吗？")["tier"], "rules")
