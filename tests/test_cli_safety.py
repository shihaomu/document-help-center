import unittest
from unittest.mock import patch, Mock
from ask import S6FastQAApp
from src.atomic_rules import AtomicRules
from src.semantic_cache import SemanticQueryCache
import numpy as np

class AppSafety(unittest.TestCase):
    def test_same_vector_for_other_question_does_not_hit(self):
        c=SemanticQueryCache()
        vec=np.ones(4)
        c.put('已开启',vec,'kb',{'answer':'开启'})
        self.assertIsNone(c.lookup(vec,'kb',exact_query='未开启'))

    def test_extract_evidence_no_generation(self):
        with patch('ask.CLMKnowledgeBase'):
            app=S6FastQAApp('kb_data',backend='evidence',use_semantic_cache=False)
            app._generate=Mock(side_effect=AssertionError('不得调用模型'))
            app.engine.retrieve=Mock(return_value={'refused':False,'retrieval_ms':1})
            app.engine.build_compressed_context=Mock(return_value=('已检索的业务资料',{'CARD-0001'},['CARD-0001']))
            answer=app.ask("合同中心的入口在哪？")
            self.assertIn("已检索的业务资料",answer["answer"])
            self.assertEqual(answer['tier'],'evidence')
            self.assertEqual(answer['gen_ms'],0)
            app._generate.assert_not_called()

    def test_api_does_not_send_unresolved_context(self):
        with patch('ask.CLMKnowledgeBase'):
            app=S6FastQAApp('kb_data',backend='api',use_semantic_cache=False)
            app._generate=Mock(side_effect=AssertionError('不得外发'))
            app.engine.retrieve=Mock(return_value={'refused':False,'retrieval_ms':1})
            app.engine.build_compressed_context=Mock(return_value=('【FAQ 摘要，原文待核】',set(),[]))
            self.assertEqual(app.ask('一般问题')['tier'],'local_only')
            app._generate.assert_not_called()

    def test_cache_does_not_mix_different_api_hosts(self):
        with patch('ask.CLMKnowledgeBase'):
            hashes=[S6FastQAApp('kb_data',backend='api',api_base_url=u,use_semantic_cache=False).kb_hash
                    for u in ('http://localhost:2000','http://localhost:8000')]
            self.assertNotEqual(*hashes)

    def test_no_rules_in_other_domain(self):
        a=AtomicRules('kb_data')
        for q in ("电子签转签的 API 价格", "劳动合同变更中能否冻结工资？","企业签处理转签的接口参数有哪些？"):
            with self.subTest(q=q):
                self.assertIsNone(a.answer(q))
