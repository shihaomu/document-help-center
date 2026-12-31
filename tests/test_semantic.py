import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.semantic_mining import (load_units, rule_candidates, parse_response, fuse,
                                 messages, api_config, collect, UnitError)
from src.semantic_eval import evaluate, matches, load_gold, select

ROOT = Path(__file__).resolve().parents[1]/"kb_data"


class Semantic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.units = load_units(ROOT)
        cls.example = cls.units[0]
        cls.gold = load_gold(ROOT, cls.units)
        cls.a = dict(action="编辑", effect="require", condition="停用态", result="编辑",
                     quote="停用态时才可以进行编辑和删除操作")
        cls.response = json.dumps({"rules":[cls.a]},ensure_ascii=False)

    def test_public_only_and_no_gold_in_prompt(self):
        self.assertEqual(len(self.units), 28)
        self.assertEqual(len(self.gold), 49)
        for u in self.units:
            self.assertEqual(u["scope"], "公开文档")
            self.assertRegex(u["chunk_id"], r"^HC-\d+::C\d+$")
            prompt = messages(u)
            self.assertEqual(set(json.loads(prompt[-1]["content"])), {"subject","text"})
            self.assertNotIn(self.gold[0]["question"], str(prompt))
            self.assertNotIn("gold", str(prompt))

    def test_binding_and_untrusted_raw(self):
        good,bad = parse_response(self.example,self.response)
        self.assertFalse(bad)
        self.assertEqual(len(good),1)
        x=good[0]
        self.assertTrue(matches(x,self.gold[0]))
        self.assertFalse(matches(x,self.gold[1]))
        self.assertEqual(self.example["text"][x["start"]-self.example["start"]:x["end"]-self.example["start"]],x["quote"])
        invalid=[dict(self.a,quote="无此原文"),dict(self.a,condition="启用态"),dict(self.a,effect="unverified"),
                 dict(self.a,chunk_id="HC-000::C003"),dict(self.a,result="外来内容"),
                 dict(self.a,action="合同变更类别"),dict(self.a,quote="删除操作")]
        ok,bad=parse_response(self.example,json.dumps({"rules":invalid}))
        self.assertFalse(ok)
        self.assertEqual(len(bad),len(invalid))
        self.assertNotIn("外来内容",str(bad))
        for text in ("", "not-json", "{}", '{"rules":null}', '{"rules":[]} extra'):
            with self.assertRaises(UnitError):
                parse_response(self.example,text)
        self.assertEqual(parse_response(self.example,'{"rules":[]}'),([],[]))

    def test_cannot_credit_twice(self):
        decisions, _ = parse_response(self.example,self.response)
        out = evaluate(self.gold,decisions*2, [{"unit":"S01","reason":"无来源"}])
        self.assertEqual(out["tp"],1)
        self.assertEqual(out["fp"],2)
        self.assertEqual(out["fn"],44)
        self.assertEqual(out["negative_total"],4)
        self.assertEqual(out["answerable"],45)
        self.assertAlmostEqual(out["precision"],1/3)

    def test_no_credit_for_wrong_branch_or_partial_conditions(self):
        cases = rule_candidates(self.units)
        r = next(x for x in cases if x["unit"]=="S02" and x["effect"]=="on")
        g = next(x for x in self.gold if x["unit"]=="S02" and x["effect"]=="on")
        self.assertTrue(matches(r,g))
        self.assertFalse(matches(dict(r,effect="off"),g))
        self.assertFalse(matches(dict(r,condition="否"),g))
        self.assertFalse(matches(dict(r,unit="S04"),g))
        self.assertIsNone(select("合同缔约怎么收费？", cases))
        g = next(x for x in self.gold if x["unit"]=="S12")
        self.assertFalse(matches(dict(unit="S12",action="发起变更",effect="require",
                                      condition="生效状态",result="发起变更"),g))

    def test_hybrid_dedupe_conflict_and_separate_conditions(self):
        a,_ = parse_response(self.example,self.response)
        kept,blocked = fuse(rule_candidates([self.example]),a)
        self.assertEqual(len(kept),2)
        self.assertFalse(blocked)
        x=dict(a[0],effect="deny")
        y=dict(a[0],effect="allow")
        kept,blocked=fuse([x],[y])
        self.assertEqual(len(blocked),2)
        self.assertFalse(kept)
        self.assertEqual(len(fuse([x],[dict(y,condition="启用态")])[0]),2)

    def test_cache_is_bound_to_prompt_source_and_model(self):
        with TemporaryDirectory() as d:
            with patch("src.semantic_mining.OpenAICompatClient") as mock:
                call = mock.return_value.chat
                call.return_value=dict(content=self.response, usage={"total_tokens":12})
                cfg=dict(base_url="https://example.invalid/v1",model="test",api_key="never-write-this")
                a=collect([self.example],cfg,Path(d))
                self.assertEqual(call.call_count,1)
                self.assertEqual(a["requested"],1)
                self.assertEqual(collect([self.example],cfg,Path(d))["cached"],1)
                self.assertEqual(call.call_count,1)
                collect([self.example],dict(cfg,model="other"),Path(d))
                collect([dict(self.example,source_digest="changed")],cfg,Path(d))
                self.assertEqual(call.call_count,3)
                self.assertNotIn("never-write-this","".join(p.read_text() for p in Path(d).rglob("*.json")))

    def test_request_failure_is_not_an_empty_prediction(self):
        with TemporaryDirectory() as d, patch("src.semantic_mining.OpenAICompatClient") as mock:
            mock.return_value.chat.side_effect = RuntimeError("failed: secret-key")
            cfg=dict(base_url="https://example.invalid/v1",model="test",api_key="secret-key")
            with self.assertRaises(UnitError) as err:
                collect(self.units,cfg,Path(d))
            self.assertNotIn("secret",str(err.exception))
            self.assertEqual(mock.return_value.chat.call_count,1)
            self.assertFalse(list(Path(d).rglob("*.json")))

    def test_requires_explicit_config(self):
        with TemporaryDirectory() as d, patch.dict("os.environ",{},clear=True):
            p=Path(d)/".env"
            p.write_text("LLM_API_KEY=some-value\n")
            with self.assertRaises(UnitError):
                api_config(p)

    def test_partial_resume_reuses_only_success(self):
        from semantic_benchmark import run
        with TemporaryDirectory() as d, patch("src.semantic_mining.OpenAICompatClient") as api:
            out = Path(d)
            env = out/"project.env"
            env.write_text("LLM_MODEL=test\nLLM_BASE_URL=https://example.invalid/v1\nLLM_API_KEY=test-secret\n")
            call = api.return_value.chat
            ok = dict(content=self.response,usage={})
            empty = dict(content='{"rules":[]}',usage={})
            call.side_effect=[ok,RuntimeError("LLM API HTTP 403: test-secret")]
            with self.assertRaisesRegex(UnitError,"HTTP 403"):
                run(ROOT,out,api=True,env_file=env)
            self.assertEqual(set(json.loads((out/"result.json").read_text())["scores"]),{"rules"})
            self.assertNotIn("test-secret",(out/"report.md").read_text())
            call.reset_mock()
            call.side_effect=None
            call.return_value=empty
            resumed=run(ROOT,out,api=True,env_file=env)
            self.assertEqual(call.call_count,len(self.units)-1)
            self.assertEqual(resumed["usage"]["cached"],1)
            self.assertEqual(resumed["scores"]["llm"]["tp"],1)
            self.assertEqual(resumed["scores"]["hybrid"]["tp"],resumed["scores"]["rules"]["tp"])
            self.assertEqual(len(resumed["scores"]["hybrid"]["qa"]),len(self.gold))
            call.side_effect=RuntimeError("unavailable")
            with self.assertRaises(UnitError):
                run(ROOT,out,api=True,env_file=env,fresh=True)
            self.assertEqual(set(json.loads((out/"result.json").read_text())["scores"]),{"rules"})

    def test_source_changes_stop_before_network(self):
        import shutil
        from semantic_benchmark import run
        with TemporaryDirectory() as d, patch("src.semantic_mining.OpenAICompatClient") as api:
            root = Path(d)/"kb"
            for f in ["normalized/chunks.jsonl","graph/evidence_map.jsonl","evaluation/semantic/inputs.jsonl"]:
                (root/f).parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(ROOT/f, root/f)
            path=root/"graph/evidence_map.jsonl"
            records=[json.loads(line) for line in path.read_text().splitlines()]
            r=next(x for x in records if x["chunk_id"]==self.example["chunk_id"])
            r["permission_scope"]="未知"
            path.write_text("".join(json.dumps(x)+"\n" for x in records))
            with self.assertRaises(UnitError):
                run(root,Path(d),api=True)
            api.assert_not_called()

    def test_no_wrong_switch_evidence(self):
        u=self.units[1]
        wrong=dict(effect="off",action="自动定稿",condition="否",result="自动完成定稿功能",quote=u["text"])
        good,bad=parse_response(u,json.dumps({"rules":[wrong]}))
        self.assertFalse(good)
        self.assertEqual(len(bad),1)

    def test_prompt_cache_never_includes_model_internals(self):
        with TemporaryDirectory() as d, patch("src.semantic_mining.OpenAICompatClient") as mock:
            mock.return_value.chat.return_value = dict(
                content="<think>discard-internal-marker</think>\n"+self.response,
                raw={"choices":[{"finish_reason":"stop"}]})
            cfg=dict(base_url="https://example.invalid/v1",model="test",api_key="secret")
            result=collect([self.example],cfg,Path(d))
            self.assertEqual(len(result["records"]),1)
            self.assertNotIn("discard-internal-marker",next(Path(d).rglob("*.json")).read_text())
