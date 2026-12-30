import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock
import numpy as np
from src.citation_guard import validate_and_fix_citations
from src.kb_loader import CLMKnowledgeBase

def lines(name):
    return [json.loads(line) for line in Path('kb_data', name+'.jsonl').read_text().splitlines() if line]

class Integrity(unittest.TestCase):
    def test_all_mapped_evidence_is_retrievable(self):
        usable = {c["chunk_id"] for c in lines("normalized/chunks") if c["retrieval_usable"]}
        missing = [e["chunk_id"] for e in lines("graph/evidence_map") if e["chunk_id"] not in usable]
        self.assertEqual(len(missing), 0, missing[:4])

    def test_conflicts_resolve_both_schemas(self):
        from src.kb_loader import conflict_index
        index = conflict_index(lines("graph/conflicts"))
        self.assertEqual(len({c['conflict_id'] for values in index.values() for c in values}),14)
        self.assertIn('CONF-014', {c['conflict_id'] for c in index['FEAT:HC:HC-010']})
        self.assertEqual(len(conflict_index([{'entity_ids':['X'],'entities':['X']}])['X']),1)

    def test_vectors_do_not_survive_same_size_edit(self):
        obj=CLMKnowledgeBase.__new__(CLMKnowledgeBase)
        obj.embedder=Mock()
        obj.embedder.embed.side_effect=[[[1.,0.]],[[0.,1.]]]
        with tempfile.TemporaryDirectory() as d:
            file=str(Path(d)/'card.npy')
            obj._load_or_build_embs(file,['A'])
            obj._load_or_build_embs(file,['A'])
            new=obj._load_or_build_embs(file,['B'])
            self.assertTrue(np.allclose(new,[[0.,1.]]))
            self.assertEqual(obj.embedder.embed.call_count,2)

    def test_no_citation_invented(self):
        g=validate_and_fix_citations('合同到期自动终止。[CARD-9999]',{'CARD-0173'},['CARD-0173'])
        self.assertFalse(g['final_cites'])
        self.assertFalse(g['appended_fallback'])

if __name__ == '__main__':
    unittest.main()
