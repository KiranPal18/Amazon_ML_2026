"""Tiny synthetic correctness checks; these do not train on challenge data."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from src.common import dump
from src.features import feature_rows
from src.index import build
from src.metrics import evaluate, score_sets, tune
from src.normalize import compact_name, native, ocr_view, record, set_aliases
from src.predict import infer_part, init_worker, complete_parts
from src.retrieval import Retriever
from src.submit import validate
from src.speed_cache import build as build_frequencies, build_compact, build_countries
from src.index import country_token


def row(eid,name,addr,country="France"):
    return dict(entity_id=eid,business_name=name,business_address=addr,country=country)


class Invariants(unittest.TestCase):
    def test_metric_singletons_and_retrieval_misses(self):
        self.assertEqual(score_sets([],[]),1)
        self.assertEqual(score_sets([],["S2-x"]),0)
        self.assertEqual(score_sets(["S2-x"],[]),0)
        self.assertAlmostEqual(score_sets(["a","b"],["a","b","c"]),2.5/3.5)
        meta=[{"id":"S1-a","truth":["S2-a","S2-missed"]},{"id":"S1-b","truth":[]},{"id":"S1-c","truth":["S3-missed"]}]
        f=pd.DataFrame({"anchor":["S1-a","S1-b"],"target":["S2-a","S2-decoy"],"label":[1,0]})
        p=np.array([.9,.1])
        score=evaluate(meta,f,p,.5)
        self.assertAlmostEqual(score["macro_f05"],((1.25/1.5)+1)/3)
        policy,_=tune(meta,f,p)
        self.assertAlmostEqual(policy["macro_f05"],score["macro_f05"])

    def test_normalization_keeps_evidence(self):
        a=record(row("S1-a","ग्लोबल एक्सपोर्ट्स प्राइवेट लिमिटेड","002430 Larkspur Lane"))
        b=record(row("S2-a","Global Exports Private Limited","2430 Larkspur Ln"))
        self.assertTrue(a.native_name)
        self.assertTrue(a.c)
        self.assertEqual(a.numbers,b.numbers)
        self.assertIn("े",native("प्राइवेट"))
        self.assertEqual(compact_name("Example Labs.com"),compact_name("Example Labs"))
        self.assertEqual(ocr_view("K0ri 0035"),"Kori 0035")

    def test_index_inference_and_strict_tsv(self):
        set_aliases({})
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            (root/"test").mkdir()
            sources={1:[row("S1-a","École Lumière SARL","5 bis Rue Pierre, Bordeaux"),
                        row("S1-b","Solo Business","21 Unique Lane, Paris")],
                     2:[row("S2-a","Ecole Lumiere","Bordeaux, 5 bis Rue Pierre"),
                        row("S2-b","Completely Different","98 Main Lane, Lyon")],
                     3:[row("S3-a","Ecole Lumiere SAS","005 bis Rue Pierre, Bordeaux")]}
            for s,values in sources.items():
                with (root/"test"/f"test_source{s}.tsv").open("w",encoding="utf-8",newline="") as f:
                    writer=csv.DictWriter(f,fieldnames=list(values[0]),delimiter="\t")
                    writer.writeheader(); writer.writerows(values)
            index=root/"test.sqlite"
            build(root,"test",index)
            build_frequencies(index)
            ret=Retriever(index,candidates=8,route_k=8)
            self.assertIsNotNone(ret.frequency_con)
            self.assertTrue(ret.zero_rank_index)
            for term in ('necole','gcol','abordeaux','nnosuchword'):
                old=ret.con.execute('SELECT doc FROM vocab WHERE term=?',(term,)).fetchone()
                self.assertEqual(ret.df(term),old[0] if old else 0)
            for expression in ('"necole"','"necole" OR "ndifferent"','("necole" AND "abordeaux") OR "gcol"'):
                query=f'"{country_token("france")}" AND ({expression})'
                previous=ret.con.execute('SELECT rowid,rank FROM search WHERE search MATCH ? ORDER BY rank LIMIT 8',(query,)).fetchall()
                self.assertTrue(all(score==0. for _,score in previous))
                self.assertEqual(ret.query(expression,'france',8),[rid for rid,_ in previous])
            ret.close()
            build_compact(index); build_countries(index)
            ret=Retriever(index,candidates=8,route_k=8,low_memory=True)
            for term,doc in ret.con.execute('SELECT term,doc FROM vocab'):
                self.assertEqual(ret.df(term),doc)
            self.assertEqual(ret.df('nosuchword'),0)
            for expression in ('"necole"','"necole" OR "ndifferent"','("necole" AND "abordeaux") OR "gcol"'):
                query=f'"{country_token("france")}" AND ({expression})'
                expected=ret.con.execute('SELECT rowid FROM search WHERE search MATCH ? ORDER BY rank LIMIT 8',(query,)).fetchall()
                self.assertEqual(ret.query(expression,'france',8),[rid for rid, in expected])
                self.assertEqual(ret.query(expression,'not-a-country',8),[])
            a=record(sources[1][0]); cand=ret.generate(a)
            ids={b.id for b,_ in cand}
            self.assertIn("S2-a",ids); self.assertIn("S3-a",ids)
            fs=feature_rows(a,cand,ret)
            selected=[1] if len(cand)>1 else [0]
            partial=feature_rows(a,cand,ret,selected=selected)
            for f,original_i in zip(partial,selected):
                self.assertEqual(f,fs[original_i])
            self.assertEqual(feature_rows(a,cand,ret,selected=[]),[])
            self.assertEqual(len(fs),len(cand))
            self.assertTrue(all(np.isfinite(list(f.values())).all() for f in fs))
            self.assertEqual(set(fs[0]),set(fs[-1]))
            model=root/"model"; model.mkdir()
            dump(model/"bundle.json",{"models":[],"retrieval":{"candidates":8,"route_k":8,"bridge":2},
                 "policy":{"threshold":.8,"gate":.85}})
            init_worker(index,model)
            pred=root/"pred"; pred.mkdir()
            result=infer_part(0,sources[1],pred)
            self.assertEqual(result["anchors"],2)
            self.assertGreaterEqual(result["matches"],2)
            self.assertIn(0,complete_parts(pred))
            # Existing checkpoint files did not store file sizes; keep them resumable.
            old_marker=dict(result); old_marker.pop('file_sizes')
            dump(pred/'part-000000.done.json',old_marker)
            self.assertIn(0,complete_parts(pred))
            original_scores=(pred/'part-000000.scores.tsv').read_bytes()
            (pred/'part-000000.scores.tsv').unlink()
            self.assertNotIn(0,complete_parts(pred))
            (pred/'part-000000.scores.tsv').write_bytes(original_scores)
            matching=root/"matching.tsv"; candidate=root/"candidate.tsv"
            matching.write_text("source1_entity_id\tmatched_entity_ids\n"+(pred/"part-000000.matching.tsv").read_text(encoding="utf-8"),encoding="utf-8")
            candidate.write_text("source1_entity_id\tcandidate_entity_ids\n"+(pred/"part-000000.candidate.tsv").read_text(encoding="utf-8"),encoding="utf-8")
            validate(root,index,matching,candidate,root/"validation.sqlite")
            # Check strict validation actually rejects a match outside the scored set.
            matching.write_text("source1_entity_id\tmatched_entity_ids\nS1-a\tS3-nonexistent\nS1-b\t\n",encoding="utf-8")
            with self.assertRaises(ValueError):
                validate(root,index,matching,candidate,root/"validation.sqlite")
            ret.close()
            # Worker globals keep a read connection open on Windows.
            import src.predict as predict
            predict.INDEX.close()


if __name__=="__main__":
    unittest.main()
