"""Smoke-test the training/reporting API with tiny invented numerical examples."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
from src.common import dump
from src.train import train


class TrainingSmoke(unittest.TestCase):
    def test_small_cpu_fit_and_saved_bundle(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); pairs=root/"pairs"; pairs.mkdir()
            table=[]; meta=[]
            for part in ("fit","dev","cal","audit"):
                for i in range(8):
                    aid=f"S1-{part}-{i}"
                    truth=[] if i%4==0 else [f"S2-{part}-{i}-0"]
                    meta.append({"id":aid,"partition":part,"country":"us","truth":truth,
                                 "candidates":3,"found":len(truth),"missed":[]})
                    for j in range(3):
                        tid=f"S2-{part}-{i}-{j}"; y=int(tid in truth)
                        table.append({"anchor":aid,"target":tid,"country":"us","partition":part,
                                      "label":y,"heuristic":.9 if y else .1,
                                      "similarity":float(y)+i*.001,"conflict":float(1-y)})
            pd.DataFrame(table).to_parquet(pairs/"part-00000.parquet",index=False)
            dump(pairs/"anchors.json",meta)
            dump(pairs/"manifest.json",{"version":"1.0","index":{"aliases":{"mapping":{}}},
                 "candidates":64,"route_k":32,"bridge":2})
            args=SimpleNamespace(pairs=str(pairs),out=str(root/"model"),device="CPU",iterations=5,
                 depth=2,gpu_ram_part=.5,threads=1,seeds=[42],max_fit_pairs=100,max_dev_pairs=100,
                 ablate=False,train_country=None,audit_country=None)
            train(args)
            bundle=json.loads((root/"model/bundle.json").read_text(encoding="utf-8"))
            metrics=json.loads((root/"model/metrics.json").read_text(encoding="utf-8"))
            self.assertIn(bundle["selected"],metrics)
            self.assertEqual(metrics[bundle["selected"]]["audit"]["all"]["anchors"],8)
            self.assertTrue((root/"model/full_42.cbm").exists())
            self.assertTrue((root/"model/CONCLUSIONS.md").exists())


if __name__=="__main__":
    unittest.main()
