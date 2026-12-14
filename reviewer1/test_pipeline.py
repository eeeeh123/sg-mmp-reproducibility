"""CPU-only fixtures for analysis, allocation and resume checks."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import checks
import report


class Guards(unittest.TestCase):
    def test_resume_and_stale(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"test.jsonl"
            rows = [dict(doc_id=i,correct=1,mode="label",scores=[1,0,0,0],
                         prediction_label="A",gold_label="A") for i in range(2)]
            path.write_text("".join(json.dumps(row)+"\n" for row in rows))
            self.assertEqual(checks.prefix(path,{"mode":"label"},2),2)
            with self.assertRaises(ValueError):
                checks.prefix(path,{"mode":"text"},2)
            with self.assertRaises(ValueError):
                checks.prefix(path,{},4)
            with path.open("a") as stream:
                stream.write(json.dumps(rows[0])+"\n")
            with self.assertRaises(ValueError):
                checks.prefix(path,{},1)

    def test_template(self):
        rows = [dict(name=f"{i}.{role}",layer=i,short=role,n_params=1)
                for i in range(4) for role in sorted(checks.p.ELIGIBLE_SHORT_NAMES)]
        selection = dict(module_rows=rows,selected_layers=[0],actual_avg_bits=4+4*16/28)
        fixed,uniform = [checks.allocation("toy",v,selection) for v in ("fixed","uniform")]
        self.assertNotEqual(fixed,uniform)
        for names in (fixed,uniform):
            self.assertEqual(len(names),16)
            self.assertTrue(all(x["name"] in names for x in rows if x["short"] in checks.p.QKV_SHORT_NAMES))
        selection["actual_avg_bits"]=4
        with self.assertRaises(ValueError):
            checks.allocation("toy","fixed",selection)

    def test_crossed(self):
        values = np.array([[100,-100],[-100,100],[0,0]])
        result = report.estimate(values)
        self.assertEqual(result["item95"],[0,0])
        self.assertLess(result["crossed95"][0],0)
        self.assertGreater(result["crossed95"][1],0)

    def test_transitions(self):
        def synthetic(key,method,mode):
            choices = ["1","2","3","4"]
            if mode=="rotate":
                choices = ["2","3","4","1"]
            if mode=="distractors":
                choices = ["1","4","3","2"]
            gold = "ABCD"[choices.index("1")]
            vals = [1,1,0,0] if method=="fp16" else [1,0,1,0]
            return [dict(doc_id=i,correct=v,choices=choices,gold_label=gold,
                         prediction_label=gold if v else "ABCD"[choices.index("2")])
                    for i,v in enumerate(vals)]
        with patch.object(report,"load",synthetic), patch.dict(report.TABLES,clear=True):
            report.conditions("toy",["free","label","text","rotate","distractors"],checks.p.CALIB_SEEDS)
            row = report.TABLES["transitions"][0]
            self.assertEqual([row[k] for k in ("11","10","01","00")],[1,1,1,1])
            self.assertTrue(all(x["answer_switch"]==0 for x in report.TABLES["switches"]))
            self.assertTrue(all(x["pp"]==0 for x in report.TABLES["interaction"]))


if __name__=="__main__":
    unittest.main()
