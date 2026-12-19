"""Offline tests for the last batch. No model or server needed."""
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import remaining as batch
import sensitivity as s
from test_phase2 import fake


def sample(i):
    return dict(question=str(i),doc_id=i,choices=["12","16","14","10"],
                correct_index=i%4,correct_label=s.LABELS[i%4])


class BatchTests(unittest.TestCase):
    def test_balance_and_aliases(self):
        rows=[sample(i) for i in range(128)]
        rows[0]["choices"][0]="0"
        rows[1]["choices"][1]="0.25"
        alt=s.grid(rows,1)
        self.assertEqual(alt,s.grid(rows,1))
        self.assertEqual(s.diagnostics(alt)["ranks"],[32]*4)
        self.assertEqual(s.diagnostics(alt)["mean_rule_pct"],25)
        for a,b in zip(rows,alt):
            j=a["correct_index"]
            self.assertEqual(a["choices"][j],b["choices"][j])
            self.assertEqual(set(map(s.ph.number,a["choices"])) & set(map(s.ph.number,b["choices"])),
                             {s.ph.number(a["choices"][j])})
        rows[0]["choices"][1]="0.00"
        with self.assertRaises(ValueError):
            s.grid(rows,1)

    def test_report_and_skip(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(s.ph,"ROOT",Path(tmp)), patch.object(s,"OUT",Path(tmp)):
            rows=[sample(i) for i in range(8)]
            a=dict(items=rows,stage="full")
            b=dict(items=s.grid(rows,1),stage=s.STAGE)
            for k in s.p.MODEL_SPECS:
                for spec in (a,b):
                    s.ph.job(k,spec,"choice","fp16",fake)
                    s.ph.job(k,spec,"choice","fp16",lambda *_: self.fail("rerun"))
            s.summarize(a,b)
            with (s.OUT/"report/items.csv").open(encoding="utf-8-sig") as f:
                out=list(csv.DictReader(f))
            self.assertEqual(len(out),32)
            self.assertEqual(sum(int(x["label_switch"]) for x in out),0)
            self.assertEqual(sum(int(x["value_switch"]) for x in out),24)

    def test_timing_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            (d/"m").mkdir()
            reg=d/"manifests/build_commands/m"
            reg.mkdir(parents=True)
            (reg/"fp16.json").write_text(json.dumps(dict(artifact_sha256="registered")))
            for i in range(4):
                log=d/"m"/f"convert_{i}.log"
                log.write_text("verified")
                log.with_suffix(".json").write_text(json.dumps(dict(model="m",operation="convert",
                    repeat=i,warmup=i==0,seconds=i or 100,artifact_sha256="registered",log_sha256=batch.sha(log))))
            self.assertEqual(batch.verify(d,"m","convert",d)[0]["mean_s"],2)
            log.write_text("changed")
            with self.assertRaises(ValueError):
                batch.verify(d,"m","convert",d)

    def test_failure_is_not_success(self):
        with patch.object(batch,"measure",side_effect=ValueError("missing GGUF")), patch.object(batch,"run") as run:
            with self.assertRaisesRegex(ValueError,"Partial batch"):
                batch.batch(None)
            self.assertEqual(run.call_count,6)
            self.assertEqual(run.call_args.args,("sensitivity.py","--report"))
