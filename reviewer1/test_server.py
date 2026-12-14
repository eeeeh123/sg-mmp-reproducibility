"""v4 integration tests using synthetic records and mocked model calls."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import server as s


class Integration(unittest.TestCase):
    def test_mcq_resume(self):
        item = dict(question="toy",choices=["5","6","7","8"],correct_index=0,correct_label="A")
        manifest = dict(demos=[item]*5,items=[dict(item,doc_id=i) for i in range(4)])
        fake = SimpleNamespace(ROW_METADATA={},load_model=lambda *args:(None,None))
        scores = [[0.,1.,0.,0.]]*2
        with (tempfile.TemporaryDirectory() as tmp,
              patch.object(s.f,"prepare_manifest",return_value=manifest),
              patch.object(s.r,"configure_direct_eval",return_value=(fake,"fp16")),
              patch.object(s.p,"GSM8K_TEST_SIZE",4),
              patch.object(s.f,"score_choice_batch",side_effect=[scores,InterruptedError(),scores]) as mock):
            path = Path(tmp)/"scores.jsonl"
            with self.assertRaises(InterruptedError):
                s.mcq("qwen05","fp16",None,"rotate",path)
            s.mcq("qwen05","fp16",None,"rotate",path)
            self.assertEqual(mock.call_count,3)
            self.assertEqual([x["doc_id"] for x in s.r.read_jsonl(path)],list(range(4)))
            self.assertTrue(all(x["gold_label"]=="D" for x in s.r.read_jsonl(path)))
            with self.assertRaises(ValueError):
                s.mcq("qwen05","fp16",None,"distractors",path)

    def test_screen(self):
        splits = s.p.make_disjoint_screen_splits(2000)
        for x,seed in zip(splits,s.p.CALIB_SEEDS):
            x["calibration_seed"] = seed
        lock = dict(screen_splits=splits)
        rows = [dict(name=f"{i}.{role}",layer=i,short=role,n_params=1)
                for i in range(4) for role in ["o_proj","gate_proj","up_proj","down_proj"]]
        selection = dict(module_rows=rows)
        def probe(key,i,*args):
            self.assertNotEqual(s.r.require_protocol()["screen_splits"][i]["indices"],splits[i]["indices"])
            file = s.r.screen_file(key,i)
            s.r.append_jsonl(file,dict(type="baseline"))
            for j in range(4):
                s.r.append_jsonl(file,dict(type="layer",layer=j,drop_vs_fp16=j))
        with (tempfile.TemporaryDirectory() as tmp,
              patch.object(s,"OUT",Path(tmp)),patch.object(s.r,"SCREEN_DIR",Path(tmp)/"screens"),
              patch.object(s.r,"get_dataset",return_value=(range(2000),[])),
              patch.object(s.r,"build_screen_bank"),patch.object(s.r,"screen_model",side_effect=probe)):
            s.screen("toy",lock,selection)
            policy = s.r.read_json(Path(tmp)/"screens/toy/policy.json")
            self.assertEqual(policy["selected_layers"],[3])
            self.assertEqual(policy["calls"],15)
            ids = [i for split in splits+policy["splits"] for i in split["indices"]]
            self.assertEqual(len(set(ids)),1536)
            self.assertGreaterEqual(min(ids),5)


if __name__=="__main__":
    unittest.main()
