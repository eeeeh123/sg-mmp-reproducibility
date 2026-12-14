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


if __name__=="__main__":
    unittest.main()
