"""CPU fixtures. No pretrained tokenizer, checkpoint or GPU is loaded."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import phase2 as ph
import phase2_report as tables
import timing


def item(i):
    return dict(doc_id=i, question=f"test {i}", choices=["1","2","3","4"],
                correct_index=i%4, correct_label=ph.LABELS[i%4])


def fake(items, mode):
    return [dict(doc_id=x["doc_id"], choices=x["choices"], scores=[4,3,2,1],
                 prompt="prompt", prediction_label="A", correct=int(x["correct_label"]=="A"),
                 gold_label=x["correct_label"], seconds=.3, work="test", legal_ids=[1,2,3,4],
                 final_prompt="prompt"+ph.FINAL, unconstrained_token=0, unconstrained_outside_mask=True)
            for x in items]


class FollowUp(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        root = patch.object(ph,"ROOT",self.root)
        root.start()
        self.addCleanup(root.stop)
        self.spec = dict(stage="dev",items=[item(i) for i in range(4)])

    def test_candidates(self):
        x = item(3)
        pool = {ph.number(str(i)):str(i) for i in range(-10,22)}
        pool[ph.number("4")] = "4.00"
        y = ph.replace_wrong(x,pool)
        self.assertEqual(y,ph.replace_wrong(x,pool))
        self.assertEqual(y["choices"][3],"4")
        self.assertEqual(set(y["choices"]) & set(x["choices"]),{"4"})
        self.assertEqual(y["question"],x["question"])
        with self.assertRaises(ValueError):
            ph.replace_wrong(x,{})

    def test_dev(self):
        from server import f
        train = [dict(question=f"q{i}", answer=f"reason {i} #### {i}") for i in range(2100)]
        splits = []
        for i,seed in enumerate(ph.p.CALIB_SEEDS):
            ids = list(range(5+i*256,5+(i+1)*256))
            splits.append(dict(split_id=i,calibration_seed=seed,n=256,indices=ids,
                               indices_sha256=ph.p.json_sha256(ids)))
        lock = dict(train_size=len(train),screen_splits=splits)
        demos = [f.make_item(x["question"],x["answer"],list(map(str,range(5,100))),i)
                 for i,x in enumerate(train[:5])]
        spec = ph.design("dev",lock,dict(demos=demos),train,f)
        ids = ph.dev_ids(lock)
        self.assertEqual(ids, [x["train_index"] for x in spec["items"]])
        forbidden = train[ids[0]]
        self.assertNotIn(ids[0],ph.dev_ids(lock,train,[forbidden]))
        for s in splits+ph.alternate_splits(lock):
            self.assertFalse(set(ids)&set(s["indices"]))
        self.assertEqual(len(set(ids)),128)
        self.assertTrue(min(ids)>=5)
        for s in ph.LABELS:
            self.assertEqual(sum(x["correct_label"]==s for x in spec["items"]),32)
        target = spec["items"][0]
        prompt, = ph.prompts(f,None,"qwen05",spec,[target],"choice")
        self.assertEqual(prompt.count(ph.FINAL),5)
        self.assertNotIn("reason "+str(target["train_index"])+" ",prompt)
        self.assertTrue(prompt.endswith("Answer:"))

    def test_mask(self):
        import torch
        class Encoding(dict):
            def to(self, device):
                return self
        class Tokenizer:
            pad_token_id = 0
            eos_token_id = 0
            def encode(self, label, **kw):
                return [ph.LABELS.index(label)+1]
            def decode(self, ids):
                return ph.LABELS[ids[0]-1]
            def batch_decode(self,*a,**kw):
                return ["work #### 22 Question: ignore"]
            def __call__(self, prompts, **kw):
                return Encoding(input_ids=torch.tensor([[1,2]]))
        class Model:
            device = "cpu"
            def generate(self, **kw):
                assert kw["do_sample"] is False
                return torch.tensor([[1,2,4]])
            def __call__(self, **kw):
                return SimpleNamespace(logits=torch.tensor([[[99.,0.,1.,8.,2.]]]))
        row, = ph.constrained(Model(),Tokenizer(),["P"])
        self.assertEqual(row["scores"],[0,1,8,2])
        self.assertTrue(row["unconstrained_outside_mask"])
        self.assertEqual(row["final_prompt"],"Pwork"+ph.FINAL)
        with patch.object(Tokenizer,"encode",return_value=[1,2]), self.assertRaises(ValueError):
            ph.constrained(Model(),Tokenizer(),["P"])

    def test_resume(self):
        spec = dict(self.spec,items=[item(i) for i in range(5)])
        def worker(batch,mode):
            if batch[0]["doc_id"]==2:
                raise InterruptedError
            return fake(batch,mode)
        args = ("qwen05",spec,"choice","fp16")
        with self.assertRaises(InterruptedError):
            ph.job(*args,worker)
        called = []
        def resume(batch,mode):
            called.append(len(batch))
            return fake(batch,mode)
        ph.job(*args,resume)
        ph.job(*args,resume)
        self.assertEqual(called,[2,1])
        with self.assertRaises(ValueError):
            ph.job("qwen05",dict(spec,seed=99),"choice","fp16")
        path = next(self.root.rglob("0002.json"))
        data = ph.read(path)
        data["rows"][0]["scores"][0] += 1
        path.write_text(json.dumps(data))
        with self.assertRaises(ValueError):
            ph.job(*args,resume)

    def test_gate(self):
        with self.assertRaises(FileNotFoundError):
            ph.gate(self.spec,True)
        for key in ph.p.MODEL_SPECS:
            for mode in ph.MODES:
                ph.job(key,self.spec,mode,"fp16",fake)
        self.assertFalse(ph.gate(self.spec,True)["passed"])
        self.assertFalse(ph.gate(self.spec)["passed"])
        with self.assertRaises(ValueError):
            ph.pin(self.root/"decision.json",{"passed":True})
        stats = {i:dict(label=dict(accuracy=30,gap=25),text=dict(accuracy=33),
                        choice=dict(accuracy=38,gap=20,invalid_rate=0)) for i in range(4)}
        self.assertTrue(ph.decision(stats)["passed"])
        stats[1]["choice"]["gap"]=50
        self.assertFalse(ph.decision(stats)["passed"])

    def test_gate_refuses_changed_data(self):
        def worker(batch, mode):
            rows = fake(batch,mode)
            if mode=="choice":
                for row in rows:
                    row.update(correct=1,prediction_label=row["gold_label"],
                               scores=[int(s==row["gold_label"]) for s in ph.LABELS])
            return rows
        for key in ph.p.MODEL_SPECS:
            for mode in ph.MODES:
                ph.job(key,self.spec,mode,"fp16",worker)
        self.assertTrue(ph.gate(self.spec,True)["passed"])
        self.assertTrue(ph.gate(self.spec)["passed"])
        path = next(self.root.rglob("0000.json"))
        data = ph.read(path)
        data["rows"][0]["seconds"]+=1
        data["sha256"] = ph.p.json_sha256(data["rows"])
        path.write_text(json.dumps(data))
        with self.assertRaises(ValueError):
            ph.gate(self.spec)

    def test_pairs(self):
        a = fake(self.spec["items"],"label")
        meta = dict(seed="",variant="fp16")
        data = tables.paired("m",a,a,meta,"label","choice")
        self.assertEqual([x["n"] for x in tables.transitions(data)],[4,1,3])
        with self.assertRaises(ValueError):
            tables.paired("m",a,a,meta,"label","content")
        with self.assertRaises(ValueError):
            tables.paired("m",a,a[::-1],meta,"label","choice")

    def test_immutable_sources(self):
        r = SimpleNamespace(state_path=None,state_metadata_path=None)
        orig = self.root/"v4.pt"
        orig.write_bytes(b"frozen")
        with patch.object(ph.p,"state_path",return_value=orig),ph.isolated_states(r,"gemma2",41):
            self.assertEqual(r.state_path("gemma2",41,"sg_mmp"),orig)
            with self.assertRaises(ValueError):
                r.state_path("gemma2",97,"sg_mmp")
        self.assertIsNone(r.state_path)
        with patch.object(ph.p,"state_path",return_value=self.root/"missing"),ph.isolated_states(r,"gemma2",41):
            self.assertIn("scratch",r.state_path("gemma2",41,"sg_mmp").parts)

    def test_probe(self):
        def run(cmd,**kw):
            print(cmd, file=kw["stdout"])
        with patch.object(timing.subprocess,"run",side_effect=run):
            for i,s in enumerate(["", "offloaded 0/12 layers to GPU","offloaded 2/12 layers to GPU"]):
                with self.assertRaises(ValueError):
                    timing.load_measure(s+"\nMODEL_LOAD_SECONDS=1.2",self.root/str(i))
            self.assertEqual(timing.load_measure("offloaded 12/12 layers to GPU\nMODEL_LOAD_SECONDS=1.2",
                                                  self.root/"ok"),1.2)
        self.assertEqual(timing.summarize([{"seconds":1},{"seconds":3}])["median_s"],2)
        with self.assertRaises(ValueError):
            timing.summarize([{"seconds":0}])

    def test_conversion_mismatch(self):
        target = self.root/"test.gguf"
        with patch.object(timing.subprocess,"run",side_effect=lambda *a,**kw:target.write_bytes(b"test")):
            with self.assertRaisesRegex(ValueError,"SHA256"):
                timing.conversion([],target,self.root/"log","changed")
            with self.assertRaisesRegex(ValueError,"overwrite"):
                timing.conversion([],target,self.root/"log2","changed")

    def test_quant_resume_and_private_cleanup(self):
        import server
        from contextlib import nullcontext
        key = "qwen05"
        spec = dict(self.spec,stage="full")
        old = self.root/"original.pt"
        old.write_bytes(b"old")
        loaded = []
        def load(key,method):
            loaded.append(method)
            return None,SimpleNamespace(padding_side="left")
        direct = SimpleNamespace(load_model=load)
        def write(key,seed,v):
            path = r.state_path(key,seed,v)
            self.assertNotEqual(path,old)
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(v.encode())
        r = SimpleNamespace(release_after_stage=lambda fn:fn, configure_determinism=lambda seed:None,
            configure_direct_eval=lambda k,v,s:(direct,ph.p.method_id(v,s)),
            state_path=None,state_metadata_path=None,MAX_CONCURRENT_RAM_BUILDERS=1,MIN_AVAILABLE_RAM_GIB=24,
            build_bank=lambda k,s,*a,**kw:write(k,s,"precision_bank"),
            materialize=lambda k,s,v,*a,**kw:write(k,s,v),
            require_current_state_metadata=lambda meta,path,k,s,v:dict(
                parameter_weighted_average_bits=4 if v=="gptq_w4" else 4.9,selected_layers=[1]))
        def score(*args):
            if loaded[-1].startswith("sg_mmp") and len(loaded)==3:
                raise InterruptedError
            return fake(*args[-2:])
        with (patch.object(ph.p,"CALIB_SEEDS",[41]),
              patch.object(ph.p,"state_path",side_effect=lambda k,s,v:old if v=="gptq_w4" else self.root/"absent"),
              patch.object(server,"r",r),patch.object(ph,"infer",side_effect=score),
              patch.object(ph,"model_lock",side_effect=lambda k:nullcontext()),
              patch("preflight.inputs"),patch.object(server,"verify_protocol",return_value=(
                  {},dict(selected_layers=[1],actual_avg_bits=4.9)))):
            with self.assertRaises(InterruptedError):
                ph.run_model(key,spec,True)
            tmp=self.root/"scratch"/key/"41"
            self.assertTrue((tmp/"precision_bank.pt").is_file())
            ph.run_model(key,spec,True)
            ph.run_model(key,spec,True)
            self.assertEqual(loaded,["fp16","gptq_w4__c41","sg_mmp__c41","sg_mmp__c41"])
            self.assertEqual(old.read_bytes(),b"old")
            self.assertTrue((tmp/"verified.json").exists())
            self.assertFalse(list(tmp.glob("*.pt")))
