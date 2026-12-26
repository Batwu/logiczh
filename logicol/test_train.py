import random
import json
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from .data import load_data, groups, describe, batches, Group
from .objective import inputs, encode, pool, masks, objective, query_prefix
from . import train


def distributed_worker(rank, url):
    dist.init_process_group("gloo", init_method=url, rank=rank, world_size=2)
    try:
        torch.manual_seed(3)
        vectors = torch.randn(10, 16)
        group1, group2 = Group([{},{}],False), Group([{},{},{}],False)
        full = vectors.clone().requires_grad_()
        ref, _ = objective(full, [[group1,group2]])
        ref.backward()
        part = slice(0,4) if rank==0 else slice(4,10)
        shard = vectors[part].clone().requires_grad_()
        actual, _ = objective(shard, [[group1],[group2]])
        actual.backward()
        torch.testing.assert_close(actual, ref)
        torch.testing.assert_close(shard.grad/2, full.grad[part])
        group1.rows = [{"documents":["a","b"]},{"documents":["b"]}]
        group2.rows = [{"documents":[k]} for k in ("a","c","d")]
        ids = [["a","b"],["a","c","d"]]
        batch = [[group1],[group2]]
        actual, _ = objective(shard, batch, sampled_ids=ids[rank])
        from .losses import supercon_loss
        pos, neg, _, _ = masks(batch, "cpu", ids)
        ref = supercon_loss(full, pos, neg)
        torch.testing.assert_close(actual, ref)
        grad = torch.autograd.grad(actual, shard)[0]
        torch.testing.assert_close(grad/2, torch.autograd.grad(ref, full)[0][part])

        # The default two-rank plan alternates 2+1 and 1+2 whole groups.
        groups_ = [Group([{"documents": [str(i)]} for _ in range(2)], False) for i in range(6)]
        for batch in batches(groups_, 0, 42, 2):
            ids = [[r["documents"][0] for g in s for r in g.rows] for s in batch]
            full = torch.randn(12, 16, requires_grad=True)
            pos, neg, _, _ = masks(batch, "cpu", ids)
            ref = supercon_loss(full, pos, neg)
            cut = 2*len(ids[0])
            part = slice(0, cut) if rank == 0 else slice(cut, None)
            shard = full[part].detach().requires_grad_()
            actual, _ = objective(shard, batch, sampled_ids=ids[rank])
            torch.testing.assert_close(actual, ref)
            grad = torch.autograd.grad(actual, shard)[0]
            torch.testing.assert_close(grad/2, torch.autograd.grad(ref, full)[0][part])
    finally:
        dist.destroy_process_group()


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.corpus = load_data("data/logicol/hybrid")

    def test_retrieval_defaults_and_overrides(self):
        config = json.loads((train.ROOT/"experiment_zhquest_v3.json").read_text())
        lock = json.loads((train.ROOT/"models.lock.json").read_text())
        for size in ("0.6B", "4B"):
            key = "qwen3-" + size.lower()
            spec = config["models"][key]
            a = train.arguments(["--size", size])
            self.assertEqual(query_prefix(a.instruction), spec["query_prefix"])
            self.assertEqual((a.model, a.revision), (spec["model_id"], lock[key]["revision"]))
            self.assertEqual(a.max_length, spec["max_length"])
            self.assertEqual(a.max_length, 8192)
            self.assertTrue(a.flip_false_negative_full)
            self.assertEqual(a.output, Path("outputs/logicol-v2")/size)
            smoke = train.arguments(["--size", size, "--smoke-steps", "1"])
            self.assertEqual(smoke.output, a.output.with_name(size+"-smoke"))
        custom = train.arguments(["--max-length", "512", "--instruction", "", "--revision", "custom",
                                  "--no-flip-false-negative-full", "--groups-per-device", "2",
                                  "--temperature", "0.2", "--output", "my-run"])
        self.assertEqual((custom.max_length, query_prefix(custom.instruction), custom.revision), (512, "", "custom"))
        self.assertFalse(custom.flip_false_negative_full)
        self.assertEqual((custom.groups_per_device, custom.temperature, custom.output), (2, .2, Path("my-run")))
        self.assertIsNone(train.arguments(["--model", str(train.HERE)]).revision)
        self.assertIsNone(train.arguments(["--model", "custom/retriever"]).revision)

    def test_default_batch_plan(self):
        pool_ = groups(self.rows, .5, 42)
        for world in (1, 2, 3, 4):
            plan = list(batches(pool_, 0, 42, world))
            self.assertEqual(len(plan), 76 if world <= 3 else 57)
            self.assertTrue(all(len(s) >= 1 for b in plan for s in b))
            self.assertTrue(all(sum(map(len, b)) == max(world, 3) for b in plan))
            self.assertEqual({id(g) for b in plan for s in b for g in s}, {id(g) for g in pool_})
            if world == 2:
                self.assertEqual([list(map(len, b)) for b in plan[:2]], [[2,1],[1,2]])
        sizes = [sum(len(g.rows) for g in b[0]) for e in range(10) for b in batches(pool_, e, 42, 1)]
        self.assertEqual((len(sizes), sum(sizes)), (760, 11923))
        self.assertEqual(len(list(batches(pool_, 0, 42, 2, 1))), 114)

    def test_document_whitespace_and_empty_title(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            row = dict(query_id="q", queries=["甲"], operators=[], nl_query="甲", documents=["d"])
            for name, record in [("train_zh_natural", row), ("corpus", dict(idx="d", title="", text=" 甲 ")),
                                 ("qrels", dict(query_id="q", doc_id="d", score=1))]:
                (root/(name+".jsonl")).write_text(json.dumps(record))
            self.assertEqual(load_data(root)[1]["d"], "\n 甲 ")

    def test_flip_false_negative_full(self):
        a = Group([{"documents":["x","y"]}], False)
        b = Group([{"documents":["y"]},{"documents":["x"]}], False)
        batch = [[a,b]]
        baseline = masks(batch, "cpu")
        pos, neg, sub, exc = masks(batch, "cpu", [["x","y","x"]])
        self.assertEqual(baseline[0][0,1::2].tolist(), [1,0,0])
        self.assertEqual(pos[0,1::2].tolist(), [1,1,1])
        self.assertEqual(pos[4,1::2].tolist(), [1,0,1])
        self.assertEqual(neg[4,1::2].tolist(), [0,1,0])
        self.assertTrue(torch.equal(sub, baseline[2]) and torch.equal(exc, baseline[3]))
        split = masks([[a],[b]], "cpu", [["x"],["y","x"]])
        self.assertTrue(torch.equal(split[0], baseline[0]))
        with self.assertRaises(ValueError):
            masks(batch, "cpu", [["x","x","y"]])

    def test_flip_preserves_sampling_and_subset_positives(self):
        batch = next(batches(groups(self.rows, .5, 42), 0, 42, 1, 2))
        original = inputs(batch[0], self.corpus, random.Random(43), "test")
        texts, ids = inputs(batch[0], self.corpus, random.Random(43), "test", return_ids=True)
        self.assertEqual(texts, original)
        self.assertEqual(texts[1::2], [self.corpus[k] for k in ids])
        base, _, sub, exc = masks(batch, "cpu")
        pos, neg, sub2, exc2 = masks(batch, "cpu", [ids])
        gold = torch.tensor([[k in row["documents"] for k in ids]
                             for group in batch[0] for row in group.rows])
        expected = base[::2, 1::2].bool() | gold
        self.assertTrue(torch.equal(pos[::2, 1::2].bool(), expected))
        self.assertTrue(torch.equal(neg[::2, 1::2].bool(), ~expected))
        self.assertTrue(torch.equal(sub, sub2) and torch.equal(exc, exc2))
        self.assertGreater(pos.sum(), base.sum())

    def test_not_and_relations(self):
        pool_ = groups(self.rows, 0, 42)
        g = next(g for g in pool_ if any(r["query_id"]=="train_44" for r in g.rows))
        ids = [r["query_id"] for r in g.rows]
        x,y = ids.index("train_44"),ids.index("train_3747")
        a,b = [next(i for i,r in enumerate(g.rows) if r["queries"]==[atom])
               for atom in g.rows[x]["queries"]]
        pos, neg, sub, exc = masks([[g]], "cpu")
        self.assertTrue(exc[x,y] and exc[y,x] and exc[x,b] and exc[y,a])
        self.assertTrue(sub[x,a] and sub[y,b] and not sub[x,b])
        self.assertTrue(pos[2*a,2*x+1] and not neg[2*a,2*x+1])
        self.assertFalse(neg[:,::2].any())

    def test_real_data(self):
        for seed in [42,7,101]:
            for alpha in [0,.5,1]:
                pool_ = groups(self.rows,alpha,seed)
                info = describe(self.rows,self.corpus,pool_)
                self.assertEqual((info["covered"],info["restored"],info["positives"]),(990,103,55945))
                self.assertEqual(sum(bool(q["operators"]) for g in pool_ for q in g.rows),568)
                self.assertEqual(sum(q["operators"]==["NOT"] for g in pool_ for q in g.rows),231)
                steps = list(batches(pool_,0,seed,2,1))
                self.assertEqual({q["query_id"] for batch in steps for shard in batch for g in shard for q in g.rows},
                                 {q["query_id"] for q in self.rows})

    def test_pooling(self):
        h = torch.randn(2,4,12)
        mask = torch.tensor([[0,0,1,1],[1,1,1,0]])
        torch.testing.assert_close(pool(h,mask),torch.nn.functional.normalize(h[[0,1],[3,2]]))

    def test_tiny_qwen(self):
        from transformers import Qwen3Config, Qwen3Model, AutoModel
        torch.manual_seed(7)
        cfg = Qwen3Config(vocab_size=512, hidden_size=32, intermediate_size=64, head_dim=8,
                          num_attention_heads=4, num_key_value_heads=2, num_hidden_layers=2,
                          use_cache=False, pad_token_id=0)
        net = Qwen3Model(cfg)
        net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
        opt = torch.optim.AdamW(net.parameters(),lr=1e-3)
        b = next(batches(groups(self.rows,.5,42),0,42,1,1,True))
        texts = inputs(b[0], self.corpus, random.Random(42), "test")
        self.assertEqual(len(texts),12)
        self.assertTrue(texts[0].startswith("Instruct: test\nQuery:"))
        self.assertFalse(texts[1].startswith("Instruct:"))
        # Synthetic IDs exercise the architecture offline, not tokenizer quality.
        ids = [list(s.encode())[:48] for s in texts]
        tokens = torch.tensor([[0]*(48-len(seq))+[x+1 for x in seq] for seq in ids])
        t = dict(input_ids=tokens, attention_mask=tokens.ne(0).long())
        v = encode(net,t)
        loss, values = objective(v,b)
        self.assertTrue(torch.isfinite(values).all())
        before = net.embed_tokens.weight.detach().clone()
        loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters()))
        opt.step()
        self.assertFalse(torch.equal(before,net.embed_tokens.weight))
        with tempfile.TemporaryDirectory() as tmp:
            net.save_pretrained(tmp)
            restored = AutoModel.from_pretrained(tmp).eval()
            torch.testing.assert_close(encode(net.eval(),t), encode(restored,t))

    def test_variable_gather(self):
        with tempfile.TemporaryDirectory() as tmp:
            mp.spawn(distributed_worker, args=((Path(tmp)/"store").as_uri(),), nprocs=2)

    def test_export_formats(self):
        from transformers import Qwen3Config, Qwen3Model, AutoModel
        from .train import export
        model = Qwen3Model(Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64,
                           num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2, head_dim=8))
        def consolidated(folder, name):
            folder = Path(folder)
            folder.mkdir()
            torch.save(model.state_dict(),folder/name)
            return True
        # Mimic the consolidated file only. This does not exercise ZeRO sharding.
        fake_engine = SimpleNamespace(module=model,save_16bit_model=consolidated)
        tokenizer = SimpleNamespace(save_pretrained=lambda path: None)
        args = SimpleNamespace(instruction="test",max_length=512)
        with tempfile.TemporaryDirectory() as tmp:
            for zero in [True,False]:
                target = Path(tmp)/str(zero)
                export(fake_engine if zero else model, tokenizer, target, zero, 0, args)
                self.assertEqual(json.loads((target/"retrieval.json").read_text())["pooling"],"last_token")
                restored = AutoModel.from_pretrained(target)
                torch.testing.assert_close(restored.state_dict(),model.state_dict())


class MixedPrecisionTests(unittest.TestCase):
    """Run the real training loop, AdamW and GradScaler on a tiny CPU encoder."""

    def setUp(self):
        from transformers import AutoModel, AutoTokenizer

        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict("os.environ", RANK="0", WORLD_SIZE="1", LOCAL_RANK="0"))
        self.enterContext(patch.object(train, "training_device", return_value=torch.device("cpu")))
        self.bf16 = self.enterContext(patch.object(torch.cuda, "is_bf16_supported", return_value=False))
        for name in ("reset_peak_memory_stats", "max_memory_allocated", "max_memory_reserved"):
            self.enterContext(patch.object(torch.cuda, name, return_value=0))
        self.export = self.enterContext(patch.object(train, "export"))
        self.enterContext(patch.object(train, "fingerprint", return_value="tiny"))
        corpus = {c: c for c in "abc"}
        rows = [dict(query_id=c, queries=[c], operators=[], nl_query=c, documents=list(corpus))
                for c in "wxyz"]
        self.enterContext(patch.object(train, "load_data", return_value=(rows, corpus)))
        self.calls = self.enterContext(patch.object(train, "objective", wraps=objective))

        def tokenize(texts, **kwargs):
            self.assertTrue(kwargs["add_special_tokens"])
            self.assertEqual(kwargs["max_length"], 8192)
            ids = torch.tensor([[ord(s[-1])] for s in texts])
            return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

        tokenize.pad_token_id = 0
        self.load_tokenizer = self.enterContext(patch.object(AutoTokenizer, "from_pretrained", return_value=tokenize))
        self.dtypes = []
        self.overflow = False
        test = self

        class Encoder(torch.nn.Sequential):
            def forward(self, input_ids, **kwargs):
                hidden = super().forward(input_ids)
                test.dtypes.append(hidden.dtype)
                if test.overflow and len(test.dtypes) == 2:
                    hidden.register_hook(lambda grad: torch.full_like(grad, float("inf")))
                return SimpleNamespace(last_hidden_state=hidden)

        def model(*args, **kwargs):
            net = Encoder(torch.nn.Embedding(128, 8), torch.nn.Linear(8, 8))
            net.config = SimpleNamespace(model_type="qwen3", hidden_size=1024)
            return net

        self.load_model = self.enterContext(patch.object(AutoModel, "from_pretrained", side_effect=model))

    def fit(self, name, *extra, epochs=1):
        self.dtypes.clear()
        self.calls.reset_mock()
        out = self.root/name
        argv = ["train", "--size", "0.6B", "--no-checkpointing", "--warmup", "0",
                "--groups-per-device", "1", "--accumulation", "2", "--save-state", "--output", str(out),
                "--epochs", str(epochs), *extra]
        with patch("sys.argv", argv):
            train.main()
        return torch.load(out/"state"/f"epoch-{epochs}"/"state.pt", weights_only=True)

    def test_default_run_isolated_from_existing_exports(self):
        from contextlib import chdir
        with chdir(self.root), patch("sys.argv", ["train", "--size", "0.6B", "--epochs", "1",
                                                 "--no-checkpointing"]):
            old = Path("outputs/logicol-0.6B/epoch-10/model.safetensors")
            old.parent.mkdir(parents=True)
            old.write_bytes(b"legacy")
            train.main()
            out = Path("outputs/logicol-v2/0.6B")
            run = json.loads((out/"run.json").read_text())
            self.assertEqual(run["args"]["instruction"], train.TASK)
            self.assertEqual(run["sampler"]["global_groups_per_batch"], 3)
            self.assertEqual(run["updates_per_epoch"], 1)
            self.assertEqual(json.loads((out/"metrics.jsonl").read_text())["pairs_in_update"], 6)
            self.assertEqual(self.export.call_args.args[2], out/"epoch-1")
            self.assertEqual(old.read_bytes(), b"legacy")
            with self.assertRaises(FileExistsError):
                train.main()

    def test_overflow_replays_accumulation_and_resume(self):
        flag = "--flip-false-negative-full"
        reference = self.fit("full", epochs=2)
        for loader in (self.load_tokenizer, self.load_model):
            self.assertEqual(loader.call_args.kwargs["revision"], train.qwen_defaults("0.6B")[1])
        self.assertEqual(self.load_tokenizer.call_args.kwargs["padding_side"], "left")
        self.assertTrue(all(c.kwargs["sampled_ids"] for c in self.calls.call_args_list))
        self.overflow = True
        first = self.fit("first", "--flip_false_negative_full")
        self.overflow = False
        self.assertEqual(self.dtypes, [torch.float16]*4)
        ids = [call.kwargs["sampled_ids"] for call in self.calls.call_args_list]
        self.assertTrue(all(ids))
        self.assertEqual(ids[:2], ids[2:])
        self.assertEqual(first["scaler"]["scale"], 64)
        self.assertEqual(first["signature"]["amp_dtype"], "float16")
        self.assertTrue(first["signature"]["flip_false_negative_full"])
        self.assertEqual(first["scheduler"]["last_epoch"], 1)
        metrics = (self.root/"first"/"metrics.jsonl").read_text().splitlines()
        self.assertEqual(len(metrics), 1)
        self.assertEqual(json.loads(metrics[0])["pairs_in_update"], 4)
        self.assertEqual(json.loads(metrics[0])["loss"],
                         json.loads((self.root/"full"/"metrics.jsonl").read_text().splitlines()[0])["loss"])
        resume = str(self.root/"first"/"state"/"epoch-1")
        second = self.fit("second", flag, "--resume", resume, epochs=2)
        self.assertEqual(second["scaler"]["scale"], 64)
        self.assertEqual(second["scheduler"], reference["scheduler"])
        torch.testing.assert_close(second["model"], reference["model"])
        with self.assertRaisesRegex(ValueError, "configuration differ"):
            self.fit("mismatch", "--no-flip-false-negative-full", "--resume", resume, epochs=2)
        with self.assertRaisesRegex(ValueError, "configuration differ"):
            self.fit("revision", "--revision", "other", "--resume", resume, epochs=2)
        with self.assertRaises(FileExistsError):
            self.fit("first")

    def test_bf16_legacy_checkpoint_and_zero3_guard(self):
        with self.assertRaisesRegex(RuntimeError, "native BF16"):
            self.fit("zero", "--strategy", "zero3")
        self.bf16.return_value = True
        state = self.fit("bf16", "--no_flip_false_negative_full")
        self.assertEqual(self.dtypes, [torch.bfloat16]*2)
        self.assertNotIn("flip_false_negative_full", state["signature"])
        self.assertNotIn("amp_dtype", state["signature"])
        self.assertTrue(all(c.kwargs["sampled_ids"] is None for c in self.calls.call_args_list))
        state.pop("scaler")
        state["signature"].pop("revision")
        path = self.root/"bf16"/"state"/"epoch-1"
        torch.save(state, path/"state.pt")
        self.assertEqual(self.fit("legacy", "--no-flip-false-negative-full", "--resume", str(path),
                                  epochs=2)["epoch"], 2)


if __name__=="__main__":
    unittest.main()
