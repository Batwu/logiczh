import random
import json
from types import SimpleNamespace
import tempfile
import unittest
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from .data import load_data, groups, describe, batches, Group
from .objective import inputs, encode, pool, masks, objective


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
    finally:
        dist.destroy_process_group()


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.corpus = load_data("data/logicol/hybrid")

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


if __name__=="__main__":
    unittest.main()
