import unittest
from unittest.mock import patch

import torch

from run_search_r1 import ROOT, UPSTREAM_REVISION, SearchR1, load_upstream, rollout


class ScriptedAgent:
    def __init__(self, responses, upstream):
        self.responses = iter(responses)
        self.upstream = upstream
        self.prompts = []

    def prompt(self, question):
        return self.upstream["prompt"](question)

    def generate(self, prompt):
        self.prompts.append(prompt)
        return next(self.responses), 1

    def observe(self, rows):
        return self.upstream["curr_search_template"].format(
            output_text="", search_results=self.upstream["_passages2string"](rows),
        ), 1


class SearchR1RolloutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = ROOT / "external" / f"Search-R1-{UPSTREAM_REVISION}" / "infer.py"
        if not source.is_file():
            raise unittest.SkipTest("Check out the pinned Search-R1 source as described in REPRODUCE.md")
        cls.upstream = load_upstream(source)

    def setUp(self):
        self.calls = []

    def retrieve(self, queries, topk):
        self.calls.append((queries, topk))
        ids = [f"Q{i}" for i in range(len(self.calls), len(self.calls) + topk)]
        return {"result": [[
            {"document": {"id": doc, "contents": f"{doc}\n证据"}, "score": 1.0} for doc in ids
        ]]}

    def test_four_searches_end_the_rollout_without_an_extra_generation(self):
        agent = ScriptedAgent([f"<search>子查询{i}</search>" for i in range(1, 5)], self.upstream)
        record = rollout(agent, "原始查询", self.retrieve)
        self.assertEqual(len(agent.prompts), 4)
        self.assertIn("<information>Doc 1(Title: Q1) 证据", agent.prompts[1])
        self.assertEqual(self.calls, [([f"子查询{i}"], 3) for i in range(1, 5)])
        self.assertEqual(record["ranking"], ["Q1", "Q2", "Q3", "Q4", "Q5", "Q6"])
        self.assertEqual(record["stop"], "action_budget")

    def test_invalid_consumes_budget_and_never_replays_previous_search(self):
        agent = ScriptedAgent([
            "<search>检索</search>", "<think>未给出动作</think>",
            "<search> </search>", "<answer>完成</answer><search>忽略</search>",
        ], self.upstream)
        record = rollout(agent, "原始查询", self.retrieve)
        self.assertEqual(self.calls, [(["检索"], 3)])
        self.assertEqual([x["type"] for x in record["actions"]], ["search", "invalid", "invalid", "answer"])
        self.assertEqual(record["stop"], "answer")

    def test_immediate_answer_yields_an_empty_ranking(self):
        agent = ScriptedAgent(["<answer>完成</answer>"], self.upstream)
        record = rollout(agent, "原始查询", self.retrieve)
        self.assertEqual(self.calls, [])
        self.assertEqual(record["ranking"], [])

    def test_official_stopper_operates_with_extracted_dependencies(self):
        class Tokenizer:
            def encode(self, text, add_special_tokens=False):
                return list(map(ord, text))

        stop = self.upstream["StopOnSequence"](["</search>", "</answer>"], Tokenizer())
        self.assertTrue(stop(torch.tensor([list(map(ord, "<search>词</search>"))]), None))
        self.assertFalse(stop(torch.tensor([list(map(ord, "<search>词"))]), None))


class SearchR1GeneratorTests(unittest.TestCase):
    def test_generator_casts_the_same_checkpoint_to_the_selected_precision(self):
        with patch("transformers.AutoTokenizer.from_pretrained"), patch(
            "transformers.AutoModelForCausalLM.from_pretrained",
        ) as loader:
            SearchR1({}, "ppo-checkpoint", "cuda")
            SearchR1({}, "ppo-checkpoint", "cuda", generator_dtype="float16")
        self.assertEqual([call.args for call in loader.call_args_list],
                         [("ppo-checkpoint",), ("ppo-checkpoint",)])
        self.assertEqual([call.kwargs for call in loader.call_args_list], [
            {"local_files_only": True, "torch_dtype": torch.bfloat16},
            {"local_files_only": True, "torch_dtype": torch.float16},
        ])


if __name__ == "__main__":
    unittest.main()
