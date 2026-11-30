#!/usr/bin/env python3
"""Evaluate the official Search-R1 7B PPO checkpoint on ZhQuest v3."""
from __future__ import annotations

import argparse
import ast
import fcntl
import hashlib
import json
import logging
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from run_experiment import (
    DEFAULT_CONFIG, ROOT, atomic_json, choose_device, digest, file_sha, metrics_for_ranking,
    prepare_dataset, write_csv,
)
from search_r1_retrieval import ZhQuestRetriever

UPSTREAM_REVISION = "598e61bd1d36895726d28a8d06b3a15bed19f5d3"
UPSTREAM_INFER_SHA256 = "21e5931f0a8271ee54fb5ff7906860f261cafedb842b847bba089a708709a942"
MODEL_ID = "PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-7b-em-ppo"
MODEL_REVISION = "713cbe32f48a45a855da9cd09a0d980c2e3166e6"
TOP_K, MAX_ACTIONS = 3, 4
OBSERVATION_TOKENS, CONTEXT_TOKENS, ACTION_TOKENS = 500, 8192, 1024
PRIMARY_METRICS = ("ndcg_at_10", "recall_at_10", "mrr_at_10")
LOG = logging.getLogger("search-r1")


def load_upstream(source_path):
    """Load the reusable pieces of the official demo without its top-level example."""
    import torch
    import transformers

    if file_sha(source_path) != UPSTREAM_INFER_SHA256:
        raise ValueError(f"Expected infer.py from Search-R1 commit {UPSTREAM_REVISION}")
    tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
    assignments = {
        node.targets[0].id: node for node in tree.body
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
    }
    definitions = {
        node.name: node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))
    }
    format_passages = next(
        node for node in definitions["search"].body
        if isinstance(node, ast.FunctionDef) and node.name == "_passages2string"
    )
    nodes = [
        assignments[name] for name in ("curr_eos", "curr_search_template", "target_sequences")
    ] + [definitions["StopOnSequence"], definitions["get_query"], format_passages]
    namespace = {"torch": torch, "transformers": transformers}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source_path), "exec"), namespace)
    prompt = compile(ast.Expression(assignments["prompt"].value), str(source_path), "eval")
    namespace["prompt"] = lambda question: eval(prompt, {"question": question})
    return namespace


class SearchR1:
    def __init__(self, upstream, model_path, device, generator_dtype="bfloat16"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.upstream = upstream
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, local_files_only=True, torch_dtype=getattr(torch, generator_dtype),
        ).to(device).eval()

    def prompt(self, question):
        if not question.endswith(("?", "？")):
            # The official demo appends a question mark before rendering the prompt.
            question += "?"
        prompt = self.upstream["prompt"](question)
        if self.tokenizer.chat_template:
            prompt = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=False,
            )
        return prompt

    def generate(self, prompt):
        import torch
        from transformers import StoppingCriteriaList

        inputs = self.tokenizer.encode(prompt, return_tensors="pt").to(self.device)
        length = inputs.shape[1]
        budget = min(ACTION_TOKENS, CONTEXT_TOKENS - length)
        if budget <= 0:
            raise ValueError("Search-R1 prompt reached the context limit")
        stops = self.upstream["target_sequences"] + [
            "</answer>", " </answer>", "</answer>\n",
        ]
        stopping = StoppingCriteriaList([self.upstream["StopOnSequence"](stops, self.tokenizer)])
        with torch.inference_mode():
            output = self.model.generate(
                inputs, attention_mask=torch.ones_like(inputs), max_new_tokens=budget,
                stopping_criteria=stopping, pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.upstream["curr_eos"], do_sample=False,
            )
        generated = output[0, length:]
        return self.tokenizer.decode(generated, skip_special_tokens=True), int(generated.numel())

    def observe(self, retrieved):
        def tokenize(text):
            return self.tokenizer.encode(text, add_special_tokens=False)

        passages = []
        for row in retrieved:
            title, _, body = row["document"]["contents"].partition("\n")
            passages.append((tokenize(title), tokenize(body)))
        limit = OBSERVATION_TOKENS // TOP_K
        while True:
            shortened = []
            for title_ids, body_ids in passages:
                title = self.tokenizer.decode(title_ids[:limit])
                snippet = self.tokenizer.decode(body_ids[:max(0, limit - len(title_ids))])
                shortened.append({"document": {"contents": title + "\n" + snippet}})
            observation = self.upstream["curr_search_template"].format(
                output_text="", search_results=self.upstream["_passages2string"](shortened),
            )
            length = len(tokenize(observation))
            if length <= OBSERVATION_TOKENS:
                return observation, length
            limit -= max(1, (length - OBSERVATION_TOKENS + TOP_K - 1) // TOP_K)


def rollout(agent, question, retrieve):
    prompt = agent.prompt(question)
    ranking = {}
    actions = []
    stop = "action_budget"
    for _ in range(MAX_ACTIONS):
        text, token_count = agent.generate(prompt)
        closing = re.search(r"</(?:search|answer)>", text)
        if closing:
            text = text[:closing.end()]
        action = {"generated_text": text, "generated_tokens": token_count}
        actions.append(action)
        if closing and closing[0] == "</answer>" and "<answer>" in text:
            action["type"] = "answer"
            stop = "answer"
            break
        query = agent.upstream["get_query"](text) if closing and closing[0] == "</search>" else None
        if not query or not query.strip():
            action["type"] = "invalid"
            prompt += text + "\nMy action is not correct. Let me rethink.\n"
            continue
        query = query.strip()
        retrieved = retrieve([query], TOP_K)["result"][0]
        hits = [{"corpus_id": row["document"]["id"], "score": row["score"]} for row in retrieved]
        for hit in hits:
            ranking.setdefault(hit["corpus_id"], None)
        observation, observation_tokens = agent.observe(retrieved)
        action.update(type="search", query=query, hits=hits, observation=observation,
                      observation_tokens=observation_tokens)
        prompt += text + observation
    return {"ranking": list(ranking), "actions": actions, "stop": stop}


def select_queries(queries, metadata, per_template, seed):
    if per_template is None:
        return queries
    rng = random.Random(seed)
    groups = defaultdict(list)
    for row in queries:
        groups[metadata[row["id"]]["template_id"]].append(row)
    chosen = [
        row for group in sorted(groups)
        for row in rng.sample(groups[group], min(per_template, len(groups[group])))
    ]
    return sorted(chosen, key=lambda row: row["id"])


def write_results(folder, records, gold, metadata):
    per_query = []
    rankings = []
    for record in records:
        query_id = record["query_id"]
        meta = metadata[query_id]
        row = {
            "query_id": query_id, "template_id": meta["template_id"], "domain": meta["domain"],
            "gold_depends_on_inferred_false": meta["gold_depends_on_inferred_false"],
            "gold_count": len(gold[query_id]), "stop": record["stop"],
            "actions": len(record["actions"]), "searches": sum(a["type"] == "search" for a in record["actions"]),
            "documents": len(record["ranking"]), "elapsed_seconds": record["elapsed_seconds"],
        }
        for kind, ranking in (("search_r1", record["ranking"]), ("base", record["base_ranking"])):
            scores = metrics_for_ranking(ranking, gold[query_id])
            row.update({f"{kind}_{metric}": scores[metric] for metric in PRIMARY_METRICS})
            for rank, corpus_id in enumerate(ranking, 1):
                rankings.append({"run": kind, "query_id": query_id, "corpus_id": corpus_id, "rank": rank})
        per_query.append(row)
    groups = defaultdict(list)
    for row in per_query:
        for label in ("overall", row["template_id"], row["domain"],
                      f"inferred_false={row['gold_depends_on_inferred_false']}"):
            groups[label].append(row)
    summary = []
    for label, rows in groups.items():
        metrics = {
            f"{kind}_{metric}": sum(row[f"{kind}_{metric}"] for row in rows) / len(rows)
            for kind in ("search_r1", "base") for metric in PRIMARY_METRICS
        }
        summary.append({"group": label, "query_count": len(rows), **metrics,
                        "average_searches": sum(row["searches"] for row in rows) / len(rows),
                        "empty_rankings": sum(row["documents"] == 0 for row in rows),
                        "budget_exhausted": sum(row["stop"] == "action_budget" for row in rows)})
    write_csv(folder / "per_query.csv", per_query)
    write_csv(folder / "summary.csv", summary)
    schema = pa.schema([("run", pa.string()), ("query_id", pa.string()),
                        ("corpus_id", pa.string()), ("rank", pa.int32())])
    temporary = folder / "ranking.parquet.partial"
    pq.write_table(pa.Table.from_pylist(rankings, schema), temporary, compression="zstd")
    temporary.replace(folder / "ranking.parquet")
    return summary[0]


def check_retriever(retriever, system, config, queries):
    sample = queries[:5]
    query_texts = [query["text"] for query in sample]
    novel = "中国原创电影，核对上映年份和演员，排除动画作品"
    rows = retriever.retrieve(query_texts + [novel], TOP_K)["result"]
    qids = [[hit["document"]["id"] for hit in row] for row in rows]
    if any(len(ids) != TOP_K or len(set(ids)) != TOP_K for ids in qids):
        raise ValueError(f"{system}: expected three distinct documents per live query")
    path = ROOT / config["output_dir"] / system / "ranking.parquet"
    if path.is_file():
        expected = defaultdict(list)
        table = pq.read_table(path, columns=["query_id", "rank", "corpus_id"], filters=[
            ("query_id", "in", [q["id"] for q in sample]), ("rank", "<=", TOP_K),
        ])
        for row in table.to_pylist():
            expected[row["query_id"]].append((row["rank"], row["corpus_id"]))
        matches = sum(ids == [doc for _, doc in sorted(expected[query["id"]])]
                      for query, ids in zip(sample, qids))
        LOG.info("%s: existing Base top-3 matches %s/%s; novel query -> %s",
                 system, matches, len(sample), qids[-1])
    else:
        LOG.info("%s: live queries valid; novel query -> %s", system, qids[-1])


def run_system(folder, agent, retriever, queries, gold, metadata, settings):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = folder / "config.json"
        combined = {**settings, "retriever": retriever.info}
        if manifest.is_file() and json.loads(manifest.read_text()) != combined:
            raise ValueError(f"Run settings differ from {manifest}; choose a new output directory")
        atomic_json(manifest, combined)
        records = []
        for index, query in enumerate(queries, 1):
            query_id = query["id"]
            path = folder / "traces" / (hashlib.sha256(query_id.encode()).hexdigest() + ".json")
            if path.is_file():
                record = json.loads(path.read_text())
            else:
                base = retriever.retrieve([query["text"]], 10)["result"][0]
                start = time.perf_counter()
                record = rollout(agent, query["text"], retriever.retrieve)
                record.update(query_id=query_id, query_text=query["text"],
                              elapsed_seconds=time.perf_counter() - start,
                              base_ranking=[hit["document"]["id"] for hit in base])
                atomic_json(path, record)
            records.append(record)
            if index == 1 or index % 10 == 0 or index == len(queries):
                LOG.info("%s: %s/%s queries", retriever.info["backend"], index, len(queries))
        summary = write_results(folder, records, gold, metadata)
        atomic_json(folder / "metrics.json", {"summary": summary,
                    "stop_counts": dict(Counter(r["stop"] for r in records))})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--systems", nargs="+")
    parser.add_argument("--device", default="auto", help="auto, cpu, mps, cuda, or cuda:N")
    parser.add_argument("--generator-dtype", choices=("bfloat16", "float16"), default="bfloat16",
                        help="Precision for the full Search-R1 PPO generator weights")
    parser.add_argument("--retriever-device", help="Override device for dense retrieval")
    parser.add_argument("--upstream", type=Path, default=ROOT / "external" / f"Search-R1-{UPSTREAM_REVISION}")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--per-template", type=int)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--check-retrievers", action="store_true", help="Check real Base retrieval without loading Search-R1")
    args = parser.parse_args()
    if args.per_template is not None and args.per_template < 1:
        parser.error("--per-template must be positive")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = json.loads((ROOT / args.config).read_text())
    systems = list(dict.fromkeys(args.systems or config["systems"]))
    if set(systems) - set(config["systems"]):
        parser.error(f"--systems must be chosen from {', '.join(config['systems'])}")
    for option in (args.device, args.retriever_device or args.device):
        if not re.fullmatch(r"auto|cpu|mps|cuda(?::\d+)?", option):
            parser.error(f"Invalid device: {option}")
    device = choose_device(args.device)
    retriever_device = choose_device(args.retriever_device or args.device)
    if device.startswith("cuda") or retriever_device.startswith("cuda"):
        import torch

        for option in (device, retriever_device):
            if option.startswith("cuda"):
                index = torch.device(option).index or 0
                if index >= torch.cuda.device_count():
                    parser.error(f"CUDA device is unavailable: {option}")
    suffix = f"-smoke-{args.per_template}-per-template" if args.per_template else ""
    precision_suffix = "-fp16" if args.generator_dtype == "float16" else ""
    output = args.output_dir or ROOT / "results" / f"zhquest-v3-search-r1-v1{precision_suffix}{suffix}"
    corpus, canonical, gold, metadata, dataset = prepare_dataset(config)
    queries = select_queries(canonical, metadata, args.per_template, config["seed"])
    cache_dir = ROOT / ".cache" / "search-r1" / "embeddings"
    cache_dir.mkdir(parents=True, exist_ok=True)
    if not args.check_retrievers:
        from huggingface_hub import snapshot_download

        source_path = args.upstream / "infer.py"
        if not source_path.is_file():
            raise FileNotFoundError(f"Expected the official Search-R1 source at {source_path}")
        upstream = load_upstream(source_path)
        model_path = Path(snapshot_download(
            MODEL_ID, revision=MODEL_REVISION, local_files_only=args.offline, max_workers=2,
            allow_patterns=["*.json", "*.safetensors", "merges.txt"],
        ))
        index_path = model_path / "model.safetensors.index.json"
        checkpoint_files = {f"model-{i:05d}-of-00007.safetensors" for i in range(1, 8)}
        missing = [name for name in sorted(checkpoint_files) if not (model_path / name).is_file()]
        if missing or not index_path.is_file():
            raise FileNotFoundError(f"The pinned 7B PPO snapshot is incomplete at {model_path}; "
                                    "download the full official revision and rerun")
        settings = {
            "dataset_archive_sha256": dataset["archive_sha256"], "base_config_sha256": digest(config),
            "query_ids": [query["id"] for query in queries], "upstream_revision": UPSTREAM_REVISION,
            "upstream_infer_sha256": UPSTREAM_INFER_SHA256,
            "model_id": MODEL_ID, "model_revision": MODEL_REVISION, "device": device,
            "dtype": args.generator_dtype, "top_k": TOP_K, "max_actions": MAX_ACTIONS,
            "action_tokens": ACTION_TOKENS, "context_tokens": CONTEXT_TOKENS,
            "observation_tokens": OBSERVATION_TOKENS, "decoding": "greedy",
            "ranking": "first appearance, stable deduplication",
            "adapter_sha256": [file_sha(Path(__file__)), file_sha(Path(__file__).with_name("search_r1_retrieval.py"))],
        }
        LOG.info("Loading official Search-R1 %s on %s with %s", MODEL_REVISION, device, args.generator_dtype)
        agent = SearchR1(upstream, model_path, device, generator_dtype=args.generator_dtype)
    canonical_texts = [query["text"] for query in canonical]
    for system in systems:
        LOG.info("Preparing %s", system)
        retriever = ZhQuestRetriever(corpus, canonical_texts, system, config,
                                     retriever_device, cache_dir, args.offline)
        if args.check_retrievers:
            check_retriever(retriever, system, config, canonical)
        else:
            run_system(output / system, agent, retriever, queries, gold, metadata, settings)
        del retriever


if __name__ == "__main__":
    main()
