"""Text-only ZhQuest rerankers using fixed Hugging Face revisions."""
import json

from run_experiment import atomic_json, digest, resolve_model


INSTRUCTION = "检索满足查询所列条件的中文电影或图书条目。"
QWEN_PREFIX = ('<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and '
               'the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n')
QWEN_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
MODEL_IDS = {
    "bge-reranker-v2-m3": "BAAI/bge-reranker-v2-m3",
    "qwen3-reranker-4b": "Qwen/Qwen3-Reranker-4B",
    "qwen2.5-instruct-32b": "Qwen/Qwen2.5-32B-Instruct",
    "qwen2.5-instruct-7b": "Qwen/Qwen2.5-7B-Instruct",
    "bge-large": "BAAI/bge-large-zh-v1.5",
}
LENGTHS = {"bge-reranker-v2-m3": 8192, "qwen3-reranker-4b": 8192}


class LoadedModel:
    def __init__(self, key, kind, device, offline):
        import torch
        from transformers import AutoModel, AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

        path, self.lock = resolve_model(key, {"model_id": MODEL_IDS[key], "extra_files": ["vocab.json"]}, offline)
        cls = {"causal": AutoModelForCausalLM, "classifier": AutoModelForSequenceClassification,
               "encoder": AutoModel}[kind]
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.tokenizer.padding_side = "left" if kind == "causal" else "right"
        self.model = cls.from_pretrained(path, local_files_only=True,
                                         torch_dtype=torch.float16 if device != "cpu" else torch.float32).to(device).eval()

    def binary_scores(self, input_ids, negative, positive):
        import torch

        tokens = [self.tokenizer.convert_tokens_to_ids(label) for label in (negative, positive)]
        if len(set(tokens)) != 2 or None in tokens or self.tokenizer.unk_token_id in tokens:
            raise ValueError(f"Invalid binary label tokens: {negative}, {positive}")
        batch = self.tokenizer.pad({"input_ids": input_ids}, padding=True, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            output = self.model(**batch, use_cache=False, logits_to_keep=1).logits[:, -1, tokens]
        return output.float().softmax(dim=-1)[:, 1].tolist()

    def generate(self, prompt, max_input=2048, max_new=512):
        import torch

        payload = self.tokenizer.encode(prompt, add_special_tokens=False, truncation=True, max_length=max_input - 32)
        prompt = self.tokenizer.decode(payload)
        text = self.tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                                  tokenize=False, add_generation_prompt=True)
        batch = self.tokenizer(text, add_special_tokens=False, return_tensors="pt").to(self.device)
        if batch.input_ids.shape[1] > max_input:
            raise ValueError("Chat template exceeds parser context budget")
        with torch.inference_mode():
            result = self.model.generate(**batch, do_sample=False, max_new_tokens=max_new)
        return self.tokenizer.decode(result[0, batch.input_ids.shape[1]:], skip_special_tokens=True).strip()


class PointwiseReranker:
    def __init__(self, method, device, offline, batch_size):
        self.method = method
        self.batch_size = batch_size
        self.max_length = LENGTHS[method]
        self.loaded = LoadedModel(method, "classifier" if method.startswith("bge-") else "causal", device, offline)
        self.info = {"model": self.loaded.lock, "max_length": self.max_length}

    def score(self, query, documents):
        import torch

        tok = self.loaded.tokenizer
        scores = []
        for start in range(0, len(documents), self.batch_size):
            texts = [doc["title"] + "\n" + doc["text"] for doc in documents[start:start + self.batch_size]]
            if self.method.startswith("bge-"):
                inputs = tok([query] * len(texts), texts, padding=True, truncation=True,
                             max_length=self.max_length, return_tensors="pt").to(self.loaded.device)
                with torch.inference_mode():
                    scores.extend(self.loaded.model(**inputs).logits.float().flatten().tolist())
            else:
                prefix = tok.encode(QWEN_PREFIX, add_special_tokens=False)
                suffix = tok.encode(QWEN_SUFFIX, add_special_tokens=False)
                pairs = [f"<Instruct>: {INSTRUCTION}\n<Query>: {query}\n<Document>: {text}" for text in texts]
                ids = tok(pairs, add_special_tokens=False, truncation=True, return_attention_mask=False,
                          max_length=self.max_length - len(prefix) - len(suffix))["input_ids"]
                scores.extend(self.loaded.binary_scores([prefix + row + suffix for row in ids], "no", "yes"))
        return scores, {}


def cached_generation(folder, loaded, prompt):
    key = digest({"model": loaded.lock, "prompt": prompt})
    path = folder / (key + ".json")
    if path.is_file():
        return json.loads(path.read_text())["text"]
    result = loaded.generate(prompt)
    atomic_json(path, {"text": result})
    return result
