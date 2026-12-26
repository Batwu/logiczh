"""Shared binary logits and deterministic generation on locked model weights."""
from ..resources import RerankerWeights


class LoadedModel(RerankerWeights):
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


def load_parser(device, offline):
    return LoadedModel("qwen2.5-instruct-32b", "causal", device, offline)
