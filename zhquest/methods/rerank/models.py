"""Binary logits for pointwise scoring and deterministic OrLog generation."""
from ..resources import RerankerWeights


class LoadedModel(RerankerWeights):
    def binary_scores(self, input_ids, negative, positive):
        tokens = [self.tokenizer.convert_tokens_to_ids(label) for label in (negative, positive)]
        if len(set(tokens)) != 2 or None in tokens or self.tokenizer.unk_token_id in tokens:
            raise ValueError(f"Invalid binary label tokens: {negative}, {positive}")
        return self.binary_probabilities(input_ids, tokens)

    def binary_probabilities(self, input_ids, tokens, *, position_from_mask=False):
        """Probability of the second of two next-token IDs."""
        import torch

        batch = self.tokenizer.pad({"input_ids": input_ids}, padding=True, return_tensors="pt").to(self.device)
        if position_from_mask:
            # In OrLog, each statement starts at position zero even after left padding.
            batch["position_ids"] = (batch["attention_mask"].long().cumsum(-1) - 1).clamp_min(0)
        with torch.inference_mode():
            output = self.model(**batch, use_cache=False, logits_to_keep=1).logits[:, -1, tokens]
        return output.float().softmax(dim=-1)[:, 1].tolist()

    def generate(self, prompt, *, prefill, max_new_tokens, enable_thinking, do_sample):
        import torch

        text = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False,
            add_generation_prompt=True, enable_thinking=enable_thinking,
        )
        batch = self.tokenizer(text + prefill, add_special_tokens=False, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            result = self.model.generate(**batch, do_sample=do_sample, max_new_tokens=max_new_tokens)
        return prefill + self.tokenizer.decode(result[0, batch.input_ids.shape[1]:], skip_special_tokens=True)
