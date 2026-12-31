import logging

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

logger = logging.getLogger(__name__)


class PolicyGenerator:
    def __init__(self, model_name: str = "Qwen/Qwen2.5-1.5B-Instruct"):
        self.device = self._get_device()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=(
                torch.float32
                if self.device == "cpu"
                else torch.float16
            ),
        ).to(self.device)

        self.model.eval()

        @staticmethod
        def _get_device() -> str:
            if torch.cuda.is_available():
                return "cuda"
            elif torch.backends.mps.is_available():
                return "mps"
            else:
                return "cpu"


        @torch.inference_mode()
        def generate_policy(self, prompt: str, num_responses: int = 4, max_new_tokens: int = 512, temperature: float = 0.7, top_p: float = 0.95) -> list[str]:
            messages = [
                {"role": "user",
                 "content": prompt},
            ]

            text = self.tokenizer.apply_chat_format(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

            input = self.tokenizer(
                text,
                return_tensors="pt",
                add_special_tokens=False,
            ).to(self.device)

            outputs = self.model.generate(
                **intput,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=True,
                num_return_sequences=num_responses,
                pad_token_id=self.tokenizer.eos_token_id,
            )               

            prompt_length = input["input_ids"].shape[1]

            completions = outputs[:, prompt_length:]

            responses = self.tokenizer.batch_decode(
                completions,
                skip_special_tokens=True,
            )

            return responses


