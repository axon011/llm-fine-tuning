"""The real model: Qwen2-0.5B-Instruct plus the LoRA adapter. Imports torch only when constructed."""

import os

BASE_MODEL = "Qwen/Qwen2-0.5B-Instruct"
ADAPTER_ENV = "JDX_ADAPTER_PATH"  # a local folder or a Hugging Face Hub repo id


class HFExtractor:
    """Loads the adapter named by JDX_ADAPTER_PATH.

    With a CUDA GPU the base model is loaded in 4-bit NF4 like in training. Without one (the Docker
    image) it is loaded in float32 on the CPU, because bitsandbytes 4-bit needs a GPU. That is a
    small mismatch with training: the adapter learned on quantised weights.
    """

    # shortcut: one request at a time, no batching and no queue. upgrade: if more than ~1 request/s
    # is expected, put the model behind a worker pool or move to vLLM/TGI with continuous batching.
    def __init__(self, adapter: str | None = None, max_new_tokens: int = 640):
        self.adapter = adapter or os.environ.get(ADAPTER_ENV)
        if not self.adapter:
            raise RuntimeError(f"Set {ADAPTER_ENV} to the adapter folder or Hub repo id")
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.max_new_tokens = max_new_tokens
        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
        if torch.cuda.is_available():
            bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                     bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float32)
            base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, quantization_config=bnb,
                                                        device_map={"": 0})
        else:
            base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.float32)
        self.model = PeftModel.from_pretrained(base, self.adapter).eval()

    def generate(self, jd_text: str, *, retry: bool = False) -> str:
        from jdx.prompts import build_messages

        text = self.tokenizer.apply_chat_template(
            build_messages(jd_text), tokenize=False, add_generation_prompt=True)
        enc = self.tokenizer(text, return_tensors="pt").to(self.model.device)
        kwargs = {"do_sample": True, "temperature": 0.3, "top_p": 0.95} if retry else {"do_sample": False}
        with self._torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=self.max_new_tokens,
                                      pad_token_id=self.tokenizer.pad_token_id, **kwargs)
        return self.tokenizer.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
