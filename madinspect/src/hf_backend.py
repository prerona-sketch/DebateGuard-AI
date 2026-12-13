"""CPU/GPU Hugging Face backend with the official MAD-M2 perplexity score.

The official vLLM path stores, for every generated step, the rank-1 (highest)
token log-probability and reduces it with exp(mean(logprob)). Objective masking
keeps memories whose score is strictly above the median of that value, which
for three agents retains the lowest-perplexity memory. This backend reproduces
that score from the model's next-token distribution. It does not replace
perplexity with a lexical or heuristic confidence score.
"""

import math
import os
from typing import List, Sequence, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList, StoppingCriteria, StoppingCriteriaList


class HuggingFaceBackend:
    def __init__(self, llm_config, model_name_or_path: str, system_msg: str = None):
        self.system_msg = system_msg
        self.temperature = float(getattr(llm_config, "temperature", 1.0))
        self.top_p = float(getattr(llm_config, "top_p", 1.0))
        self.max_new_tokens = int(getattr(llm_config, "max_new_tokens", 384))
        self.batch_size = int(getattr(llm_config, "batch_size", 4))
        self.seed = getattr(llm_config, "seed", None)
        # Give each separate generation call (e.g. each debate agent) its own
        # reproducible sampling stream instead of resetting to the same seed.
        self._generation_call_index = 0
        requested = getattr(llm_config, "device", "cpu")
        if requested == "cuda" and not torch.cuda.is_available():
            requested = "cpu"
        self.device = torch.device(requested)

        n_threads = int(os.environ.get("MAD_THREADS", "8"))
        torch.set_num_threads(n_threads)
        if self.seed is not None:
            torch.manual_seed(int(self.seed))

        dtype_name = str(getattr(llm_config, "torch_dtype", "float32"))
        dtype = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[dtype_name]
        if self.device.type == "cpu" and dtype != torch.float32:
            dtype = torch.float32
        self.load_in_4bit = bool(getattr(llm_config, "load_in_4bit", False))
        if self.load_in_4bit and self.device.type != "cuda":
            raise RuntimeError("load_in_4bit requires a CUDA GPU. It is for the Colab notebook, not the CPU path.")

        print(f">>>>>> Loading Hugging Face model on {self.device} ({dtype}) ...", flush=True)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        self.eos_token_id = self.tokenizer.eos_token_id

        load_kwargs = {"trust_remote_code": True, "low_cpu_mem_usage": True}
        if self.load_in_4bit:
            from transformers import BitsAndBytesConfig
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
            load_kwargs["device_map"] = "auto"
            print(">>>>>> Loading 4-bit NF4 weights for a smaller GPU.", flush=True)
        self.model = _from_pretrained(model_name_or_path, dtype, load_kwargs)
        if not self.load_in_4bit:
            self.model.to(self.device)
        self.model.eval()
        self.input_device = next(self.model.parameters()).device
        if getattr(llm_config, "quantize_dynamic", False) and self.device.type == "cpu" and not self.load_in_4bit:
            print(">>>>>> Applying dynamic int8 quantization to Linear layers.", flush=True)
            self.model = torch.quantization.quantize_dynamic(
                self.model, {torch.nn.Linear}, dtype=torch.qint8
            )
        print(
            f">>>>>> HF ready. max_new_tokens={self.max_new_tokens} "
            f"temperature={self.temperature} top_p={self.top_p} batch_size={self.batch_size}",
            flush=True,
        )

    def generate(self, prompts: List[str]) -> Tuple[List[str], List[float], int, int]:
        texts: List[str] = []
        perplexities: List[float] = []
        total_in = 0
        total_out = 0
        step = self.batch_size
        call_index = getattr(self, "_generation_call_index", 0)
        self._generation_call_index = call_index + 1
        call_seed_offset = call_index * 100000
        for start in range(0, len(prompts), step):
            chunk = prompts[start:start + step]
            print(
                f">>>>>> HF generate {start + 1}-{start + len(chunk)}/{len(prompts)}",
                flush=True,
            )
            chunk_texts, chunk_ppl, n_in, n_out = self._generate_chunk(
                chunk, seed_offset=call_seed_offset + start
            )
            texts.extend(chunk_texts)
            perplexities.extend(chunk_ppl)
            total_in += n_in
            total_out += n_out
        return texts, perplexities, total_in, total_out

    def _chat_texts(self, prompts: List[str]) -> List[str]:
        rendered = []
        for prompt in prompts:
            message = []
            if self.system_msg is not None:
                message.append({"role": "system", "content": self.system_msg})
            message.append({"role": "user", "content": prompt})
            rendered.append(
                self.tokenizer.apply_chat_template(
                    message, tokenize=False, add_generation_prompt=True
                )
            )
        return rendered

    @torch.inference_mode()
    def _generate_chunk(self, prompts: List[str], seed_offset: int = 0):
        rendered = self._chat_texts(prompts)
        encoded = self.tokenizer(
            rendered,
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        )
        input_ids = encoded["input_ids"].to(self.input_device)
        attention_mask = encoded["attention_mask"].to(self.input_device)
        prompt_width = int(input_ids.shape[1])
        input_lengths = attention_mask.sum(dim=1).tolist()

        collector = _Top1LogprobCollector()
        stopper = _StopOnGeneratedTags(
            self.tokenizer,
            prompt_width,
            ("</answer>", "</label>"),
        )
        gen_kwargs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "max_new_tokens": self.max_new_tokens,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.eos_token_id,
            "logits_processor": LogitsProcessorList([collector]),
            "stopping_criteria": StoppingCriteriaList([stopper]),
            "return_dict_in_generate": True,
        }
        if self.seed is not None:
            torch.manual_seed(int(self.seed) + int(seed_offset))
            if self.input_device.type == "cuda":
                torch.cuda.manual_seed_all(int(self.seed) + int(seed_offset))
        if self.temperature and self.temperature > 0:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = float(self.temperature)
            gen_kwargs["top_p"] = float(self.top_p)
        else:
            gen_kwargs["do_sample"] = False

        outputs = self.model.generate(**gen_kwargs)
        sequences = outputs.sequences
        new_tokens = sequences[:, prompt_width:]
        if len(collector.steps) != int(new_tokens.shape[1]):
            print(
                f">>>>>> rank-1 logprob steps {len(collector.steps)} "
                f"!= generated tokens {int(new_tokens.shape[1])}",
                flush=True,
            )
        texts = []
        perplexities = []
        total_out = 0
        for row in range(new_tokens.shape[0]):
            token_ids = [int(token) for token in new_tokens[row].tolist()]
            logprobs = [float(step[row]) for step in collector.steps]
            text, perplexity, kept = truncate_at_stop(
                token_ids,
                logprobs,
                self.eos_token_id,
                lambda ids: self.tokenizer.decode(ids, skip_special_tokens=True),
            )
            texts.append(text)
            perplexities.append(perplexity)
            total_out += kept
        return texts, perplexities, int(sum(input_lengths)), total_out


def _from_pretrained(model_name_or_path, dtype, load_kwargs):
    """transformers 5 uses dtype; transformers 4 uses torch_dtype."""
    try:
        return AutoModelForCausalLM.from_pretrained(model_name_or_path, dtype=dtype, **load_kwargs)
    except TypeError:
        return AutoModelForCausalLM.from_pretrained(model_name_or_path, torch_dtype=dtype, **load_kwargs)


class _Top1LogprobCollector(LogitsProcessor):
    """Rank-1 log-probability of the pre-sampling distribution, matching vLLM logprobs=1."""

    def __init__(self):
        self.steps = []

    def __call__(self, input_ids, scores):
        top1 = torch.log_softmax(scores.float(), dim=-1).max(dim=-1).values
        self.steps.append(top1.detach().to("cpu"))
        return scores


class _StopOnGeneratedTags(StoppingCriteria):
    """Stop a row when its newly generated text contains a closing tag.

    The chat prompt itself contains the tag as a format example, so the prompt
    tokens are not inspected.
    """

    def __init__(self, tokenizer, prompt_len: int, stops: Sequence[str]):
        self.tokenizer = tokenizer
        self.prompt_len = prompt_len
        self.stops = tuple(stops)

    def __call__(self, input_ids, scores, **kwargs):
        generated = input_ids[:, self.prompt_len:]
        if generated.shape[1] == 0:
            return torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        texts = self.tokenizer.batch_decode(generated, skip_special_tokens=True)
        flags = [any(stop in text for stop in self.stops) for text in texts]
        return torch.tensor(flags, dtype=torch.bool, device=input_ids.device)


def truncate_at_stop(token_ids, logprobs, eos_token_id, decode) -> Tuple[str, float, int]:
    """Keep tokens through the first EOS or closing tag, then score that span."""
    kept_ids = []
    kept_lp = []
    usable = min(len(token_ids), len(logprobs))
    for index in range(usable):
        token = int(token_ids[index])
        kept_ids.append(token)
        kept_lp.append(float(logprobs[index]))
        if eos_token_id is not None and token == int(eos_token_id):
            break
        if "</answer>" in decode(kept_ids) or "</label>" in decode(kept_ids):
            break
    text = decode(kept_ids) if kept_ids else ""
    return text, _official_perplexity(kept_lp), len(kept_ids)


def _official_perplexity(logprobs: List[float]) -> float:
    """Match LanguageModel._answer_process: exp(mean rank-1 log-prob)."""
    valid = [p for p in logprobs if p is not None and p != float("-inf")]
    if not valid:
        return float("inf")
    return math.exp(sum(valid) / len(valid))


def _nucleus(probs: torch.Tensor, top_p: float) -> torch.Tensor:
    sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
    cumulative = torch.cumsum(sorted_probs, dim=-1)
    remove = cumulative - sorted_probs > top_p
    sorted_probs = sorted_probs.masked_fill(remove, 0.0)
    denom = sorted_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    sorted_probs = sorted_probs / denom
    filtered = torch.zeros_like(probs)
    filtered.scatter_(1, sorted_idx, sorted_probs)
    return filtered
