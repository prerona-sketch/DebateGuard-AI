import math
import torch
from src.config_utils import LLMConfig
from src.model_utils import TokenUsageTracker
from typing import List, Callable
from src.utils import extract_answers, extract_answers_with_box


class LanguageModel:
    """LLM class for the LLM model.

    backend=vllm keeps the authors' CUDA path.
    backend=hf runs the same chat template, sampling hyperparameters, and
    rank-1 log-probability perplexity on Hugging Face (CPU or GPU).
    """
    def __init__(self, llm_config: LLMConfig, extract_fn:Callable=None, system_msg:str=None):
        self.llm_config = llm_config
        self.system_msg = system_msg
        self.token_usage_tracker = TokenUsageTracker()
        self.extract_fn = extract_fn
        self.backend = getattr(llm_config, "backend", "vllm") or "vllm"

        if self.llm_config.model_path is not None and self.llm_config.model_path != "None":
            self.llm_name_path = self.llm_config.model_path
        else:
            self.llm_name_path = self.llm_config.model

        print(f">>>>>> LLM name path: {self.llm_name_path}")
        print(f">>>>>> Backend: {self.backend}")

        if self.backend == "hf":
            from src.hf_backend import HuggingFaceBackend
            self.hf = HuggingFaceBackend(llm_config, self.llm_name_path, system_msg=system_msg)
            self.llm = None
        elif self.backend == "vllm":
            self.hf = None
            self._init_vllm()
        else:
            raise ValueError(f"Unknown backend: {self.backend}")

    def _init_vllm(self):
        try:
            from vllm import LLM
        except ImportError as exc:
            raise ImportError(
                "vLLM is not installed. Use --model_name qwen2.5-0.5b to run the "
                "Hugging Face backend, or install vLLM in a CUDA environment to "
                "use the original GPU path."
            ) from exc

        self.llm = LLM(
            model=self.llm_name_path,
            tensor_parallel_size=getattr(self.llm_config, "tensor_parallel_size", 1),
            dtype=torch.bfloat16,
            max_model_len=getattr(self.llm_config, "max_token_length", 24064),
            gpu_memory_utilization=0.85,
        )

    def __call__(self, prompts:List[str], answer_process:bool=True):
        if self.backend == "hf":
            return self._call_hf(prompts, answer_process)
        return self._call_vllm(prompts, answer_process)

    def _call_hf(self, prompts:List[str], answer_process:bool=True):
        texts, perplexity_list, total_input_tokens, total_output_tokens = self.hf.generate(prompts)
        results_list = []
        for response in texts:
            if answer_process:
                results_list.append(self._parse_response(response))
            else:
                results_list.append(response)

        results = {
            "prompts": prompts,
            "results": results_list,
            "perplexities": perplexity_list,
            "original_logprobs": None,
            "cur_batch_input_tokens": total_input_tokens,
            "cur_batch_output_tokens": total_output_tokens,
        }
        self.token_usage_tracker.update_usage(self.llm_config.model, total_input_tokens, total_output_tokens)
        print(f">>>>>> Token usage in this batch: Input tokens: {total_input_tokens}, Output tokens: {total_output_tokens}, Total tokens: {total_input_tokens + total_output_tokens}")
        return results

    def _parse_response(self, response:str):
        try:
            return self.extract_fn(text=response)
        except ValueError:
            try:
                answer = extract_answers_with_box(response)
                return {"think": response, "answer": answer}
            except Exception:
                print(">>>>>> Error: Fail to parse answers.")
                return {"think": response, "answer": ""}

    def _call_vllm(self, prompts:List[str], answer_process:bool=True):
        from vllm import SamplingParams

        batch_message = []
        for prompt in prompts:
            message = []
            if self.system_msg is not None:
                message.append({
                    "role": "system",
                    "content": self.system_msg
                })
            message.append({
                "role": "user",
                "content": prompt
            })
            batch_message.append(message)

        tokenized_batch_message = self.llm.get_tokenizer().apply_chat_template(batch_message, tokenize=False, add_generation_prompt=True)

        outputs = self.llm.generate(
            tokenized_batch_message,
            sampling_params=SamplingParams(
                temperature=getattr(self.llm_config, "temperature", 1),
                top_p=getattr(self.llm_config, "top_p", 1),
                max_tokens=getattr(self.llm_config, "max_new_tokens", getattr(self.llm_config, "max_tokens", 24064)),
                stop_token_ids=[self.llm.get_tokenizer().eos_token_id],
                logprobs=1
            )
        )

        results_tuple = self._answer_process(outputs, answer_process)
        results_list, perplexity_list, original_logprobs, total_input_tokens, total_output_tokens = results_tuple

        results = {
            "prompts": prompts,
            "results": results_list,
            "perplexities": perplexity_list,
            "original_logprobs": original_logprobs,
            "cur_batch_input_tokens": total_input_tokens,
            "cur_batch_output_tokens": total_output_tokens
        }

        self.token_usage_tracker.update_usage(self.llm_config.model, total_input_tokens, total_output_tokens)

        print(f">>>>>> Token usage in this batch: Input tokens: {total_input_tokens}, Output tokens: {total_output_tokens}, Total tokens: {total_input_tokens + total_output_tokens}")
        return results

    def _answer_process(self, outputs:List[str], answer_process:bool=True):
        results_list = []
        perplexity_list = []
        original_logprobs = []

        total_input_tokens = 0
        total_output_tokens = 0

        for output in outputs:
            response = output.outputs[0].text
            if answer_process:
                results_list.append(self._parse_response(response))
            else:
                results_list.append(response)

            total_input_tokens += len(output.prompt_token_ids)
            total_output_tokens += len(output.outputs[0].token_ids)

            # Rank-1 log-probability at each step (vLLM logprobs=1).
            logprobs = []
            token_logprobs = output.outputs[0].logprobs
            for tk_logprob in token_logprobs:
                for key, value in tk_logprob.items():
                    if value.rank == 1:
                        logprobs.append(value.logprob)
                        break

            original_logprobs.append(logprobs)

            if logprobs:
                valid_logprobs = [prob for prob in logprobs if prob != float("-inf") and prob is not None]
                if valid_logprobs:
                    perplexity = math.exp(sum(valid_logprobs) / len(valid_logprobs))
                else:
                    perplexity = float("inf")
            else:
                perplexity = float("inf")

            perplexity_list.append(perplexity)

        return results_list, perplexity_list, original_logprobs, total_input_tokens, total_output_tokens

    def get_token_usage_summary(self):
        return self.token_usage_tracker.get_summary()
