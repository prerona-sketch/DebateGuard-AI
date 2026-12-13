import yaml

class LLMConfig:
    def __init__(self, general_config: dict, model_config: dict):
        merged = {}
        merged.update(general_config or {})
        merged.update(model_config or {})
        self.model = merged.get("model", "Qwen/Qwen2.5-7B-Instruct")
        self.model_path = merged.get("model_path", None)
        self.max_token_length = merged.get("max_token_length", 24064)
        self.temperature = merged.get("temperature", 1)
        self.top_p = merged.get("top_p", 1)
        self.backend = merged.get("backend", "vllm")
        self.max_new_tokens = merged.get("max_new_tokens", self.max_token_length)
        self.device = merged.get("device", "cuda")
        self.torch_dtype = merged.get("torch_dtype", "bfloat16")
        self.batch_size = int(merged.get("batch_size", 4))
        self.quantize_dynamic = bool(merged.get("quantize_dynamic", False))
        self.seed = merged.get("seed", None)
        for key, value in merged.items():
            if not hasattr(self, key):
                setattr(self, key, value)


def load_configs_from_yaml(file_path):
    with open(file_path, "r") as f:
        return yaml.safe_load(f)