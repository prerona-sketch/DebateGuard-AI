import os
import yaml
import asyncio
import sys
import torch

import logging

logging.basicConfig(level=logging.WARNING)
logging.getLogger("vllm").setLevel(logging.WARNING)
logging.getLogger("vllm.engine").setLevel(logging.ERROR)
logging.getLogger("vllm.worker").setLevel(logging.ERROR)
logging.getLogger("vllm.logger").setLevel(logging.ERROR)

from src.args import parse_args
from src.config_utils import LLMConfig, load_configs_from_yaml
from src.models import LanguageModel
from src.reasoning_models import MultiAgentDebate
from src.evaluator import MATHEval, MMLUProEval, AIMEEval, GSM8KEval
from src.utils import extract_answers

from functools import partial


def main():
    args = parse_args()
    
    # GPU settings
    if args.parallel:
        gpus = args.gpu_id.split(",")
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(gpus)
        tensor_parallel_size = len(gpus)
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id
        tensor_parallel_size = 1
    
    # load configurations
    configs = load_configs_from_yaml("configs.yaml")   
    llm_configs = LLMConfig(configs["llm_configs"]["general_configs"], configs["llm_configs"][args.model_name])
    llm_configs.tensor_parallel_size = tensor_parallel_size
    llm_configs.seed = args.seed
    if args.batch_size is not None:
        llm_configs.batch_size = args.batch_size
    if args.max_new_tokens is not None:
        llm_configs.max_new_tokens = args.max_new_tokens
    
    # dataset
    dataset_path = f"./processed_data/{args.dataset}/{args.dataset}_test.jsonl"
    assert os.path.exists(dataset_path), f"Dataset path {dataset_path} does not exist"
    print(f">>>>>> Loading {args.dataset} dataset from {dataset_path}...")
    
    save_path = os.path.join(args.save_path, args.exp_name)
    os.makedirs(save_path, exist_ok=True)
    
    paper_samples = {"math": 100, "gsm8k": 100, "mmlu_pro": 100, "aime24": None, "aime25": None}
    samples = paper_samples[args.dataset] if args.num_samples is None else args.num_samples
    if args.dataset == "math":
        evaluator = MATHEval(dataset_path, save_path, samples, args.seed)
    elif args.dataset == "gsm8k":
        evaluator = GSM8KEval(dataset_path, save_path, samples, args.seed)
    elif args.dataset == "mmlu_pro":
        evaluator = MMLUProEval(dataset_path, save_path, samples, args.seed)
    elif args.dataset == "aime24":
        evaluator = AIMEEval(dataset_path, save_path, samples, args.seed)
    elif args.dataset == "aime25":
        evaluator = AIMEEval(dataset_path, save_path, samples, args.seed)
    else:
        raise ValueError(f"Invalid dataset: {args.dataset}")
    
    # Initialize an LLM as an agent
    extract_fn = partial(extract_answers, dataset_name=args.dataset)
    agent = LanguageModel(llm_configs, extract_fn=extract_fn)
    print(f"strict mode: {args.strict}")
    mad = MultiAgentDebate(agent, dataset_name=args.dataset, num_agents=args.num_agents, max_round=args.max_round, prune_strategy=args.prune_strategy, strict=args.strict)
    
    print(f"================================= Task Info =================================")
    print(f"Model: {args.model_name}")
    print(f"Dataset: {args.dataset}")
    print(f"Seed: {args.seed}")
    print(f"Num Agents: {args.num_agents}")
    print(f"Max Round: {args.max_round}")
    print(f"Prune Strategy: {args.prune_strategy}")
    print(f"Strict: {args.strict}")
    print(f"================================= Task Info =================================")
    
    evaluator.eval(mad, args)
    
if __name__ == "__main__":
    main()