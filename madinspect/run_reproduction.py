"""Run CoT, CoT-SC, MAD, MAD-M2 subjective, and MAD-M2 objective on the same GSM8K slice.

Completed method/seed pairs are skipped unless --force is set, so a run can resume.
"""

import argparse
import os
import subprocess
import sys


METHODS = ("cot", "cot_sc", "mad", "mad_subjective", "mad_objective")


def result_name(method, seed, num_agents, max_round, num_paths):
    if method == "cot":
        return f"cot_seed{seed}.json"
    if method == "cot_sc":
        return f"cot_sc_{num_paths}paths_seed{seed}.json"
    return f"{method}_{num_agents}agents_{max_round}rounds_seed{seed}.json"


def result_path(save_path, exp_name, model_name, dataset, method, seed, num_agents, max_round, num_paths):
    return os.path.join(
        save_path,
        exp_name,
        model_name,
        dataset,
        result_name(method, seed, num_agents, max_round, num_paths),
    )


def build_command(args, method, seed):
    common = [
        sys.executable,
        "chain_of_thoughts.py" if method in ("cot", "cot_sc") else "multi_agent_debate.py",
        "--model_name", args.model_name,
        "--dataset", args.dataset,
        "--seed", str(seed),
        "--num_samples", str(args.num_samples),
        "--save_path", args.save_path,
        "--exp_name", args.exp_name,
        "--gpu_id", "0",
        "--batch_size", str(args.batch_size),
    ]
    if args.max_new_tokens is not None:
        common.extend(["--max_new_tokens", str(args.max_new_tokens)])
    if method == "cot_sc":
        common.extend(["--self_consistency", "--num_reasoning_paths", str(args.num_reasoning_paths)])
    elif method != "cot":
        strategy = {"mad": "naive", "mad_subjective": "subjective", "mad_objective": "objective"}[method]
        common.extend([
            "--num_agents", str(args.num_agents),
            "--max_round", str(args.max_round),
            "--prune_strategy", strategy,
        ])
    return common


def main():
    parser = argparse.ArgumentParser(description="GSM8K reproduction of MAD-M2 and baselines")
    parser.add_argument("--model_name", default="qwen2.5-0.5b")
    parser.add_argument("--dataset", default="gsm8k")
    parser.add_argument("--num_samples", type=int, default=100)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--num_agents", type=int, default=3)
    parser.add_argument("--max_round", type=int, default=2)
    parser.add_argument("--num_reasoning_paths", type=int, default=6)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--max_new_tokens", type=int, default=None)
    parser.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    parser.add_argument("--save_path", default="results")
    parser.add_argument("--exp_name", default="reproduction")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--online", action="store_true", help="Allow Hugging Face downloads. Required on Colab. Local CPU runs stay offline.")
    parser.add_argument("--skip_analysis", action="store_true")
    args = parser.parse_args()

    root = os.path.dirname(os.path.abspath(__file__))
    os.chdir(root)
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["HF_HUB_DISABLE_XET"] = "1"
    if args.online:
        env.pop("HF_HUB_OFFLINE", None)
    else:
        env["HF_HUB_OFFLINE"] = "1"
    env.setdefault("MAD_THREADS", "8")

    for seed in args.seeds:
        for method in args.methods:
            out = result_path(
                args.save_path, args.exp_name, args.model_name, args.dataset,
                method, seed, args.num_agents, args.max_round, args.num_reasoning_paths,
            )
            if os.path.exists(out) and not args.force:
                print(f">>>>>> Skip existing {out}", flush=True)
                continue
            command = build_command(args, method, seed)
            print(">>>>>> Running:", " ".join(command), flush=True)
            subprocess.run(command, check=True, env=env, cwd=root)

    if not args.skip_analysis:
        subprocess.run(
            [sys.executable, "analyze_results.py", "--results_dir", os.path.join(args.save_path, args.exp_name)],
            check=True,
            env=env,
            cwd=root,
        )


if __name__ == "__main__":
    main()
