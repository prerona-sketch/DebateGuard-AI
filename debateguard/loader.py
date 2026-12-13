
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_DATA_DIR = (
    PROJECT_ROOT
    / "debateguard_data"
    / "sample"
    / "qwen2.5-7b-colab-4bit"
    / "gsm8k"
)


def load_json(file_path):
    """Load a JSON file and return its contents."""
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


def load_experiment(data_dir=DEFAULT_DATA_DIR):
    """Load experiment results and detailed debate logs."""

    data_dir = Path(data_dir)

    results_file = (
        data_dir / "mad_subjective_3agents_2rounds_seed42.json"
    )

    debate_log_file = (
        data_dir / "mad_subjective_3agents_2rounds_seed42_debate_log.json"
    )

    results_data = load_json(results_file)
    debate_logs = load_json(debate_log_file)

    results = results_data.get("results", [])

    # Match each question's result with its detailed debate log.
    for result in results:
        question_id = str(result["id"])
        result["detailed_log"] = debate_logs.get(question_id)

    return {
        "metadata": {
            "accuracy": results_data.get("accuracy"),
            "time_consumption": results_data.get("time_consumption"),
            "average_time_per_sample": results_data.get(
                "average_time_per_sample"
            ),
            "token_usage": results_data.get("token_usage_summary", {}),
            "masking_statistics": results_data.get(
                "masking_statistics", {}
            ),
        },
        "results": results,
    }

def load_all_experiments(data_dir=DEFAULT_DATA_DIR):
    """Load standard, subjective, and objective MAD experiments."""

    experiments = {
        "Standard MAD": "mad_3agents_2rounds_seed42",
        "Subjective MAD": "mad_subjective_3agents_2rounds_seed42",
        "Objective MAD": "mad_objective_3agents_2rounds_seed42",
    }

    all_data = {}

    for experiment_name, filename in experiments.items():

        results_file = Path(data_dir) / f"{filename}.json"
        debate_log_file = Path(data_dir) / f"{filename}_debate_log.json"

        results_data = load_json(results_file)
        debate_logs = load_json(debate_log_file)

        results = results_data.get("results", [])

        for result in results:
            question_id = str(result["id"])
            result["detailed_log"] = debate_logs.get(question_id)

        all_data[experiment_name] = {
            "metadata": {
                "accuracy": results_data.get("accuracy"),
                "time_consumption": results_data.get("time_consumption"),
                "average_time_per_sample": results_data.get(
                    "average_time_per_sample"
                ),
                "token_usage": results_data.get(
                    "token_usage_summary", {}
                ),
                "masking_statistics": results_data.get(
                    "masking_statistics", {}
                ),
            },
            "results": results,
        }

    return all_data
