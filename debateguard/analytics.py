
def get_overview(data):
    """Return high-level experiment metrics."""

    metadata = data["metadata"]
    masking = metadata["masking_statistics"]
    tokens = metadata["token_usage"]

    return {
        "accuracy": metadata["accuracy"],
        "total_questions": len(data["results"]),
        "total_tokens": tokens.get("total_tokens", 0),
        "input_tokens": tokens.get("total_input_tokens", 0),
        "output_tokens": tokens.get("total_output_tokens", 0),
        "memories_judged": masking.get("memories_judged", 0),
        "memories_kept": masking.get("memories_kept", 0),
        "memories_masked": masking.get("memories_masked", 0),
        "mask_rate": masking.get("mask_rate", 0),
        "average_time": metadata.get("average_time_per_sample", 0),
    }


def get_consensus_statistics(data):
    """Calculate consensus statistics across debate rounds."""

    total_rounds = 0
    consensus_rounds = 0
    round_details = []

    for result in data["results"]:
        log = result.get("detailed_log")

        if not log:
            continue

        for round_data in log.get("rounds", []):
            total_rounds += 1

            consensus = round_data.get("consensus", False)

            if consensus:
                consensus_rounds += 1

            round_details.append({
                "question_id": result["id"],
                "round": round_data.get("round"),
                "consensus": consensus,
                "common_answer": round_data.get("common_answer"),
            })

    consensus_rate = (
        consensus_rounds / total_rounds
        if total_rounds else 0
    )

    return {
        "total_rounds": total_rounds,
        "consensus_rounds": consensus_rounds,
        "consensus_rate": consensus_rate,
        "details": round_details,
    }



def get_answer_changes(data):
    """Identify agents who changed their answers between rounds."""

    changes = []

    for result in data["results"]:
        log = result.get("detailed_log")

        if not log:
            continue

        rounds = log.get("rounds", [])

        if len(rounds) < 2:
            continue

        first_round = rounds[0].get("agents", [])
        last_round = rounds[-1].get("agents", [])

        for index, (first_agent, last_agent) in enumerate(
            zip(first_round, last_round)
        ):
            first_answer = first_agent.get("response", {}).get("answer")
            last_answer = last_agent.get("response", {}).get("answer")

            if first_answer != last_answer:
                changes.append({
                    "question_id": result["id"],
                    "agent": f"Agent {index + 1}",
                    "initial_answer": first_answer,
                    "final_answer": last_answer,
                })

    return changes


def get_memory_statistics(data):
    """Count retained, discarded, and undecided memory entries."""

    kept = 0
    discarded = 0
    undecided = 0

    def count_decisions(value):
        nonlocal kept, discarded, undecided

        if isinstance(value, bool):
            if value is True:
                kept += 1
            else:
                discarded += 1

        elif isinstance(value, list):
            for item in value:
                count_decisions(item)

        elif value is None:
            undecided += 1

    for result in data["results"]:
        for round_masks in result.get("mask_history", []):
            count_decisions(round_masks)

    total = kept + discarded + undecided

    return {
        "kept": kept,
        "discarded": discarded,
        "undecided": undecided,
        "total": total,
        "retention_rate": kept / total if total else 0,
    }

def get_comparison_summary(all_experiments):
    """Build comparable metrics for all loaded MAD experiments."""

    summary = []

    for experiment_name, data in all_experiments.items():
        metadata = data["metadata"]
        tokens = metadata.get("token_usage", {})
        masking = metadata.get("masking_statistics", {})

        consensus = get_consensus_statistics(data)

        summary.append({
            "Experiment": experiment_name,
            "Accuracy (%)": round(
                (metadata.get("accuracy") or 0) * 100, 2
            ),
            "Questions": len(data["results"]),
            "Total Tokens": tokens.get("total_tokens", 0),
            "Input Tokens": tokens.get("total_input_tokens", 0),
            "Output Tokens": tokens.get("total_output_tokens", 0),
            "Avg Time (seconds)": round(
                metadata.get("average_time_per_sample") or 0, 2
            ),
            "Consensus Rate (%)": round(
                consensus["consensus_rate"] * 100, 2
            ),
            "Consensus Rounds": (
                f'{consensus["consensus_rounds"]}/'
                f'{consensus["total_rounds"]}'
            ),
            "Memories Kept": (
    		None if experiment_name == "Standard MAD"
    		else masking.get("memories_kept")
	     ),
	    "Memories Masked": (
    		None if experiment_name == "Standard MAD"
    		else masking.get("memories_masked")
	     ),
	    "Mask Rate (%)": (
    		None if experiment_name == "Standard MAD"
    		else round(masking["mask_rate"] * 100, 2)
    		if "mask_rate" in masking else None
	     ),
        })

    return summary

import re

def get_failure_analysis(data):
    """Identify incorrect predictions using GSM8K final answers."""

    failures = []

    def normalize_answer(value):
        if value is None:
            return ""

        value = str(value).strip().replace(",", "")

        # Extract the final answer from GSM8K ground truth.
        if "####" in value:
            value = value.split("####")[-1].strip()

        # Handle numeric answers such as 36 and 36.0.
        try:
            number = float(value)
            if number.is_integer():
                return str(int(number))
            return str(number)
        except ValueError:
            return value.lower().rstrip(".")

    for result in data["results"]:

        prediction = result.get("pred")
        ground_truth = result.get("ground_truth")

        if normalize_answer(prediction) == normalize_answer(ground_truth):
            continue

        log = result.get("detailed_log") or {}
        rounds = []
        previous_answers = {}
        mask_history = result.get("mask_history", [])
        for round_data in log.get("rounds", []):

            agents = []

            for index, agent in enumerate(round_data.get("agents", [])):
                mask_decision = None

                round_number = round_data.get("round")

                if (
                    isinstance(round_number, int)
                    and round_number - 1 < len(mask_history)
                ):
                    round_mask = mask_history[round_number - 1]

                    if (
                        isinstance(round_mask, list)
                        and index < len(round_mask)
                        and isinstance(round_mask[index], bool)
                    ):
                        mask_decision = round_mask[index]
                response = agent.get("response", {})

                if isinstance(response, dict):
                    answer = response.get("answer", "")
                    reasoning = response.get("think", "")
                else:
                    answer = str(response)
                    reasoning = ""
                agent_name = f"Agent {index + 1}"

                changed = (
                    agent_name in previous_answers
                    and normalize_answer(answer)
                    != normalize_answer(previous_answers[agent_name])
                )

                agents.append({
                    "Agent": agent_name,
                    "Answer": answer,
                    "Reasoning": reasoning,
                    "Changed Answer": changed,
                    "Perplexity": agent.get("perplexity"),
                    "Mask Decision": mask_decision,
                })

                previous_answers[agent_name] = answer

            rounds.append({
                "Round": round_data.get("round"),
                "Consensus": round_data.get("consensus"),
                "Common Answer": round_data.get("common_answer"),
                "Agents": agents,
            })

        failures.append({
            "Question ID": result.get("id"),
            "Question": result.get("question"),
            "Ground Truth": ground_truth,
            "Final Prediction": prediction,
            "Rounds": rounds,
        })

    return failures
