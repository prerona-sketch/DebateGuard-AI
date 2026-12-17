
import re
from debateguard.loader import load_all_experiments
from debateguard.live.storage import load_live_debates

def extract_ground_truth(value):
    """Extract the final numeric answer from a GSM8K ground-truth string."""
    match = re.search(r"####\s*(-?\d+(?:\.\d+)?)", str(value))

    if match:
        return float(match.group(1))

    return None


def process_experiments():
    """Convert MAD experiment logs into searchable evidence records."""
    experiments = load_all_experiments()
    documents = []

    for experiment_name, experiment_data in experiments.items():
        for result in experiment_data["results"]:

            question = result.get("question", "")
            prediction = result.get("pred")
            ground_truth = extract_ground_truth(
                result.get("ground_truth", "")
            )

            correct = (
                ground_truth is not None
                and prediction is not None
                and float(prediction) == ground_truth
            )

            mask_history = result.get("mask_history", [])
            detailed_log = result.get("detailed_log", {})
            rounds = detailed_log.get("rounds", [])

            for round_data in rounds:
                round_number = round_data.get("round")

                for agent_index, agent_data in enumerate(
                    round_data.get("agents", [])
                ):
                    response = agent_data.get("response", {})

                    # Support both historical dictionary responses and live string responses.
                    if isinstance(response, dict):
                        answer = response.get("answer", "")
                    else:
                        answer = str(response)

                    mask_decision = None
                    if (
                        round_number is not None
                        and round_number - 1 < len(mask_history)
                    ):
                        round_mask = mask_history[round_number - 1]

                        if (
                            isinstance(round_mask, list)
                            and agent_index < len(round_mask)
                            and isinstance(round_mask[agent_index], bool)
                        ):
                            mask_decision = round_mask[agent_index]



                    failure_status = "FAILED" if not correct else "SUCCESS"

                    content = (
                        f"Experiment: {experiment_name}\n"
                        f"Outcome: {failure_status}\n"
                        f"Question: {question}\n"
                        f"Round: {round_number}\n"
                        f"Agent: Agent {agent_index + 1}\n"
                        f"Answer: {answer}\n"
                        f"Mask decision: {mask_decision}\n"
                        f"Prediction: {prediction}\n"
                        f"Ground truth: {ground_truth}\n"
                        f"Correct prediction: {correct}"
                    )



                    documents.append({
                        "id": (
                            f"{experiment_name.replace(' ', '_')}_"
                            f"{result.get('id')}_"
                            f"round_{round_number}_"
                            f"agent_{agent_index + 1}"
                        ),
                        "content": content,
                        "metadata": {
                            "experiment": experiment_name,
                            "question_id": result.get("id"),
                            "question": question,
                            "round": round_number,
                            "agent": f"Agent {agent_index + 1}",
                            "mask_decision": mask_decision,
                            "prediction": prediction,
                            "ground_truth": ground_truth,
                            "correct": correct,
                        }
                    })

    return documents

def process_live_debates():
    """Convert saved live debates into searchable evidence records."""

    debates = load_live_debates()
    documents = []

    for debate in debates:
        debate_id = debate.get("debate_id", "unknown")
        question = debate.get("question", "")

        rounds = debate.get("rounds", [])
        masking_history = debate.get("masking_history", [])

        for round_data in rounds:
            round_number = round_data.get("round")

            # Find masking decisions made after this round.
            round_decisions = {}

            for history in masking_history:
                if history.get("after_round") == round_number:
                    round_decisions = history.get("decisions", {})
                    break

            for agent_data in round_data.get("agents", []):
                agent_name = agent_data.get("agent", "Unknown Agent")
                response = agent_data.get("response", "")

                if isinstance(response, dict):
                    answer = response.get("answer", "")
                else:
                    answer = str(response)

                decision = round_decisions.get(agent_name, {})
                kept = decision.get("kept", [])
                dropped = decision.get("dropped", [])

                kept_details = "\n".join(
                    f"{memory.get('agent', 'Unknown')}: "
                    f"{memory.get('argument', '')} "
                    f"(Reason: {memory.get('reason', '')})"
                    for memory in kept
                )

                dropped_details = "\n".join(
                    f"{memory.get('agent', 'Unknown')}: "
                    f"{memory.get('argument', '')} "
                    f"(Reason: {memory.get('reason', '')})"
                    for memory in dropped
                )

                content = (
                    "Source: Live Debate\n"
                    f"Debate ID: {debate_id}\n"
                    f"Question: {question}\n"
                    f"Round: {round_number}\n"
                    f"Agent: {agent_name}\n"
                    f"Answer: {answer}\n"
                    f"Memories kept: {len(kept)}\n"
                    f"Memories dropped: {len(dropped)}\n"
                    f"Kept memory details:\n{kept_details}\n"
                    f"Dropped memory details:\n{dropped_details}"
                )

                documents.append({
                    "id": (
                        f"live_{debate_id}_round_{round_number}_"
                        f"{agent_name.replace(' ', '_')}"
                    ),
                    "content": content,
                    "metadata": {
                        "experiment": "Live Debate",
                        "question_id": debate_id,
                        "question": question,
                        "round": round_number,
                        "agent": agent_name,
                        "kept_count": len(kept),
                        "dropped_count": len(dropped),
                    }
                })

    return documents


def process_all_evidence():
    """Combine historical experiment evidence and saved live debates."""
    return process_experiments() + process_live_debates()


if __name__ == "__main__":
    docs = process_experiments()

    print("Total evidence chunks:", len(docs))
    print("\nFirst evidence chunk:")
    print(docs[0]["content"])
    print("\nCitation metadata:")
    print(docs[0]["metadata"])
