import re

def normalize_answer(value):
    """Normalize numeric and GSM8K-style answers."""

    if value is None:
        return ""

    value = str(value).strip()

    if "####" in value:
        value = value.split("####")[-1].strip()

    value = value.replace(",", "")
    value = value.replace("$", "").strip()

    # Extract a final numeric answer from explanatory text.
    numbers = re.findall(r"-?\d+(?:\.\d+)?", value)

    if numbers:
        value = numbers[-1]

    try:
        number = float(value)

        if number.is_integer():
            return str(int(number))

        return str(number)

    except ValueError:
        return value.lower().rstrip(".")

def is_correct(prediction, ground_truth):
    """Check whether a prediction matches the ground truth."""

    return (
        normalize_answer(prediction)
        == normalize_answer(ground_truth)
    )

def analyze_experiment(data):
    """Measure how debate changes answer correctness."""

    total = 0
    initial_correct = 0
    final_correct = 0

    improved = 0
    degraded = 0
    unchanged = 0

    correct_consensus = 0
    false_consensus = 0

    for result in data["results"]:

        rounds = (result.get("detailed_log") or {}).get("rounds", [])

        if not rounds:
            continue

        total += 1

        ground_truth = result.get("ground_truth")

        initial_answer = rounds[0].get("common_answer")
        final_answer = result.get("pred")

        initial_ok = is_correct(initial_answer, ground_truth)
        final_ok = is_correct(final_answer, ground_truth)

        if initial_ok:
            initial_correct += 1

        if final_ok:
            final_correct += 1

        if not initial_ok and final_ok:
            improved += 1

        elif initial_ok and not final_ok:
            degraded += 1

        else:
            unchanged += 1

        final_consensus = rounds[-1].get("consensus", False)

        if final_consensus and final_ok:
            correct_consensus += 1

        elif final_consensus and not final_ok:
            false_consensus += 1

    return {
        "total": total,
        "initial_accuracy": initial_correct / total if total else 0,
        "final_accuracy": final_correct / total if total else 0,
        "improved": improved,
        "degraded": degraded,
        "unchanged": unchanged,
        "correct_consensus": correct_consensus,
        "false_consensus": false_consensus,
    }

def get_impact_cases(data):
    """Identify questions improved or degraded by debate."""

    improved_cases = []
    degraded_cases = []

    for result in data["results"]:

        rounds = (result.get("detailed_log") or {}).get("rounds", [])

        if not rounds:
            continue

        ground_truth = result.get("ground_truth")
        initial_answer = rounds[0].get("common_answer")
        final_answer = result.get("pred")

        initial_ok = is_correct(initial_answer, ground_truth)
        final_ok = is_correct(final_answer, ground_truth)

        case = {
            "id": result.get("id"),
            "question": result.get("question"),
            "ground_truth": ground_truth,
            "initial_answer": initial_answer,
            "final_answer": final_answer,
        }

        if not initial_ok and final_ok:
            improved_cases.append(case)

        elif initial_ok and not final_ok:
            degraded_cases.append(case)

    return {
        "improved": improved_cases,
        "degraded": degraded_cases,
    }

def analyze_agent_stability(data):
    """Measure how frequently agents change answers between rounds."""

    agent_stats = {}

    for result in data["results"]:

        rounds = (result.get("detailed_log") or {}).get("rounds", [])

        previous_answers = {}

        for round_data in rounds:

            for index, agent in enumerate(round_data.get("agents", [])):

                agent_name = f"Agent {index + 1}"
                answer = agent.get("response", {}).get("answer")

                if agent_name not in agent_stats:
                    agent_stats[agent_name] = {
                        "comparisons": 0,
                        "changed": 0,
                        "unchanged": 0,
                    }

                if agent_name in previous_answers:

                    agent_stats[agent_name]["comparisons"] += 1

                    if normalize_answer(answer) != normalize_answer(
                        previous_answers[agent_name]
                    ):
                        agent_stats[agent_name]["changed"] += 1
                    else:
                        agent_stats[agent_name]["unchanged"] += 1

                previous_answers[agent_name] = answer

    return agent_stats

def compare_experiments():
    """Compare debate impact across all experiments."""

    from debateguard.loader import load_all_experiments

    experiments = load_all_experiments()

    print("\n" + "=" * 65)
    print("             DEBATE IMPACT ANALYSIS")
    print("=" * 65)

    for name, data in experiments.items():

        if not data.get("results"):
            continue

        metrics = analyze_experiment(data)

        print(f"\n{name}")
        print("-" * 45)

        print(f"Total questions:       {metrics['total']}")
        print(f"Initial accuracy:      {metrics['initial_accuracy'] * 100:.2f}%")
        print(f"Final accuracy:        {metrics['final_accuracy'] * 100:.2f}%")

        change = (
            metrics["final_accuracy"] - metrics["initial_accuracy"]
        ) * 100

        print(f"Accuracy change:       {change:+.2f} percentage points")

        print(f"Improved cases:        {metrics['improved']}")
        print(f"Degraded cases:        {metrics['degraded']}")
        print(f"Unchanged cases:       {metrics['unchanged']}")

        print(f"Correct consensus:     {metrics['correct_consensus']}")
        print(f"False consensus:       {metrics['false_consensus']}")

    print("\n" + "=" * 65)


if __name__ == "__main__":
    compare_experiments()