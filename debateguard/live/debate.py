from debateguard.live.agents import AGENT_ROLES, run_agent
from debateguard.live.masking import mask_memories


def run_debate(question, rounds=2):
    """Run a multi-agent debate with agent-specific memory masking."""

    if not question.strip():
        raise ValueError("Question cannot be empty.")

    if rounds < 1:
        raise ValueError("Debate must contain at least one round.")

    agent_names = list(AGENT_ROLES.keys())

    debate_log = {
        "question": question,
        "rounds": [],
        "masking_history": [],
    }

    previous_responses = []

    for round_number in range(1, rounds + 1):
        print(f"\n========== ROUND {round_number} ==========")

        round_results = {}

        for agent_name in agent_names:
            context = ""

            if round_number > 1:
                kept_memories = agent_memories[agent_name]["kept"]

                context = "\n".join(
                    f"Original agent: {memory['agent']}\n"
                    f"Argument: {memory['argument']}\n"
                    f"Reason retained: {memory['reason']}"
                    for memory in kept_memories
                )

                if not context:
                    context = "No previous arguments were retained."

            print(f"Running {agent_name}...")

            response = run_agent(
                agent_name,
                question,
                context
            )

            round_results[agent_name] = response

        debate_log["rounds"].append({
            "round": round_number,
            "agents": [
                {
                    "agent": name,
                    "response": response,
                }
                for name, response in round_results.items()
            ],
        })

        if round_number == rounds:
            break

        memories = [
            {
                "memory_id": index,
                "agent": name,
                "argument": response,
            }
            for index, (name, response)
            in enumerate(round_results.items(), start=1)
        ]

        agent_memories = {}

        print("\nApplying subjective memory masking...")

        for agent_name in agent_names:
            print(f"Masking memories for {agent_name}...")

            decision = mask_memories(agent_name, memories,question)
            agent_memories[agent_name] = decision

        debate_log["masking_history"].append({
            "after_round": round_number,
            "decisions": agent_memories,
        })

    return debate_log
