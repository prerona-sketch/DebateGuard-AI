
from debateguard.live.agents import run_all_agents


def run_human_challenge(question, human_argument, debate_log):
    """Let all three agents respond to a human counterargument."""

    if not question.strip():
        raise ValueError("Original debate question cannot be empty.")

    if not human_argument.strip():
        raise ValueError("Human counterargument cannot be empty.")

    if not debate_log:
        raise ValueError("Run a Live Debate before starting a Human Challenge.")

    previous_context = []

    for round_data in debate_log.get("rounds", []):
        for agent_data in round_data.get("agents", []):
            previous_context.append(
                f"{agent_data['agent']}: {agent_data['response']}"
            )

    context = f"""
Original debate history:
{chr(10).join(previous_context)}

Human Challenger's counterargument:
{human_argument}

Respond directly to the human's counterargument.
Evaluate its reasoning and evidence.
Explain whether it changes your original position.
Do not ignore the original debate question.
"""

    responses = run_all_agents(question, context)

    return {
        "human_argument": human_argument,
        "responses": responses,
    }

def run_group_challenge(question, participants, debate_log):
    """Let multiple human participants challenge all three AI agents."""

    if not question.strip():
        raise ValueError("Original debate question cannot be empty.")

    if not participants:
        raise ValueError("At least one participant is required.")

    if not debate_log:
        raise ValueError("Run a Live Debate before starting a Group Challenge.")

    previous_context = []

    for round_data in debate_log.get("rounds", []):
        for agent_data in round_data.get("agents", []):
            previous_context.append(
                f"{agent_data['agent']}: {agent_data['response']}"
            )

    group_arguments = []

    for participant in participants:
        name = participant["name"].strip()
        argument = participant["argument"].strip()

        if name and argument:
            group_arguments.append(
                f"{name}: {argument}"
            )

    if not group_arguments:
        raise ValueError("No valid participant arguments were provided.")

    context = f"""
Original debate history:
{chr(10).join(previous_context)}

Group participants' counterarguments:
{chr(10).join(group_arguments)}

Evaluate the arguments from all participants.
Address the strongest points and weaknesses.
Explain whether these arguments change your original position.
Do not ignore the original debate question.
"""

    responses = run_all_agents(question, context)

    return {
        "participants": participants,
        "responses": responses,
    }
