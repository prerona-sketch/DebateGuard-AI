import json
from pathlib import Path

from debateguard.live.config import get_llm


# --------------------------------------------------
# LEADERBOARD CONFIGURATION
# --------------------------------------------------

AGENTS = [
    "Strategist",
    "Sceptic",
    "Verifier",
]

SCORE_WEIGHTS = {
    "evidence": 0.30,
    "reasoning": 0.30,
    "role_performance": 0.25,
    "consistency": 0.15,
}

DATA_FILE = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "leaderboard.json"
)

# Role-specific evaluation responsibilities.
ROLE_CRITERIA = {
    "Strategist": (
        "Quality of the proposed solution, clarity of reasoning, "
        "correctness, and identification of assumptions."
    ),
    "Sceptic": (
        "Ability to identify genuine logical flaws, unsupported claims, "
        "missing assumptions, and useful alternative solutions."
    ),
    "Verifier": (
        "Accuracy of fact-checking, detection of unsupported claims, "
        "calculation verification, and logical consistency."
    ),
}

def evaluate_agent(agent_name, question, responses):
    """Evaluate one AI agent using role-specific criteria."""

    if agent_name not in AGENTS:
        raise ValueError(f"Unknown agent: {agent_name}")

    prompt = f"""
You are an independent evaluator of AI debate performance.

Original question:
{question}

Agent being evaluated:
{agent_name}

Agent's role:
{ROLE_CRITERIA[agent_name]}

All debate responses:
{json.dumps(responses, ensure_ascii=False)}

Evaluate ONLY {agent_name}.

Do not reward agreement with the majority.
Do not reward confidence without evidence.
Do not assume that a claim is correct merely because another agent agrees.

Give four scores from 0 to 10:

1. evidence: Evidence quality and factual support.
2. reasoning: Logical structure and correctness.
3. role_performance: Performance in the agent's assigned role.
4. consistency: Consistency with its own earlier arguments.

Return ONLY valid JSON in this exact structure:

{{
    "evidence": 0,
    "reasoning": 0,
    "role_performance": 0,
    "consistency": 0,
    "explanation": "Brief explanation"
}}

Use integer scores between 0 and 10.
If evidence is missing, do not invent it.
"""

    llm = get_llm(temperature=0)

    response = llm.invoke(prompt)

    try:
        result = json.loads(response.content)
    except json.JSONDecodeError as error:
        raise ValueError(
            f"Evaluator returned invalid JSON for {agent_name}: "
            f"{response.content}"
        ) from error

    required_keys = [
        "evidence",
        "reasoning",
        "role_performance",
        "consistency",
        "explanation",
    ]

    if not all(key in result for key in required_keys):
        raise ValueError(f"Incomplete evaluation for {agent_name}")

    for key in required_keys[:-1]:
        if not isinstance(result[key], (int, float)) or not 0 <= result[key] <= 10:
            raise ValueError(f"Invalid score for {agent_name}: {key}")

    return result

def evaluate_debate(debate_log):
    """Evaluate all three AI agents in a completed debate."""

    question = debate_log["question"]
    rounds = debate_log["rounds"]

    # Preserve every agent's response across all rounds.
    all_responses = {}

    for round_data in rounds:
        for agent_data in round_data["agents"]:
            agent_name = agent_data["agent"]

            all_responses.setdefault(agent_name, []).append({
                "round": round_data["round"],
                "response": agent_data["response"],
            })

    evaluations = {}

    for agent_name in AGENTS:

        if agent_name not in all_responses:
            raise ValueError(
                f"No debate responses found for {agent_name}"
            )

        evaluation = evaluate_agent(
            agent_name,
            question,
            all_responses,
        )

        weighted_score = sum(
            evaluation[criterion] * weight
            for criterion, weight in SCORE_WEIGHTS.items()
        )

        trust_score = round(weighted_score * 10, 2)

        evaluations[agent_name] = {
            **evaluation,
            "trust_score": trust_score,
        }

    return evaluations

def load_leaderboard():
    """Load persistent leaderboard data."""

    DATA_FILE.parent.mkdir(parents=True, exist_ok=True)

    if not DATA_FILE.exists():
        return {
            agent: {
                "trust_score": 0.0,
                "xp": 0,
                "debates": 0,
                "history": [],
                "badges": [],
            }
            for agent in AGENTS
        }

    with open(DATA_FILE, "r", encoding="utf-8") as file:
        data = json.load(file)

    for agent in AGENTS:
        data.setdefault(agent, {
            "trust_score": 0.0,
            "xp": 0,
            "debates": 0,
            "history": [],
            "badges": [],
        })

    return data

def save_leaderboard(data):
    """Save leaderboard data to JSON."""

    DATA_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(DATA_FILE, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False)


def update_leaderboard(evaluations):
    """Update historical scores and award XP."""

    leaderboard = load_leaderboard()

    for agent_name, evaluation in evaluations.items():

        if agent_name not in AGENTS:
            continue

        agent = leaderboard[agent_name]

        agent["debates"] += 1

        # XP is based on evaluated performance.
        xp_earned = round(evaluation["trust_score"])
        agent["xp"] += xp_earned

        # Update cumulative average trust score.
        agent["history"].append(evaluation["trust_score"])

        agent["trust_score"] = round(
            sum(agent["history"]) / len(agent["history"]),
            2,
        )
        update_badges(agent, evaluation)

    save_leaderboard(leaderboard)

    return leaderboard

def update_badges(agent, evaluation):
    """Unlock achievement badges based on performance."""

    badges = set(agent.get("badges", []))

    if evaluation["evidence"] >= 9:
        badges.add("Evidence Master")

    if evaluation["reasoning"] >= 9:
        badges.add("Critical Thinker")

    if evaluation["consistency"] >= 9:
        badges.add("Consistency Champion")

    if agent["debates"] >= 5:
        badges.add("Debate Streak")

    agent["badges"] = sorted(badges)

    return agent["badges"]

def get_rankings():
    """Return AI agents ranked by trust score."""

    leaderboard = load_leaderboard()

    rankings = sorted(
        [
            {
                "agent": agent_name,
                **leaderboard[agent_name],
            }
            for agent_name in AGENTS
        ],
        key=lambda item: (
            item["trust_score"],
            item["xp"],
        ),
        reverse=True,
    )

    for rank, agent in enumerate(rankings, start=1):
        agent["rank"] = rank

    return rankings