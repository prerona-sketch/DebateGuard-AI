import json
import re

from langchain_core.prompts import ChatPromptTemplate
from debateguard.live.config import get_llm


def mask_memories(agent_name, memories, question):
    """Selectively retain or discard previous debate arguments."""

    if not memories:
        return {"agent": agent_name, "kept": [], "dropped": []}

    prompt = ChatPromptTemplate.from_messages([
        ("system", """
You are the subjective memory manager for a debate agent.

Keep only information that directly helps answer or verify the original question.
Keep valid calculations, relevant evidence, and corrections of actual errors.
Drop unrelated hypotheticals, speculative scenarios, repetition, and unsupported claims.
A hypothetical possibility is NOT relevant merely because it is phrased as a counterargument.
Judge relevance to the original question, not how persuasive the argument sounds.

Keep each reason under 12 words. Return ONLY valid JSON in this format:
{{"decisions": [
    {{"memory_id": 1, "decision": "keep", "reason": "Useful evidence"}}
]}}

Every memory_id must appear exactly once.
Decision must be either "keep" or "drop".
"""),
        ("human", """
Original question: {question}
Agent receiving memories: {agent_name}

Previous debate arguments:
{memories}
""")
    ])

    response = (prompt | get_llm(temperature=0)).invoke({
        "question": question,
        "agent_name": agent_name,
        "memories": json.dumps(memories, indent=2),
    })

    content = response.content.strip()
    content = re.sub(r"^```(?:json)?\s*", "", content)
    content = re.sub(r"\s*```$", "", content)

    try:
        data = json.loads(content)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Invalid masking JSON returned: {content}"
        ) from exc

    expected = {m["memory_id"] for m in memories}
    decisions = {}

    for item in data.get("decisions", []):
        memory_id = item.get("memory_id")
        decision = item.get("decision")

        if memory_id in expected and memory_id not in decisions:
            if decision in ("keep", "drop"):
                decisions[memory_id] = item

    kept, dropped = [], []

    for memory in memories:
        decision = decisions.get(memory["memory_id"])

        record = {
            **memory,
            "reason": (
                decision.get("reason", "")
                if decision else "No valid decision returned."
            )
        }

        if decision and decision["decision"] == "keep":
            kept.append(record)
        else:
            dropped.append(record)

    return {
        "agent": agent_name,
        "kept": kept,
        "dropped": dropped,
    }
