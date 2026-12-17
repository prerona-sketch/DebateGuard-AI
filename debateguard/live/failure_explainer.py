
from langchain_core.prompts import ChatPromptTemplate
from debateguard.live.config import get_llm


def explain_failure(failure):
    """
    Analyze a failed debate using observable debate evidence.
    Does not use hidden chain-of-thought.
    """

    question = failure.get("Question", "")
    ground_truth = failure.get("Ground Truth", "")
    prediction = failure.get("Final Prediction", "")
    question_id = failure.get("Question ID", "Unknown")

    if "####" in str(ground_truth):
        ground_truth = str(ground_truth).split("####")[-1].strip()

    debate_trace = ""

    for round_data in failure.get("Rounds", []):
        debate_trace += f"\nROUND {round_data['Round']}\n"

        for agent in round_data.get("Agents", []):
            decision = agent.get("Mask Decision")

            if decision is True:
                memory_status = "KEPT"
            elif decision is False:
                memory_status = "DROPPED"
            else:
                memory_status = "NO MASKING DECISION"

            debate_trace += (
                f"\n{agent['Agent']}:"
                f"\nAnswer: {agent.get('Answer')}"
                f"\nMemory: {memory_status}"
                f"\nAnswer changed: {agent.get('Changed Answer')}"
                "\n"
            )

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """
You are DebateGuard AI, a multi-agent debate failure analyst.

Analyze the supplied failed debate using ONLY the observable evidence.

Your response must contain:

1. FAILURE SUMMARY
   Explain the difference between the final prediction and ground truth.

2. ROUND-BY-ROUND ANALYSIS
   Describe how the agents' answers changed or remained unchanged.

3. MEMORY MASKING ANALYSIS
   Explain which memories were kept or dropped.
   True means KEPT.
   False means DROPPED.
   None means no decision was recorded.

4. POSSIBLE FAILURE POINT
   Identify observable patterns that may have contributed
   to the failure.

5. EVIDENCE-BASED CONCLUSION
   Distinguish observed facts from hypotheses.

IMPORTANT RULES:
- Never use or invent hidden reasoning.
- Never claim masking caused failure without evidence.
- Never confuse agent answers with the final experiment prediction.
- Do not claim that a kept or dropped memory was necessarily useful.
- If the evidence is insufficient, say so explicitly.
- Be concise, clear, and technically accurate.
- A memory being kept does not prove it influenced an answer.
- A memory being dropped does not prove its information was removed
    from the agent's reasoning.
- Do not infer majority voting or aggregation weights from final
    predictions alone.
- Do not describe an agent's answer as its memory.
- Only describe answer changes and masking decisions as separate
    observations.
"""
        ),
        (
            "human",
            """
Question ID: {question_id}

Question:
{question}

Ground truth:
{ground_truth}

Final experiment prediction:
{prediction}

Debate trace:
{debate_trace}

Analyze this failure.
"""
        )
    ])

    llm = get_llm(temperature=0)

    response = (prompt | llm).invoke({
        "question_id": question_id,
        "question": question,
        "ground_truth": ground_truth,
        "prediction": prediction,
        "debate_trace": debate_trace,
    })

    return response.content
