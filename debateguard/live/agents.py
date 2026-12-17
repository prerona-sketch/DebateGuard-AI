from langchain_core.prompts import ChatPromptTemplate
from debateguard.live.config import get_llm


AGENT_ROLES = {
    "Strategist": """
You are the Strategist.
Your job is to develop the strongest possible answer to the question.
Use clear reasoning, identify important assumptions, and provide a concise final answer.
Do not blindly agree with other agents.
Keep your entire response under 180 words.
""",

    "Sceptic": """
You are the Sceptic.
Your job is to challenge the proposed answer.
Look for incorrect assumptions, missing evidence, calculation mistakes, and logical gaps.
Offer a better alternative when you find a weakness.
Do not disagree just for the sake of disagreeing.
Keep your entire response under 180 words.
""",

    "Verifier": """
You are the Verifier.
Your job is to independently check the competing arguments.
Check calculations, factual claims, and logical consistency.
Identify which claims are supported, unsupported, or incorrect.
Do not assume that the majority answer is correct.
Keep your entire response under 180 words.
"""
}


def run_agent(agent_name, question, context=""):
    """Run one specialized debate agent."""

    if agent_name not in AGENT_ROLES:
        raise ValueError(f"Unknown agent: {agent_name}")

    prompt = ChatPromptTemplate.from_messages([
        ("system", AGENT_ROLES[agent_name]),
        ("human", """
Question:
{question}

Previous debate context:
{context}

Provide your response using these sections:
ARGUMENT:
CHALLENGE:
FINAL ANSWER:
""")
    ])

    chain = prompt | get_llm().bind(max_tokens=250)

    response = chain.invoke({
        "question": question,
        "context": context
    })

    return response.content


def run_all_agents(question, context=""):
    """Run all three agents on the same question."""

    results = {}

    for agent_name in AGENT_ROLES:
        results[agent_name] = run_agent(
            agent_name,
            question,
            context
        )

    return results
