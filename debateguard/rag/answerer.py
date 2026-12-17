
from langchain_core.prompts import ChatPromptTemplate

from debateguard.live.config import get_llm
from debateguard.rag.retriever import HybridRetriever


def ask_debate_logs(question, retriever=None):
    if retriever is None:
        retriever = HybridRetriever()

    evidence = retriever.retrieve(question, top_k=5)

    if not evidence:
        return "No relevant debate evidence was found."

    # Build evidence context with citations.
    context = ""

    for index, doc in enumerate(evidence, start=1):
        context += (
            f"\nSOURCE {index}\n"
            f"CITATION: {doc['citation']}\n"
            f"EVIDENCE:\n{doc['content']}\n"
        )

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """You are DebateGuard AI, a research assistant
that explains multi-agent debate experiments.

Answer using ONLY the supplied evidence.

Rules:
1. Never invent results or explanations.
2. Distinguish observed facts from possible explanations.
3. Explain masking decisions using the evidence.
4. Cite claims using the exact supplied citations.
5. Include experiment, question ID, round, and agent.
6. Clearly state when evidence is insufficient.
7. True means memory KEPT; False means DROPPED.
8. None means no masking decision was recorded.
9. Never claim masking caused failure without direct evidence.
10. Distinguish individual agent answers from final predictions.
11. Do not assume every agent failed because an experiment failed.
12. Do not infer causation from identical predictions alone.

Write a concise, complete answer in at most 120 words.
Include at least two relevant citations when available.
Never end mid-sentence."""
        ),
        (
            "human",
            "Question: {question}\n\nEvidence:\n{context}"
        )
    ])

    try:
        llm = get_llm(temperature=0)

        response = (prompt | llm).invoke({
            "question": question,
            "context": context
        })

        return response.content

    except Exception as error:
        print(f"LLM answer generation unavailable: {error}")

        fallback = (
            "**Offline Evidence Mode**\n\n"
            "LLM answer generation is currently unavailable. "
            "The following are retrieved experimental records, "
            "not an AI-generated explanation.\n\n"
        )

        for index, doc in enumerate(evidence, start=1):
            fallback += (
                f"### Evidence {index}\n"
                f"**Citation:** {doc['citation']}\n\n"
                f"{doc['content']}\n\n"
                f"---\n\n"
            )

        return fallback


if __name__ == "__main__":
    retriever = HybridRetriever()

    question = "Why did objective masking fail?"

    print("\nQUESTION:", question)
    print("\nDEBATEGUARD RAG ANSWER:\n")

    answer = ask_debate_logs(question, retriever)
    print(answer)
