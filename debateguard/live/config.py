import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv(override=True)

MODEL_NAME = "qwen/qwen3.8-27b"



def get_llm(temperature=0.2):
    """Create a Groq-powered language model."""
    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError("GROQ_API_KEY is missing from the .env file.")

    return ChatGroq(
        model_name=MODEL_NAME,
        temperature=temperature,
        groq_api_key=api_key,
        max_tokens=250,
    )
