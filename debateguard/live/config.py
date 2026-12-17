
import os
import streamlit as st
from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv(override=True)

MODEL_NAME = "qwen/qwen3.8-27b"


def get_llm(temperature=0.2):
    """Create a Groq-powered language model."""
    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        try:
            api_key = st.secrets["GROQ_API_KEY"]
        except (KeyError, FileNotFoundError):
            api_key = None

    if not api_key:
        raise ValueError("GROQ_API_KEY is missing. Configure it in your .env file or Streamlit secrets.")

    return ChatGroq(
        model_name=MODEL_NAME,
        temperature=temperature,
        groq_api_key=api_key,
        max_tokens=250,
    )
