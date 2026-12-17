
import os
import tempfile

from groq import Groq
from dotenv import load_dotenv

load_dotenv(override=True)


def transcribe_audio(audio_bytes):
    """Convert recorded audio into text using Groq Whisper."""

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError("GROQ_API_KEY is missing from .env")

    if not audio_bytes:
        raise ValueError("No audio was provided.")

    client = Groq(api_key=api_key)

    with tempfile.NamedTemporaryFile(
        suffix=".wav",
        delete=False
    ) as audio_file:
        audio_file.write(audio_bytes)
        audio_path = audio_file.name

    try:
        with open(audio_path, "rb") as file:
            transcription = client.audio.transcriptions.create(
                file=file,
                model="whisper-large-v3",
                response_format="text"
            )

        return str(transcription).strip()

    finally:
        if os.path.exists(audio_path):
            os.remove(audio_path)
