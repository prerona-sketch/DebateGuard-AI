
import os
import re
import io
import wave

from groq import Groq
from dotenv import load_dotenv

load_dotenv(override=True)


def generate_speech(text, voice="troy"):
    """Convert agent response into playable WAV speech."""

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError("GROQ_API_KEY is missing from .env")

    if not text or not text.strip():
        raise ValueError("No text was provided for speech generation.")

    client = Groq(api_key=api_key)

    # Split long responses into manageable chunks.
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    chunks = []
    current = ""

    for sentence in sentences:
        while len(sentence) > 200:
            if current:
                chunks.append(current)
                current = ""

            chunks.append(sentence[:200])
            sentence = sentence[200:]

        if len(current) + len(sentence) + 1 <= 200:
            current = (current + " " + sentence).strip()
        else:
            if current:
                chunks.append(current)
            current = sentence

    if current:
        chunks.append(current)

    audio_parts = []

    for chunk in chunks:
        response = client.audio.speech.create(
            model="canopylabs/orpheus-v1-english",
            voice=voice,
            input=chunk,
            response_format="wav",
        )

        audio_data = response.read()
        # Correct WAV header size fields.
        audio_data = bytearray(audio_data)

        if audio_data[:4] == b"RIFF":
            audio_data[4:8] = (len(audio_data) - 8).to_bytes(4, "little")

        if audio_data[36:40] == b"data":
            data_size = len(audio_data) - 44
            audio_data[40:44] = data_size.to_bytes(4, "little")

        audio_data = bytes(audio_data)

        if not audio_data:
            raise ValueError("Speech API returned empty audio.")

        # Validate each WAV chunk.
        with wave.open(io.BytesIO(audio_data), "rb") as wav_file:
            if wav_file.getnframes() == 0:
                raise ValueError("Speech API returned an empty WAV chunk.")

        audio_parts.append(audio_data)

    if not audio_parts:
        raise ValueError("No audio chunks were generated.")

    print("Number of audio chunks:", len(audio_parts))
    print("Audio chunk sizes:", [len(part) for part in audio_parts])

    # Combine WAV chunks into one continuous WAV file.
    combined_audio = io.BytesIO()

    with wave.open(combined_audio, "wb") as output_wav:
        with wave.open(io.BytesIO(audio_parts[0]), "rb") as first_wav:
            output_wav.setparams(first_wav.getparams())

            for audio_part in audio_parts:
                with wave.open(io.BytesIO(audio_part), "rb") as chunk_wav:
                    if (
                        chunk_wav.getframerate() != first_wav.getframerate()
                        or chunk_wav.getnchannels() != first_wav.getnchannels()
                        or chunk_wav.getsampwidth() != first_wav.getsampwidth()
                    ):
                        raise ValueError("Audio chunks have incompatible WAV formats.")

                    output_wav.writeframes(
                        chunk_wav.readframes(chunk_wav.getnframes())
                    )

    return combined_audio.getvalue()
