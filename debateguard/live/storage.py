
import json
from pathlib import Path
from datetime import datetime
from uuid import uuid4


DATA_DIR = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "live_debates"
)


def save_debate(debate_log):
    """Save a completed live debate as a JSON file."""

    if not debate_log or not debate_log.get("rounds"):
        raise ValueError("Cannot save an empty debate.")

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    debate_id = uuid4().hex[:12]

    record = {
        "debate_id": debate_id,
        "timestamp": datetime.now().astimezone().isoformat(),
        "source": "live",
        **debate_log,
    }

    file_path = DATA_DIR / f"{debate_id}.json"

    with open(file_path, "w", encoding="utf-8") as file:
        json.dump(record, file, indent=4, ensure_ascii=False)

    return file_path


def load_live_debates():
    """Load all saved live debate records."""

    if not DATA_DIR.exists():
        return []

    debates = []

    for file_path in sorted(DATA_DIR.glob("*.json")):
        try:
            with open(file_path, "r", encoding="utf-8") as file:
                debates.append(json.load(file))
        except (json.JSONDecodeError, OSError):
            continue

    return debates
