
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent

TICKETS_FILE = ROOT / "data" / "tickets" / "past_tickets.json"
MODULES_DIR = ROOT / "data" / "modules"
INDEX_FILE = ROOT / "data" / "knowledge_index.json"


def build_index():
    with open(TICKETS_FILE, "r", encoding="utf-8") as file:
        tickets = json.load(file)

    documents = []

    # Historical tickets
    for ticket in tickets:
        documents.append({
            "id": ticket["ticket_id"],
            "source_type": "ticket",
            "module": ticket.get("module") or "other",
            "text": " ".join([
                ticket.get("subject", ""),
                ticket.get("description", ""),
                ticket.get("root_cause", ""),
                ticket.get("solution", ""),
                " ".join(ticket.get("error_codes", [])),
                " ".join(ticket.get("resolution_steps", []))
            ])
        })

    # Module notes
    for file_path in MODULES_DIR.glob("*.txt"):
        module_name = file_path.stem

        with open(file_path, "r", encoding="utf-8") as file:
            content = file.read()

        documents.append({
            "id": f"MOD-{module_name.upper()}",
            "source_type": "module_note",
            "module": module_name,
            "text": content
        })

    INDEX_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(INDEX_FILE, "w", encoding="utf-8") as file:
        json.dump(documents, file, indent=2, ensure_ascii=False)

    print(f"Index created successfully: {len(documents)} documents")
    print(f"Saved at: {INDEX_FILE}")


if __name__ == "__main__":
    build_index()
