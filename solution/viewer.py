import json


def get_ticket_view(prediction, role, user=None, assigned_to=None):
    """Return only the information the current viewer is authorized to see."""

    result = {
        "ticket_id": prediction.get("ticket_id"),
        "solvable_by_ai": prediction.get("solvable_by_ai"),
        "clarity": prediction.get("clarity"),
        "classification": prediction.get("classification"),
        "requires_technical_team": prediction.get("requires_technical_team"),
        "visibility": prediction.get("visibility"),
        "solution": prediction.get("solution"),
        "citations": prediction.get("citations", []),
        "confidence": prediction.get("confidence"),
    }

    # Technical details are visible only to the assigned developer.
    if (
        role == "developer"
        and user
        and assigned_to
        and user == assigned_to
    ):
        result["technical_solution"] = prediction.get("technical_solution")

    # Support, functional and unassigned developers get a nontechnical summary.
    elif role in ("support", "functional", "developer"):
        solution = prediction.get("solution") or {}
        result["internal_summary"] = solution.get("summary")

    return result


def view_prediction(predictions_file, ticket_id, role, user=None, assigned_to=None):
    with open(predictions_file, "r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            prediction = json.loads(line)

            if prediction.get("ticket_id") == ticket_id:
                return get_ticket_view(
                    prediction,
                    role,
                    user,
                    assigned_to
                )

    return {"error": f"Ticket {ticket_id} not found"}