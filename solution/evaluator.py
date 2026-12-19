
import json
import argparse
from pathlib import Path

from solution.predictor import predict_ticket


def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def get_bool(value, key=None):
    """Read either a Boolean or an object containing a Boolean."""
    if isinstance(value, bool):
        return value

    if isinstance(value, dict) and key:
        return bool(value.get(key, False))

    return False


def calculate_f1(gold_values, predicted_values):
    tp = sum(g and p for g, p in zip(gold_values, predicted_values))
    fp = sum((not g) and p for g, p in zip(gold_values, predicted_values))
    fn = sum(g and (not p) for g, p in zip(gold_values, predicted_values))

    denominator = (2 * tp) + fp + fn

    if denominator == 0:
        return 1.0

    return (2 * tp) / denominator


def evaluate(gold_path, output_path):
    records = load_json(gold_path)

    if isinstance(records, dict):
        records = records.get("tickets", [])

    gold_solvable = []
    predicted_solvable = []
    gold_unclear = []
    predicted_unclear = []
    gold_technical = []
    predicted_technical = []

    citation_hits = 0
    citation_eligible = 0
    total_cost = 0.0

    for index, record in enumerate(records, start=1):
        ticket = record["input"]
        gold = record["gold"]

        print(f"Evaluating ticket {index}/{len(records)}...")

        prediction = predict_ticket(ticket)

        # Solvability
        gold_solvable.append(
            get_bool(gold.get("solvable_by_ai"), "value")
        )
        predicted_solvable.append(
            get_bool(prediction.get("solvable_by_ai"), "value")
        )

        # Clarity: unclear is the positive class
        gold_is_clear = get_bool(gold.get("clarity"), "is_clear")
        predicted_is_clear = get_bool(
            prediction.get("clarity"), "is_clear"
        )

        gold_unclear.append(not gold_is_clear)
        predicted_unclear.append(not predicted_is_clear)

        # Technical routing
        gold_technical.append(
            get_bool(gold.get("requires_technical_team"))
        )
        predicted_technical.append(
            get_bool(prediction.get("requires_technical_team"))
        )

        # Citation hit rate
        relevant_ids = set(gold.get("relevant_source_ids", []))

        if relevant_ids:
            citation_eligible += 1

            predicted_ids = {
                item["id"]
                for item in prediction.get("citations", [])
                if isinstance(item, dict) and "id" in item
            }

            if relevant_ids.intersection(predicted_ids):
                citation_hits += 1

        # Cost
        total_cost += float(
            prediction.get("telemetry", {}).get("cost_usd", 0.0)
        )

    count = len(records)

    metrics = {
        "schema_version": "1.0",
        "candidate_name": "Khilesh",
        "dataset": "practice_tickets.json",
        "n_tickets": count,
        "metrics": {
            "solvability_accuracy": round(
                sum(
                    g == p
                    for g, p in zip(gold_solvable, predicted_solvable)
                ) / count, 4
            ) if count else 0.0,

            "clarity_f1": round(
                calculate_f1(gold_unclear, predicted_unclear), 4
            ),

            "technical_routing_f1": round(
                calculate_f1(gold_technical, predicted_technical), 4
            ),

            "citation_hit_rate": round(
                citation_hits / citation_eligible, 4
            ) if citation_eligible else 0.0,

            "avg_cost_usd_per_ticket": round(
                total_cost / count, 4
            ) if count else 0.0
        }
    }

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    print("\nEvaluation completed.")
    print(json.dumps(metrics, indent=2))
    print(f"\nMetrics saved to: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold", required=True)
    parser.add_argument("--out", required=True)

    args = parser.parse_args()
    evaluate(args.gold, args.out)
