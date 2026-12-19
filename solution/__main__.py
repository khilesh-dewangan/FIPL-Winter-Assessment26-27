
import time
import argparse
import json
from pathlib import Path

from solution.indexer import build_index
from solution.predictor import predict_ticket
from solution.evaluator import evaluate
from solution.viewer import view_prediction


def run_index(args):
    build_index()


def run_predict(args):
    input_path = Path(args.input)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    count = 0

    with open(input_path, "r", encoding="utf-8") as infile, \
         open(output_path, "w", encoding="utf-8") as outfile:

        for line_number, line in enumerate(infile, start=1):
            if not line.strip():
                continue

            try:
                ticket = json.loads(line)

                if not isinstance(ticket, dict):
                    raise ValueError("Ticket must be a JSON object")

                prediction = predict_ticket(ticket)

            except Exception as error:
                print(f"Error on line {line_number}: {error}")

                ticket_id = (
                    ticket.get("ticket_id", "T-0000")
                    if isinstance(ticket, dict)
                    else "T-0000"
                )

                prediction = {
                    "ticket_id": ticket_id,
                    "solvable_by_ai": {
                        "value": False,
                        "confidence": 0.0,
                        "reason": "Prediction failed. Human review required."
                    },
                    "clarity": {
                        "is_clear": False,
                        "missing_information": [],
                        "suggested_rewrite": None
                    },
                    "classification": {"module": "other"},
                    "requires_technical_team": False,
                    "visibility": "manual",
                    "solution": None,
                    "technical_solution": None,
                    "citations": [],
                    "confidence": 0.0,
                    "telemetry": {
                        "latency_ms": 0,
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "cost_usd": 0.0,
                        "model": "error"
                    }
                }

            outfile.write(
                json.dumps(prediction, ensure_ascii=False) + "\n"
            )
            outfile.flush()
            count += 1

            time.sleep(5)

    print(f"Predictions completed: {count}")
    print(f"Output saved to: {output_path}")


def run_evaluate(args):
    evaluate(args.gold, args.out)


def run_view(args):
    result = view_prediction(
        predictions_file=args.predictions,
        ticket_id=args.ticket_id,
        role=args.role,
        user=args.user,
        assigned_to=args.assigned_to
    )

    print(json.dumps(result, indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(
        description="AI ERP Support Ticket Assistant"
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True
    )

    index_parser = subparsers.add_parser("index")
    index_parser.add_argument("--tickets", required=True)
    index_parser.set_defaults(func=run_index)

    predict_parser = subparsers.add_parser("predict")
    predict_parser.add_argument("--input", required=True)
    predict_parser.add_argument("--output", required=True)
    predict_parser.set_defaults(func=run_predict)

    evaluate_parser = subparsers.add_parser("evaluate")
    evaluate_parser.add_argument("--gold", required=True)
    evaluate_parser.add_argument("--out", required=True)
    evaluate_parser.set_defaults(func=run_evaluate)

    view_parser = subparsers.add_parser("view")
    view_parser.add_argument("--predictions", required=True)
    view_parser.add_argument("--ticket-id", required=True)
    view_parser.add_argument(
        "--role",
        required=True,
        choices=["client", "support", "functional", "developer"]
    )
    view_parser.add_argument("--user")
    view_parser.add_argument("--assigned-to")
    view_parser.set_defaults(func=run_view)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
