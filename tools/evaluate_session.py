"""Audit actual exported results, without conflating coverage and correctness."""

import argparse
import json
from pathlib import Path
import sys
import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.precision import evaluate_ball_labels


def audit_roster(labels, rows):
    counts = dict(correct=0, wrong_identity=0, missing=0, ambiguous=0)
    details = []
    for label in labels:
        matches = [
            r
            for r in rows
            if r["frame_number"] == label["frame_number"]
            and r["bbox_x1"] <= label["x"] <= r["bbox_x2"]
            and r["bbox_y1"] <= label["y"] <= r["bbox_y2"]
        ]
        status = (
            "missing"
            if not matches
            else "ambiguous"
            if len(matches) > 1
            else (
                "correct"
                if matches[0]["roster_id"] == label["player"]
                else "wrong_identity"
            )
        )
        counts[status] += 1
        details.append(
            dict(**label, status=status, predicted=[r["roster_id"] for r in matches])
        )
    return dict(**counts, checks=len(labels), details=details)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--session", required=True)
    parser.add_argument("--ball-labels", type=Path, required=True)
    parser.add_argument("--roster-labels", type=Path)
    parser.add_argument(
        "--output", type=Path, default=Path("output/session-evaluation.json")
    )
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    response = httpx.get(f"{args.url}/api/videos/{args.session}/results", timeout=60)
    response.raise_for_status()
    result = response.json()
    labels = json.loads(args.ball_labels.read_text(encoding="utf-8"))
    labels = [
        l
        for l in labels
        if result["analysed_start_frame"]
        <= l["frame_number"]
        < result["analysed_end_frame"]
    ]
    report = dict(
        session=args.session,
        ball=evaluate_ball_labels(labels, result["ball"]),
        models=result["models"],
        warnings=result["warnings"],
    )
    if args.roster_labels:
        report["roster"] = audit_roster(
            json.loads(args.roster_labels.read_text()), result["tracking"]
        )
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
