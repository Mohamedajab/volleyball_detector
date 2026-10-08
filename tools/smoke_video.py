"""Exercise the real HTTP pipeline with explicit human-located player anchors."""

import argparse
import json
from pathlib import Path
import time
import httpx


def points(value):
    return [list(map(float, p.split(","))) for p in value.split(";")]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--corners", type=points, required=True)
    parser.add_argument("--players", type=points, required=True)
    parser.add_argument("--net", type=points, default=[])
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--seconds", type=float, default=2)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--report", type=Path, default=Path("output/site-smoke.json"))
    args = parser.parse_args()
    with httpx.Client(base_url=args.url, timeout=180) as client:
        with args.video.open("rb") as file:
            response = client.post(
                "/api/videos", files={"file": (args.video.name, file, "video/mp4")}
            )
        response.raise_for_status()
        session = response.json()
        base = "/api/videos/" + session["id"]
        print("Session:", session["id"], flush=True)
        response = client.put(
            base + "/calibration",
            json=dict(
                frame_number=args.frame,
                corners=args.corners,
                net_points=args.net,
                net_height_m=2.43,
            ),
        )
        response.raise_for_status()
        settings = dict(
            player_model="yolo26s.pt",
            confidence=0.35,
            ball_confidence=0.2,
            tiled_ball=True,
            tracker="botsort",
            duration_seconds=args.seconds,
        )

        def job(kind):
            response = client.post(base + "/jobs/" + kind, json=settings)
            response.raise_for_status()
            deadline = time.monotonic() + 1800
            previous = ""
            while time.monotonic() < deadline:
                status = client.get(base).json()["job"]
                message = (
                    f"{kind} {round(status['progress'] * 100)}% {status['message']}"
                )
                if message != previous:
                    print(message, flush=True)
                    previous = message
                if status["state"] == "done":
                    return
                if status["state"] in ("error", "cancelled"):
                    raise RuntimeError(status["message"])
                time.sleep(3)
            raise TimeoutError("Analysis did not complete within 30 minutes.")

        job("preview")
        preview = client.get(base + "/preview").json()
        rows = [r for r in preview if r["frame_number"] == args.frame]
        selected = []
        for x, y in args.players:
            hits = [
                r
                for r in rows
                if r["bbox_x1"] <= x <= r["bbox_x2"]
                and r["bbox_y1"] <= y <= r["bbox_y2"]
            ]
            if not hits:
                raise RuntimeError(f"No player detected at human anchor {x, y}.")
            row = min(
                hits,
                key=lambda r: (
                    (r["bbox_x2"] - r["bbox_x1"]) * (r["bbox_y2"] - r["bbox_y1"])
                ),
            )
            selected.append(row["track_id"])
        assert len(set(selected)) == 6, "Anchors must identify six different people."
        response = client.put(
            base + "/roster", json=dict(frame_number=args.frame, track_ids=selected)
        )
        response.raise_for_status()
        job("analysis")
        result = client.get(base + "/results").json()
        assert len(result["players"]) == 6
        for name in [
            "annotated_video.mp4",
            "player_tracking.csv",
            "top_down_court.png",
            "reviewed_stat_sheet.csv",
        ]:
            response = client.get(
                base + "/files/" + name, headers={"Range": "bytes=0-1023"}
            )
            assert response.status_code in (200, 206) and response.content, name
        report = dict(
            session_id=session["id"],
            video=args.video.name,
            selected_ids=selected,
            players=result["players"],
            ball_frames=len(result["ball"]),
            contacts=len(result["contacts"]),
            warnings=result["warnings"],
        )
        report["models"] = result["models"]
        args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
