"""Replay downstream analysis using saved detections; run with the server stopped.

This evaluates association changes without rerunning expensive player inference.
Ball inference, pose, metrics, overlays and browser encoding still run normally.
"""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipeline import analyse
from src.web_api import get_session, output_dir, persist, video_path, write_reviews


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True)
    parser.add_argument(
        "--fresh-players",
        action="store_true",
        help="Rerun player inference instead of replaying captured detections",
    )
    args = parser.parse_args()
    state = get_session(args.session)
    output = output_dir(state)
    manifest = json.loads((output / "analysis_manifest.json").read_text())
    for name in ("calibration", "settings", "roster"):
        if manifest[name] != state[name]:
            raise ValueError("Session inputs changed; run fresh player inference.")
    rows = (
        None
        if args.fresh_players
        else json.loads((output / "player_candidates.json").read_text())
    )
    state["results"] = analyse(
        video_path(state),
        output,
        state["calibration"],
        state["settings"],
        state["roster"],
        state["metadata"],
        lambda p, m: print(f"{p:.0%} {m}", flush=True),
        player_rows=rows,
    )
    write_reviews(state)
    state["job"] = dict(
        state="done", progress=1, message="Analysis replay complete", kind="analysis"
    )
    persist(state)
    print(
        json.dumps(
            {k: state["results"][k] for k in ("players", "warnings", "models")},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
