"""Run Vigil on a real video: sample frames, caption them with Claude vision, index, summarise.

    uv add --optional video opencv-python-headless     # once
    uv run python scripts/caption_video.py path/to/drone_clip.mp4 --fps 1 --max-frames 90

Each sampled frame goes through perception.caption_image() (a VLM call with structured
output). The result is a caption plus detections in exactly the same schema the text
simulator produces, so the rest of the agent (memory, rules, index, Q&A) is unchanged.
Telemetry is synthesised (a slow orbit over the property) because stock clips carry none.

Writes data/video.db and data/video_results.json (captions, logs, alerts, one-sentence
summary), which the dashboard shows in the "Real video" section if present.
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import sys
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pydantic import BaseModel  # noqa: E402

from vigil import llm, perception  # noqa: E402
from vigil.agent import VigilAgent  # noqa: E402
from vigil.index import FrameIndex  # noqa: E402
from vigil.reasoner import fallback  # noqa: E402
from vigil.schema import Frame, Telemetry  # noqa: E402

DATA = Path(__file__).resolve().parent.parent / "data"


class _VideoSummary(BaseModel):
    sentence: str


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--fps", type=float, default=1.0, help="frames sampled per second of video")
    ap.add_argument("--max-frames", type=int, default=90)
    ap.add_argument("--start", default="2026-12-14T23:58:00", help="clock time assigned to the first frame")
    ap.add_argument("--zone", default="main_gate", help="zone the camera is assumed to look at")
    args = ap.parse_args()
    if not llm.enabled():
        sys.exit("Set ANTHROPIC_API_KEY (or run `ant auth login`) first: captions come from Claude vision.")
    import cv2  # imported here so the rest of the project does not need OpenCV

    cap = cv2.VideoCapture(args.video)
    native_fps = cap.get(cv2.CAP_PROP_FPS) or 25
    step = max(1, int(round(native_fps / args.fps)))
    img_dir = DATA / "video_frames"
    img_dir.mkdir(parents=True, exist_ok=True)
    db = DATA / "video.db"
    if db.exists():
        db.unlink()
    agent = VigilAgent(index=FrameIndex(db), reasoner=fallback)
    t0 = datetime.fromisoformat(args.start)
    captions, i, n = [], 0, 0
    while n < args.max_frames:
        ok, img = cap.read()
        if not ok:
            break
        if i % step == 0:
            img = cv2.resize(img, (768, int(768 * img.shape[0] / img.shape[1])))
            path = img_dir / f"frame_{n:04d}.jpg"
            cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 80])
            ts = t0 + timedelta(seconds=n / args.fps)
            ang = n / 30 * 2 * math.pi
            tel = Telemetry(ts=ts, x=round(20 + 10 * math.cos(ang), 1), y=round(40 + 10 * math.sin(ang), 1), alt_m=40,
                            heading_deg=round(math.degrees(ang) % 360), battery_pct=round(95 - n * 0.04, 1),
                            wind_mps=3.0, mode="patrol", source="drone_cam", observed_zones=[args.zone])
            f = Frame(frame_id=n + 1, ts=ts, description="", telemetry=tel, image_path=str(path))
            b64 = base64.standard_b64encode(path.read_bytes()).decode()
            res = perception.caption_image(b64, f)
            caption, dets = res if res else ("(captioning failed)", [])
            f.description = caption
            agent.perceive = lambda _f, dets=dets: dets  # noqa: E731 - use the VLM detections for this frame
            agent.process(f)
            captions.append({"frame": n + 1, "ts": ts.isoformat(), "caption": caption,
                             "objects": [d.model_dump(mode="json", include={"cls", "subtype", "color", "attributes", "activity"})
                                         for d in dets]})
            print(f"F{n + 1:03d} {ts:%H:%M:%S} {caption}")
            n += 1
        i += 1
    agent.index.write_state(agent.memory, agent.rules.alerts, agent.logs, {"source_video": Path(args.video).name})
    digest = "\n".join(f"{c['ts'][11:19]} {c['caption']}" for c in captions)
    summ = llm.structured("Summarise this security drone video in ONE sentence (max 35 words) for the property owner.",
                          digest, _VideoSummary, effort="low", max_tokens=1500)
    out = {"video": Path(args.video).name, "frames": len(captions), "summary": summ.sentence if summ else None,
           "captions": captions, "logs": [l.model_dump(mode="json") for l in agent.logs],
           "alerts": [a.model_dump(mode="json") for a in agent.rules.alerts],
           "entities": [{"id": e.entity_id, "label": e.label, "sightings": e.sightings} for e in agent.memory.entities.values()]}
    (DATA / "video_results.json").write_text(json.dumps(out, indent=1), "utf-8")
    print("\nSUMMARY:", out["summary"])


if __name__ == "__main__":
    main()
