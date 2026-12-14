"""One-sentence summary of a day (the "video summary" feature)."""
from __future__ import annotations

from collections import Counter

from pydantic import BaseModel

from . import llm
from .index import FrameIndex

SYSTEM = ("You write the one-sentence daily summary for a property owner, based on a security drone's log. "
          "One sentence, at most 45 words, plain English, most important thing last if it was at night. "
          "Mention routine activity briefly and any incident specifically, with times.")


class _Summary(BaseModel):
    sentence: str


def digest(index: FrameIndex, day: str) -> str:
    logs = index.logs(day=day, kind="sighting")
    alerts = index.alerts(day=day, min_rank=1)
    lines = [f"Day {day}. Sightings:"] + [f"- {l['ts'][11:16]} {l['text']}" for l in logs]
    lines += ["Alerts:"] + [f"- {a['ts'][11:16]} [{a['severity']}] {a['message']}" for a in alerts]
    return "\n".join(lines)


def fallback(index: FrameIndex, day: str) -> str:
    import json

    ents = {e["entity_id"]: e for e in index.entities()}
    segs = index.segments(day=day)
    familiar = Counter(s["label"] for s in segs
                       if len([d for d in json.loads(ents[s["entity_id"]]["days_seen"]) if d < day]) >= 2)
    routine = "; ".join(lbl for lbl, _ in familiar.most_common(3)) or "no regular visitors"
    alerts = index.alerts(day=day, min_rank=2)
    by_inc: dict[str, list[dict]] = {}
    for a in alerts:
        if a["incident_id"] and a["category"] == "security" or a["severity"] == "critical":
            by_inc.setdefault(a["incident_id"], []).append(a)
    if not by_inc:
        return f"A quiet day: routine activity only ({routine}) and no security or safety incidents."
    rank = {"medium": 2, "high": 3, "critical": 4}
    phrases = []
    for als in by_inc.values():
        first, worst = als[0], max(als, key=lambda a: rank[a["severity"]])
        for a in dict.fromkeys([first["alert_id"], worst["alert_id"]]):
            m = next(x for x in als if x["alert_id"] == a)["message"].rstrip(".")
            phrases.append(m[0].lower() + m[1:])
    first_time = min(a["ts"] for als in by_inc.values() for a in als)[11:16]
    return f"Routine activity by known visitors ({routine}) until {first_time}, then: " + "; ".join(phrases) + "."


def day_summary(index: FrameIndex, day: str, *, use_llm: bool = True) -> str:
    if use_llm:
        out = llm.structured(SYSTEM, digest(index, day), _Summary, effort="low", max_tokens=2000)
        if out is not None:
            return out.sentence
    return fallback(index, day)
