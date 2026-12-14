"""Follow-up questions: "What objects were in the video?", "Show all truck events", ...

With an API key, Claude answers using tools over the frame index (tool runner, Messages
API). Every answer must cite frame ids, so the dashboard can show the evidence. Without
a key, a small intent router answers the common questions from the same index.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field

from . import llm
from .index import FrameIndex
from .property_map import ZONES

SYSTEM = """You are Vigil, the analyst for a drone security system that watches one residential property. \
You answer the owner's questions about what the drone and dock camera saw.

Data you can query with tools (all times are local, ISO format like 2026-12-14T23:30:00):
- The demo day ("today") is the operational day 2026-12-14, which runs from 06:00 on 14 Dec to 06:00 on \
15 Dec, so "midnight" or "tonight" means around 2026-12-15T00:00. Dec 7-13 are earlier routine days the \
agent learned the property's normal pattern from.
- Zones: main_gate, driveway, garage, porch, garden, pool, shed, east_fence.
- Entities are re-identified objects with ids like V-01 (vehicle), P-03 (person), A-01 (animal), H-01 (hazard).

How to answer:
- Use the tools; never guess. If the data does not contain the answer, say so.
- Cite evidence as [F1234] (frame ids) after the claims they support.
- Lead with the direct answer in one or two sentences, then a short list if useful. Use HH:MM times.
- Distinguish what was observed from what you infer."""

MAX_ROWS = 40


def _j(rows: list[dict] | dict, keys: list[str] | None = None) -> str:
    if isinstance(rows, list):
        rows = [{k: r[k] for k in keys if k in r} if keys else r for r in rows[:MAX_ROWS]]
    return json.dumps(rows, default=str)


def make_tools(ix: FrameIndex):
    from anthropic import beta_tool

    @beta_tool
    def search_frames(query: str, start: str = "", end: str = "", limit: int = 10) -> str:
        """Full-text search over frame descriptions (what the camera reported).

        Args:
            query: words to look for, e.g. "hoodie gate" or "smoke".
            start: optional ISO start time filter, e.g. 2026-12-14T23:00:00.
            end: optional ISO end time filter.
            limit: maximum frames to return (default 10).
        """
        rows = ix.search(query, start or None, end or None, limit=min(limit, 25))
        return _j(rows, ["frame_id", "ts", "source", "observed", "description", "battery", "mode"])

    @beta_tool
    def find_object_events(object: str = "", zone: str = "", entity_id: str = "", day: str = "",
                           start: str = "", end: str = "") -> str:
        """Find stays (events) of objects: one row per entity per zone visit, with times and activities.
        Use for questions like "show all truck events" or "who was at the gate after 23:00".

        Args:
            object: object word such as truck, car, van, person, dog, cat, smoke, vehicle; or a label word like "blue".
            zone: optional zone id (main_gate, driveway, garage, porch, garden, pool, shed, east_fence).
            entity_id: optional entity id such as V-01.
            day: optional operational day YYYY-MM-DD (e.g. 2026-12-14 for today).
            start: optional ISO start time.
            end: optional ISO end time.
        """
        if object and not entity_id:
            ents = {d["entity_id"] for d in ix.detections(object, limit=5000)}
            segs = [s for s in ix.segments(day=day or None, zone=zone or None, start=start or None, end=end or None)
                    if s["entity_id"] in ents]
        else:
            segs = ix.segments(entity_id=entity_id or None, day=day or None, zone=zone or None,
                               start=start or None, end=end or None)
        for s in segs:
            fids = json.loads(s["frame_ids"])
            s["frames"] = [fids[0], fids[-1]]
        return _j(segs, ["entity_id", "label", "zone", "start", "end", "dwell_s", "activities", "frames"])

    @beta_tool
    def list_entities() -> str:
        """List every entity the agent has re-identified, with how many days and frames it was seen."""
        rows = ix.entities()
        for r in rows:
            r["days_seen"] = len(json.loads(r["days_seen"]))
        return _j(rows, ["entity_id", "cls", "label", "plate", "first_seen", "last_seen", "days_seen", "sightings"])

    @beta_tool
    def count_entries(entity_id: str, day: str = "2026-12-14") -> str:
        """Count how many times a vehicle entered through the main gate on a day, with the times.

        Args:
            entity_id: entity id, e.g. V-01.
            day: operational day YYYY-MM-DD.
        """
        segs = [s for s in ix.segments(entity_id=entity_id, day=day, zone="main_gate")
                if "entering" in s["activities"]]
        return json.dumps({"entity_id": entity_id, "day": day, "entries": len(segs),
                           "times": [s["start"] for s in segs],
                           "frames": [json.loads(s["frame_ids"])[0] for s in segs]})

    @beta_tool
    def get_alerts(day: str = "", min_severity: str = "info") -> str:
        """Alerts raised by the rule engine, with the reasoning chain and evidence frames.

        Args:
            day: optional operational day YYYY-MM-DD.
            min_severity: one of info, low, medium, high, critical.
        """
        rank = {"info": 0, "low": 1, "medium": 2, "high": 3, "critical": 4}.get(min_severity, 0)
        return _j(ix.alerts(day=day or None, min_rank=rank),
                  ["alert_id", "ts", "severity", "rule_id", "message", "why", "frame_ids", "incident_id"])

    @beta_tool
    def get_incidents() -> str:
        """Incidents (groups of related alerts) with the reasoner's assessment and recommendations."""
        incs = json.loads(ix.kv("incidents", "[]") or "[]")
        return json.dumps(incs, default=str)[:12000]

    @beta_tool
    def drone_log(start: str = "", end: str = "") -> str:
        """What the drone did and why (launches, tracking, returns to dock, skipped patrols).

        Args:
            start: optional ISO start time.
            end: optional ISO end time.
        """
        rows = [r for r in ix.logs() if r["kind"] in ("drone", "system")
                and (not start or r["ts"] >= start) and (not end or r["ts"] < end)]
        return _j(rows[-MAX_ROWS:], ["ts", "kind", "text"])

    @beta_tool
    def get_frame(frame_id: int) -> str:
        """Full record of one frame: description and telemetry.

        Args:
            frame_id: the frame number.
        """
        return json.dumps(ix.frame(frame_id), default=str)

    return [search_frames, find_object_events, list_entities, count_entries, get_alerts, get_incidents,
            drone_log, get_frame]


@dataclass
class Answer:
    text: str
    frame_ids: list[int] = field(default_factory=list)
    tool_calls: list[str] = field(default_factory=list)
    mode: str = "llm"


def _frames_in(text: str) -> list[int]:
    return sorted({int(m) for m in re.findall(r"\bF(\d+)\b", text)})


def ask(ix: FrameIndex, question: str, history: list[tuple[str, str]] | None = None) -> Answer:
    if llm.enabled():
        try:
            return _ask_llm(ix, question, history or [])
        except Exception as e:  # fall back rather than break the demo
            print(f"[vigil.qa] LLM failed, using offline answer: {type(e).__name__}: {e}")
    return offline_answer(ix, question)


def _ask_llm(ix: FrameIndex, question: str, history: list[tuple[str, str]]) -> Answer:
    context = ""
    if history:
        context = "Earlier in this conversation:\n" + "\n".join(f"Q: {q}\nA: {a[:600]}" for q, a in history[-3:]) + "\n\n"
    runner = llm.client().beta.messages.tool_runner(
        model=llm.MODEL,
        max_tokens=6000,
        system=SYSTEM,
        tools=make_tools(ix),
        messages=[{"role": "user", "content": context + question}],
        output_config={"effort": "low"},
        betas=[llm.FALLBACK_BETA],
        fallbacks="default",
        max_iterations=8,
    )
    calls: list[str] = []
    final = None
    for message in runner:
        final = message
        for block in message.content:
            if block.type == "tool_use":
                calls.append(f"{block.name}({json.dumps(block.input)[:120]})")
    if final is None or final.stop_reason == "refusal":
        return offline_answer(ix, question)
    text = "\n".join(b.text for b in final.content if b.type == "text").strip()
    return Answer(text=text or "(no answer)", frame_ids=_frames_in(text), tool_calls=calls, mode="llm")


# --------------------------------------------------------------------------- offline fallback

DAY = "2026-12-14"


def _fmt_seg(s: dict) -> str:
    fids = json.loads(s["frame_ids"])
    acts = ", ".join(json.loads(s["activities"])) or "seen"
    return f"- {s['start'][11:16]}-{s['end'][11:16]} **{s['label']}** at {s['zone_label'].lower()} ({acts}) [F{fids[0]}]"


def offline_answer(ix: FrameIndex, question: str) -> Answer:
    q = question.lower()
    out: str
    if re.search(r"what (objects|did you see|was (in|seen))|objects .*video|what.*video", q):
        segs = ix.segments(day=DAY)
        by = Counter((s["cls"], s["label"]) for s in segs)
        lines = [f"- **{lbl}** ({cls}): {n} separate sightings" for (cls, lbl), n in by.most_common()]
        first = {}
        for s in segs:
            first.setdefault(s["label"], json.loads(s["frame_ids"])[0])
        out = (f"On {DAY} the agent tracked {len(by)} distinct objects:\n" + "\n".join(lines) +
               "\n\nFirst sightings: " + ", ".join(f"{k} [F{v}]" for k, v in list(first.items())[:8]))
    elif m := re.search(r"how many times .*?(enter|come|came|arriv)", q):
        ents = ix.entities()
        words = set(re.findall(r"[a-z0-9]+", q))
        best = max(ents, key=lambda e: len(words & set(re.findall(r"[a-z0-9]+", e["label"].lower()))))
        segs = [s for s in ix.segments(entity_id=best["entity_id"], day=DAY, zone="main_gate")
                if "entering" in s["activities"]]
        out = (f"**{best['label']}** ({best['entity_id']}) entered through the main gate **{len(segs)} times** today:\n"
               + "\n".join(_fmt_seg(s) for s in segs))
    elif re.search(r"why .*(n.t|not|no) .*alert|didn.t .*alert|not alert", q):
        sup = json.loads(ix.kv("suppressed", "[]") or "[]")
        names = {e["entity_id"]: e["label"] for e in ix.entities()}
        today = [s for s in sup if s["ts"] >= DAY]
        out = ("Some rule matches were deliberately suppressed because the pattern of life says they are normal:\n" +
               "\n".join(f"- {s['ts'][11:16]} rule {s['rule_id']} matched **{names.get(s['entity_id'], s['entity_id'])}** "
                         f"at {s['zone'].replace('_', ' ')}, suppressed: {s['reason']}" for s in today)
               if today else "No alerts were suppressed today.")
    elif re.search(r"connect|related|together|same (group|people)|linked", q):
        incs = json.loads(ix.kv("incidents", "[]") or "[]")
        asms = json.loads(ix.kv("assessments", "[]") or "[]")
        big = [i for i in incs if len(i["entity_ids"]) > 1 and i["opened"] >= DAY]
        if big:
            i = big[0]
            a = [x for x in asms if x["incident_id"] == i["incident_id"]][-1]
            names = {e["entity_id"]: e["label"] for e in ix.entities()}
            out = (f"The agent grouped {', '.join(names[e] + ' (' + e + ')' for e in i['entity_ids'])} into one "
                   f"incident ({i['incident_id']}) because they were at the same place within minutes of each other.\n\n"
                   f"**{a['headline']}**: {a['narrative']}\n\nEvidence: "
                   + ", ".join("[" + f + "]" for f in a["linked_evidence"][:6]))
        else:
            out = "No incident today involved more than one entity."
    elif zone := next((z for z in ZONES if z.replace("_", " ") in q or z.split("_")[0] in q.split()), None):
        segs = ix.segments(day=DAY, zone=zone)
        out = f"Activity at {zone.replace('_', ' ')} today:\n" + "\n".join(_fmt_seg(s) for s in segs[:20])
        al = [a for a in ix.alerts(day=DAY, min_rank=2) if a["zone"] == zone]
        if al:
            out += "\n\nAlerts there:\n" + "\n".join(f"- {a['ts'][11:16]} {a['message']}" for a in al)
    elif re.search(r"alert|incident|suspicious|threat|danger|unusual|wrong|worried|midnight|night", q):
        al = ix.alerts(day=DAY, min_rank=2)
        out = (ix.kv("summary") or "") + "\n\nAlerts today (medium and above):\n" + "\n".join(
            f"- {a['ts'][11:16]} **{a['severity'].upper()}** {a['message']} [F{json.loads(a['frame_ids'])[0]}]" for a in al)
    elif re.search(r"summar|what happened|overview|recap", q):
        out = (ix.kv("summary") or "") + "\n\nKey alerts:\n" + "\n".join(
            f"- {a['ts'][11:16]} {a['message']}" for a in ix.alerts(day=DAY, min_rank=3))
    elif m := re.search(r"(?:show|list|all|find)\b.*?\b([a-z]+?)s? (?:events|sightings)|\b(truck|car|van|person|people|dog|cat|smoke|vehicle)s?\b", q):
        term = next(g for g in m.groups() if g)
        ents = {d["entity_id"] for d in ix.detections(term, limit=5000)}
        segs = [s for s in ix.segments() if s["entity_id"] in ents]
        today = [s for s in segs if s["op_day"] == DAY]
        out = (f"Found {len(segs)} {term} events across all days ({len(today)} today). Today's:\n"
               + "\n".join(_fmt_seg(s) for s in today[:25]))
    else:
        rows = ix.search(question, limit=8)
        out = ("Most relevant frames:\n" + "\n".join(f"- {r['ts'][5:16]} [F{r['frame_id']}] {r['description']}" for r in rows)
               if rows else "I could not find anything matching that in the index.")
    return Answer(text=out + "\n\n_(offline mode: answered by the rule-based router, no LLM)_",
                  frame_ids=_frames_in(out)[:12], mode="offline")
