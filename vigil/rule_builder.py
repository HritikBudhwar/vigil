"""Plain-English rules -> validated Rule objects -> backtest on the frame index.

"Alert me if anyone is near the pool after 10pm" becomes a presence rule on person/pool
with a 22:00-06:00 window, and is replayed over every stored stay so the owner sees how
often it *would* have fired before switching it on.
"""
from __future__ import annotations

import json
import re
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

from . import llm
from .index import FrameIndex
from .property_map import ZONES
from .rules import Rule

ZONE_IDS = list(ZONES)


class _CompiledRule(BaseModel):
    name: str = Field(description="short rule name")
    type: Literal["presence", "dwell", "activity"]
    category: Literal["security", "safety"]
    severity: Literal["info", "low", "medium", "high", "critical"]
    cls: Literal["person", "vehicle", "animal", "hazard"]
    zones: list[str] = Field(description=f"subset of {ZONE_IDS}, or empty list for anywhere")
    start_time: str | None = Field(description="HH:MM local start of the active window, null if always active")
    end_time: str | None = Field(description="HH:MM local end of the active window, null if always active")
    min_dwell_s: int = Field(description="for dwell rules: seconds the object must stay; else 0")
    activities: list[str] = Field(description="for activity rules: e.g. climbing, trying the latch; else empty")
    unless_familiar: bool = Field(description="true if known/regular visitors should not trigger it")
    message: str = Field(description="alert text using placeholders {label} {zone} {time}")


SYSTEM = (f"Convert the property owner's request into one alert rule for a drone security agent. Zones are "
          f"{ZONE_IDS}. Use 'presence' for 'anyone at X', 'dwell' for 'stays/loiters longer than', 'activity' for "
          f"specific actions. If the owner gives no time, the rule is always active.")


def compile_rule(text: str) -> tuple[Rule, str]:
    out = llm.structured(SYSTEM, text, _CompiledRule, effort="low", max_tokens=3000)
    if out is not None:
        zones = [z for z in out.zones if z in ZONES] or "any"
        when = [out.start_time, out.end_time] if out.start_time and out.end_time else "any"
        rule = Rule(id="U1", name=out.name, type=out.type, category=out.category, severity=out.severity,
                    cls=out.cls, zones=zones, when=when, min_dwell_s=out.min_dwell_s, activities=out.activities,
                    unless="familiar" if out.unless_familiar else None, message=out.message)
        return rule, "llm"
    return _compile_offline(text), "offline"


def _hhmm(h: str, ampm: str | None) -> str:
    hour = int(h)
    if ampm == "pm" and hour < 12:
        hour += 12
    if ampm == "am" and hour == 12:
        hour = 0
    return f"{hour:02d}:00"


def _compile_offline(text: str) -> Rule:
    q = text.lower()
    cls = ("vehicle" if re.search(r"car|vehicle|truck|van", q) else "animal" if re.search(r"animal|dog|cat", q)
           else "hazard" if re.search(r"smoke|fire", q) else "person")
    zones = [z for z in ZONES if z.replace("_", " ") in q or z.split("_")[0] in q] or "any"
    when: str | list[str] = "any"
    if m := re.search(r"after (\d{1,2})\s*(am|pm)?", q):
        when = [_hhmm(m.group(1), m.group(2) or "pm"), "06:00"]
    elif "night" in q:
        when = "night"
    dwell = 0
    if m := re.search(r"(?:more than|longer than|over) (\d+)\s*min", q):
        dwell = int(m.group(1)) * 60
    return Rule(id="U1", name=text.strip().capitalize()[:60], type="dwell" if dwell else "presence",
                category="safety" if cls == "hazard" else "security", severity="medium", cls=cls, zones=zones,
                when=when, min_dwell_s=dwell, message="{label} at {zone}, {time}.")


def backtest(rule: Rule, ix: FrameIndex) -> list[dict]:
    """Replay the rule over every stored stay (all days in the index)."""
    hits = []
    for s in ix.segments(cls=rule.cls):
        start = datetime.fromisoformat(s["start"])
        acts = json.loads(s["activities"])
        if not rule.zone_ok(s["zone"]) or not rule.time_ok(start):
            continue
        if rule.type == "dwell" and s["dwell_s"] < rule.min_dwell_s:
            continue
        if rule.type == "activity" and not set(acts) & set(rule.activities):
            continue
        hits.append({"day": s["op_day"], "time": s["start"][11:16], "entity": f"{s['label']} ({s['entity_id']})",
                     "zone": s["zone_label"], "dwell": f"{int(s['dwell_s'])} s", "activities": ", ".join(acts),
                     "frame": json.loads(s["frame_ids"])[0]})
    return hits
