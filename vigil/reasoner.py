"""Slow path: turn an incident into an assessment a person can act on.

Runs only when an incident opens or escalates, which is a handful of times a day rather
than once per frame. Builds an evidence packet from memory (the entities involved, their
history on previous days, everything else that happened nearby in the last 45 minutes,
drone state) and asks Claude to connect the dots. Every claim must cite frame ids.
Without an API key a deterministic template produces the same structure.
"""
from __future__ import annotations

from datetime import timedelta
from typing import Literal, TYPE_CHECKING

from pydantic import BaseModel

from . import llm
from .property_map import near, op_day, zone_label
from .schema import SEVERITY_RANK, Assessment, Incident

if TYPE_CHECKING:
    from .agent import VigilAgent

SYSTEM = """You are the reasoning module of Vigil, a security agent that watches one residential property \
through a docked drone and the dock's fixed camera.

You receive an incident: the alerts raised by the deterministic rule engine, the entities involved \
with their history on previous days (the property's pattern of life), other activity on the property \
around the same time, and the drone's state.

Your job:
- Explain what is most likely happening, connecting events over time (e.g. a vehicle that scouted \
the gate and a person who appeared minutes later).
- Judge the threat level, and say what would make this a false alarm.
- Recommend concrete, proportionate actions for the owner or guard, and for the drone.

Rules:
- Use only the evidence given. Cite frames as F<number> for every factual claim.
- Do not invent identities, plate numbers or intentions that are not in the evidence.
- The drone is controlled by a deterministic safety policy. You recommend; you do not command.
- Be brief: the headline is one line, the narrative 2-4 sentences."""


class _LLMAssessment(BaseModel):
    headline: str
    narrative: str
    threat_level: Literal["low", "medium", "high", "critical"]
    confidence: float
    linked_evidence: list[str]
    recommended_actions: list[str]
    false_alarm_check: str


def evidence_packet(agent: "VigilAgent", inc: Incident) -> str:
    mem, rules = agent.memory, agent.rules
    alerts = [a for a in rules.alerts if a.alert_id in inc.alert_ids]
    now = max(a.ts for a in alerts)
    day = op_day(now)
    lines = [f"INCIDENT {inc.incident_id}, opened {inc.opened:%Y-%m-%d %H:%M}, current severity {inc.severity}",
             "", "ALERTS (rule engine):"]
    for a in alerts:
        lines.append(f"- {a.ts:%H:%M:%S} [{a.severity}] {a.rule_id} {a.title}: {a.message} "
                     f"frames {', '.join('F%d' % f for f in a.frame_ids[:6])}")
        lines += [f"    why: {w}" for w in a.why]
    lines += ["", "ENTITIES INVOLVED:"]
    for eid in inc.entity_ids:
        e = mem.entities[eid]
        prior = mem.prior_days(eid, day)
        lines.append(f"- {eid}: {e.label}; first seen {e.first_seen:%Y-%m-%d %H:%M}; seen on {len(prior)} previous "
                     f"days; plate {e.plate or 'unknown'}; attributes {e.attributes}")
        for s in mem.segments_for(eid)[-8:]:
            lines.append(f"    {s.start:%m-%d %H:%M:%S}-{s.end:%H:%M:%S} at {zone_label(s.zone).lower()}: "
                         f"{', '.join(s.activities) or 'seen'} (frames F{s.frame_ids[0]}..F{s.frame_ids[-1]})")
    lines += ["", "OTHER ACTIVITY ON THE PROPERTY IN THE LAST 45 MINUTES:"]
    others = [s for s in mem.recent_segments(now, timedelta(minutes=45)) if s.entity_id not in inc.entity_ids]
    for s in others[-12:]:
        e = mem.entities[s.entity_id]
        rel = " (near this incident)" if any(near(s.zone, z) for z in inc.zones) else ""
        lines.append(f"- {s.start:%H:%M}-{s.end:%H:%M} {e.label} ({s.entity_id}) at {zone_label(s.zone).lower()}"
                     f"{rel}: {', '.join(s.activities) or 'seen'}; seen on {len(mem.prior_days(s.entity_id, day))} "
                     f"previous days (F{s.frame_ids[0]})")
    if not others:
        lines.append("- none")
    f = agent.last_frame
    if f is not None:
        t = f.telemetry
        lines += ["", f"DRONE NOW: mode {t.mode}, battery {t.battery_pct}%, wind {t.wind_mps} m/s, "
                      f"camera {t.source} on {t.observed_zones}"]
    recent_cmds = [c for c, ok, note in agent.commands if now - c.ts <= timedelta(minutes=30)]
    for c in recent_cmds[-5:]:
        lines.append(f"- {c.ts:%H:%M:%S} drone {c.command}: {c.reason}")
    return "\n".join(lines)


def assess(agent: "VigilAgent", inc: Incident) -> Assessment:
    packet = evidence_packet(agent, inc)
    out = llm.structured(SYSTEM, packet, _LLMAssessment, effort="medium")
    if out is not None:
        return Assessment(**{**out.model_dump(), "confidence": min(1.0, max(0.0, out.confidence))}, source="llm")
    return fallback(agent, inc)


ACTIONS = {
    "R1": ["Ask the on-site guard to check the main gate with a torch", "Keep the drone tracking with the spotlight on",
           "Save the clip of the incident frames as evidence"],
    "R2": ["Check the live view; if not expected, call the guard"],
    "R3": ["Dispatch the guard to the restricted area", "Sound the siren / two-way speaker warning"],
    "R4": ["Note the vehicle's plate and description for a police report if it returns",
           "Keep the gate camera and drone on standby"],
    "R5": ["Call the fire service (101 / 112) now", "Wake the household; keep people away from the shed",
           "Keep the drone overhead to monitor spread (it can fly through smoke briefly, not through fire)"],
    "R6": ["Treat as attempted entry: call the guard and, if it continues, the police (112)",
           "Use the drone speaker to warn the person they are being recorded"],
    "S1": ["Plan a battery hand-off: dock camera covers the gate while the drone recharges"],
    "S2": ["Return the drone to the dock now"],
    "S3": ["Hold drone launches until wind drops below 12 m/s; rely on the dock camera"],
}


def fallback(agent: "VigilAgent", inc: Incident) -> Assessment:
    mem = agent.memory
    alerts = [a for a in agent.rules.alerts if a.alert_id in inc.alert_ids]
    top = max(alerts, key=lambda a: SEVERITY_RANK[a.severity])
    people = [mem.entities[e] for e in inc.entity_ids if mem.entities[e].cls == "person"]
    vehicles = [mem.entities[e] for e in inc.entity_ids if mem.entities[e].cls == "vehicle"]
    parts = [f"{a.ts:%H:%M} {a.message}" for a in alerts[:5]]
    narrative = " ".join(parts)
    if people and vehicles:
        v, p = vehicles[0], people[0]
        v_last = max(s.end for s in mem.segments_for(v.entity_id))
        p_first = min(s.start for s in mem.segments_for(p.entity_id) if s.start >= inc.opened - timedelta(hours=1))
        gap = (p_first - v_last).total_seconds() / 60
        if -5 <= gap <= 15:
            narrative += (f" The {p.label.lower()} appeared {abs(gap):.0f} min after the {v.label} was last at the "
                          "gate, so they are probably connected.")
    actions: list[str] = []
    for a in alerts:
        for act in ACTIONS.get(a.rule_id, []):
            if act not in actions:
                actions.append(act)
    unknown = [mem.entities[e].label for e in inc.entity_ids
               if not mem.prior_days(e, op_day(top.ts)) and mem.entities[e].cls != "hazard"]
    hazards = [mem.entities[e] for e in inc.entity_ids if mem.entities[e].cls == "hazard"]
    if hazards:
        h = hazards[0]
        segs = mem.segments_for(h.entity_id)
        fa = (f"{h.label} was seen in {h.sightings} frames over {(h.last_seen - h.first_seen).seconds // 60} min"
              + (" and re-confirmed after the drone relaunched" if len(segs) > 1 else "")
              + "; a single frame could be fog or dust, persistence makes that unlikely.")
    elif not inc.entity_ids:
        fa = "Drone telemetry reading, not a camera detection; cross-check with a local weather or health feed."
    elif unknown:
        fa = (f"Not seen on any previous day: {', '.join(unknown)}. No delivery or visit is expected at this hour "
              "in the learned pattern of life.")
    else:
        fa = "All entities involved are known to the property; check for an expected visit before escalating."
    level = {"medium": "medium", "high": "high", "critical": "critical"}.get(inc.severity, "low")
    frames = sorted({f for a in alerts for f in a.frame_ids})[:8]
    return Assessment(headline=f"{top.title} at {zone_label(top.zone).lower() if top.zone else 'the drone'}, "
                               f"{top.ts:%H:%M}",
                      narrative=narrative, threat_level=level, confidence=0.6,  # type: ignore[arg-type]
                      linked_evidence=[f"F{f}" for f in frames], recommended_actions=actions[:5],
                      false_alarm_check=fa, source="fallback")
