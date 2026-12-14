"""Rule engine: the fast, deterministic alerting path.

Rules are data (rules.yaml), so they can be read, edited, generated from plain English
(see rule_builder.py) and backtested against the frame index.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, time, timedelta
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

from .memory import EntityMemory
from .property_map import NIGHT_END, NIGHT_START, ZONES, is_night, op_day, zone_label
from .schema import Alert, Detection, Frame, Segment, Severity

RULES_PATH = Path(__file__).with_name("rules.yaml")


class Rule(BaseModel):
    id: str
    name: str
    type: Literal["presence", "dwell", "activity", "repeat_visit", "telemetry", "unusual_time"]
    category: Literal["security", "safety"]
    severity: Severity
    cls: str | None = None
    zones: list[str] | Literal["any"] = "any"
    when: Literal["night", "day", "any"] | list[str] = "any"
    min_dwell_s: int = 0
    activities: list[str] = Field(default_factory=list)
    min_count: int = 2
    window_s: int = 1800
    field: str | None = None
    op: Literal["<", ">"] | None = None
    value: float | None = None
    require_airborne: bool = False
    unless: Literal["familiar", "routine"] | None = None
    cooldown_s: int = 1800
    message: str
    enabled: bool = True

    def zone_ok(self, zone: str | None) -> bool:
        return self.zones == "any" or zone in self.zones

    def time_ok(self, ts: datetime) -> bool:
        if self.when == "any":
            return True
        if self.when == "night":
            return is_night(ts)
        if self.when == "day":
            return not is_night(ts)
        start, end = (time.fromisoformat(t) for t in self.when)
        t = ts.time()
        return start <= t < end if start <= end else (t >= start or t < end)

    def describe_when(self) -> str:
        if self.when == "night":
            return f"night ({NIGHT_START:%H:%M}-{NIGHT_END:%H:%M})"
        if isinstance(self.when, list):
            return f"between {self.when[0]} and {self.when[1]}"
        return self.when


def load_rules(path: Path = RULES_PATH) -> list[Rule]:
    raw = yaml.safe_load(path.read_text("utf-8"))
    return [Rule.model_validate(r) for r in raw["rules"]]


@dataclass
class Suppressed:
    ts: datetime
    rule_id: str
    entity_id: str
    zone: str
    reason: str


@dataclass
class RuleContext:
    frame: Frame
    detections: list[Detection]
    new_segments: list[Segment]
    memory: EntityMemory


def _fmt_dwell(s: float) -> str:
    m, s = divmod(int(s), 60)
    return f"{m} min {s:02d} s" if m else f"{s} s"


@dataclass
class RuleEngine:
    rules: list[Rule] = field(default_factory=load_rules)
    alerts: list[Alert] = field(default_factory=list)
    suppressed: list[Suppressed] = field(default_factory=list)
    _last_fired: dict[tuple, datetime] = field(default_factory=dict)
    _telemetry_active: dict[str, bool] = field(default_factory=dict)
    _counter: int = 0

    # ------------------------------------------------------------------ helpers
    def _cool(self, key: tuple, now: datetime, cooldown_s: int) -> bool:
        last = self._last_fired.get(key)
        return last is None or (now - last).total_seconds() >= cooldown_s

    def _suppress(self, rule: Rule, mem: EntityMemory, entity_id: str, zone: str, now: datetime) -> str | None:
        if rule.unless == "familiar" and mem.familiar(entity_id, now):
            days = len(mem.prior_days(entity_id, op_day(now)))
            return f"familiar entity (seen on {days} previous days)"
        if rule.unless == "routine":
            rd = mem.routine_days(entity_id, zone, now)
            if len(rd) >= 2:
                usual = ", ".join(mem.usual_times(entity_id, zone)[-4:])
                return f"routine: seen at {zone_label(zone).lower()} around this time on {len(rd)} previous days (usual times {usual})"
        return None

    def _fire(self, rule: Rule, now: datetime, *, zone: str | None, entity_ids: list[str], frame_ids: list[int],
              why: list[str], fmt: dict, anomaly: float = 0.0) -> Alert:
        self._counter += 1
        fmt = {"zone": zone_label(zone).lower() if zone else "", "time": now.strftime("%H:%M"), **fmt}
        msg = rule.message.format(**fmt)
        msg = msg[0].upper() + msg[1:]
        a = Alert(alert_id=f"AL-{self._counter:04d}", ts=now, rule_id=rule.id, category=rule.category,
                  severity=rule.severity, title=rule.name, message=msg, zone=zone, entity_ids=entity_ids,
                  frame_ids=frame_ids, why=why, anomaly=anomaly)
        self.alerts.append(a)
        return a

    # ------------------------------------------------------------------ evaluation
    def evaluate(self, ctx: RuleContext) -> list[Alert]:
        out: list[Alert] = []
        now, mem, tel = ctx.frame.ts, ctx.memory, ctx.frame.telemetry
        for rule in self.rules:
            if not rule.enabled:
                continue
            if rule.type == "telemetry":
                out += self._telemetry(rule, ctx)
                continue
            if not rule.time_ok(now):
                continue
            if rule.type in ("presence", "activity"):
                for d in ctx.detections:
                    if d.cls != rule.cls or not rule.zone_ok(d.zone) or d.entity_id is None:
                        continue
                    if rule.type == "activity" and d.activity not in rule.activities:
                        continue
                    key = (rule.id, d.entity_id)
                    if not self._cool(key, now, rule.cooldown_s):
                        continue
                    if (reason := self._suppress(rule, mem, d.entity_id, d.zone, now)) is not None:
                        self._last_fired[key] = now  # don't re-log the same suppression every frame
                        self.suppressed.append(Suppressed(now, rule.id, d.entity_id, d.zone, reason))
                        continue
                    ent = mem.entities[d.entity_id]
                    anomaly, anomaly_why = mem.anomaly(d.entity_id, d.zone, now)
                    why = [f"{ent.label} ({ent.entity_id}) seen at {zone_label(d.zone).lower()}: \"{d.text}\"",
                           f"Time {now:%H:%M} is within the rule window: {rule.describe_when()}",
                           f"Pattern of life: {anomaly_why}"]
                    if rule.type == "activity":
                        why.insert(1, f"Activity '{d.activity}' is on the tamper list")
                    self._last_fired[key] = now
                    out.append(self._fire(rule, now, zone=d.zone, entity_ids=[d.entity_id], frame_ids=[d.frame_id],
                                          why=why, anomaly=anomaly,
                                          fmt={"label": ent.label, "activity": d.activity or ""}))
            elif rule.type == "dwell":
                for seg in mem.active_segments(now):
                    ent = mem.entities[seg.entity_id]
                    if ent.cls != rule.cls or not rule.zone_ok(seg.zone) or seg.end != now:
                        continue
                    if seg.dwell_s < rule.min_dwell_s:
                        continue
                    key = (rule.id, seg.seg_id)
                    if key in self._last_fired:
                        continue
                    self._last_fired[key] = now
                    if (reason := self._suppress(rule, mem, seg.entity_id, seg.zone, now)) is not None:
                        self.suppressed.append(Suppressed(now, rule.id, seg.entity_id, seg.zone, reason))
                        continue
                    anomaly, anomaly_why = mem.anomaly(seg.entity_id, seg.zone, now)
                    why = [f"{ent.label} ({ent.entity_id}) has stayed at {zone_label(seg.zone).lower()} for "
                           f"{_fmt_dwell(seg.dwell_s)} (threshold {_fmt_dwell(rule.min_dwell_s)})",
                           f"Observed activity: {', '.join(seg.activities) or 'none recorded'}",
                           f"Time {now:%H:%M} is within the rule window: {rule.describe_when()}",
                           f"Pattern of life: {anomaly_why}"]
                    out.append(self._fire(rule, now, zone=seg.zone, entity_ids=[seg.entity_id],
                                          frame_ids=seg.frame_ids[-6:], why=why, anomaly=anomaly,
                                          fmt={"label": ent.label, "dwell": _fmt_dwell(seg.dwell_s)}))
            elif rule.type == "repeat_visit":
                for seg in ctx.new_segments:
                    ent = mem.entities[seg.entity_id]
                    if ent.cls != rule.cls or not rule.zone_ok(seg.zone):
                        continue
                    window = [s for s in mem.segments_for(seg.entity_id)
                              if s.zone == seg.zone and (now - s.start).total_seconds() <= rule.window_s]
                    if len(window) < rule.min_count:
                        continue
                    key = (rule.id, seg.entity_id)
                    if not self._cool(key, now, rule.window_s):
                        continue
                    self._last_fired[key] = now
                    if (reason := self._suppress(rule, mem, seg.entity_id, seg.zone, now)) is not None:
                        self.suppressed.append(Suppressed(now, rule.id, seg.entity_id, seg.zone, reason))
                        continue
                    anomaly, anomaly_why = mem.anomaly(seg.entity_id, seg.zone, now)
                    times = ", ".join(s.start.strftime("%H:%M") for s in window)
                    why = [f"{ent.label} ({ent.entity_id}) seen at {zone_label(seg.zone).lower()} {len(window)} "
                           f"separate times within {rule.window_s // 60} min (at {times})",
                           f"Pattern of life: {anomaly_why}"]
                    if ent.plate:
                        why.append(f"Plate read by drone: {ent.plate}")
                    out.append(self._fire(rule, now, zone=seg.zone, entity_ids=[seg.entity_id],
                                          frame_ids=[f for s in window for f in s.frame_ids[:2]], why=why,
                                          anomaly=anomaly, fmt={"label": ent.label, "count": len(window)}))
            elif rule.type == "unusual_time":
                for seg in ctx.new_segments:
                    ent = mem.entities[seg.entity_id]
                    if ent.cls != rule.cls or not rule.zone_ok(seg.zone) or not mem.familiar(seg.entity_id, now):
                        continue
                    if mem.is_routine(seg.entity_id, seg.zone, now):
                        continue
                    key = (rule.id, seg.entity_id)
                    if not self._cool(key, now, rule.cooldown_s):
                        continue
                    self._last_fired[key] = now
                    usual = ", ".join(mem.usual_times(seg.entity_id, seg.zone, before_day=None)[:6])
                    why = [f"{ent.label} ({ent.entity_id}) is familiar (seen on {len(ent.days_seen)} days)",
                           f"But it is not usually at {zone_label(seg.zone).lower()} around {now:%H:%M}; usual times: {usual}",
                           "Informational only: a known vehicle at an odd hour is worth noting, not alarming"]
                    out.append(self._fire(rule, now, zone=seg.zone, entity_ids=[seg.entity_id],
                                          frame_ids=seg.frame_ids[:2], why=why, anomaly=0.6,
                                          fmt={"label": ent.label}))
        return out

    def _telemetry(self, rule: Rule, ctx: RuleContext) -> list[Alert]:
        tel = ctx.frame.telemetry
        v = float(getattr(tel, rule.field or ""))
        cond = (v < rule.value) if rule.op == "<" else (v > rule.value)  # type: ignore[operator]
        if rule.require_airborne and not tel.airborne:
            cond = False
        was = self._telemetry_active.get(rule.id, False)
        self._telemetry_active[rule.id] = cond
        if not cond or was:
            return []
        why = [f"Telemetry {rule.field} = {v} ({rule.op} {rule.value})",
               f"Drone mode: {tel.mode}, battery {tel.battery_pct}%, wind {tel.wind_mps} m/s"]
        zone = tel.observed_zones[0] if tel.observed_zones and tel.source == "drone_cam" else None
        return [self._fire(rule, ctx.frame.ts, zone=zone, entity_ids=[], frame_ids=[ctx.frame.frame_id], why=why,
                           fmt={"value": round(v, 1), "label": "drone"})]


def backtest(rule: Rule, memory: EntityMemory) -> list[dict]:
    """Replay a (presence/dwell/activity) rule over every stored segment. Used by the rule builder."""
    hits = []
    for seg in memory.segments:
        ent = memory.entities[seg.entity_id]
        if rule.cls and ent.cls != rule.cls:
            continue
        if not rule.zone_ok(seg.zone) or not rule.time_ok(seg.start):
            continue
        if rule.type == "dwell" and seg.dwell_s < rule.min_dwell_s:
            continue
        if rule.type == "activity" and not set(seg.activities) & set(rule.activities):
            continue
        hits.append({"time": seg.start, "entity": f"{ent.label} ({ent.entity_id})", "zone": zone_label(seg.zone),
                     "dwell_s": int(seg.dwell_s), "activities": ", ".join(seg.activities), "frames": seg.frame_ids[:3]})
    return hits


def valid_zone_ids() -> list[str]:
    return list(ZONES)


def as_timedelta(s: int) -> timedelta:
    return timedelta(seconds=s)
