"""The Vigil agent: one `process(frame)` call per incoming frame.

    frame + telemetry
        -> perception        (text parser or VLM)          -> detections
        -> entity memory     (re-ID, segments, baseline)   -> who / where / how usual
        -> frame index       (SQLite + FTS)                -> queryable history
        -> rule engine       (fast path, every frame)      -> alerts (+ "why" chain)
        -> incident manager  (groups related alerts)       -> incidents
        -> reasoner          (slow path, on escalation)    -> LLM assessment + recommendations
        -> drone policy      (deterministic, interlocked)  -> drone commands

The LLM is only on the slow path. Detection, alerting and drone control keep working
(and are testable) with no model in the loop.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Callable

from .drone import LAUNCH_MIN_BATTERY, MAX_FLIGHT_WIND
from .index import FrameIndex
from .memory import EntityMemory
from .perception import parse_description
from .property_map import DOCK_CAM_ZONES, ZONES, is_night, near, zone_label
from .rules import RuleContext, RuleEngine
from .schema import SEVERITY_RANK, Alert, Assessment, Detection, DroneCommand, Frame, Incident, LogEntry, Segment

INCIDENT_JOIN_WINDOW = timedelta(minutes=20)
TARGET_LOST_AFTER = timedelta(seconds=60)
VERIFY_FOR = timedelta(minutes=5)
RTD_BATTERY = 22.0


@dataclass
class Tracking:
    entity_id: str
    zone: str
    priority: int
    since: datetime
    last_seen: datetime


@dataclass
class VigilAgent:
    index: FrameIndex = field(default_factory=FrameIndex)
    memory: EntityMemory = field(default_factory=EntityMemory)
    rules: RuleEngine = field(default_factory=RuleEngine)
    perceive: Callable[[Frame], list[Detection]] = parse_description
    reasoner: Callable[["VigilAgent", Incident], Assessment] | None = None
    logs: list[LogEntry] = field(default_factory=list)
    incidents: dict[str, Incident] = field(default_factory=dict)
    assessments: list[tuple[datetime, str, Assessment]] = field(default_factory=list)  # (ts, incident, a)
    commands: list[tuple[DroneCommand, bool, str]] = field(default_factory=list)
    tracking: Tracking | None = None
    last_frame: Frame | None = None
    _inc_counter: int = 0
    _spotlight_for: str | None = None
    _last_hold: datetime | None = None
    revisit: Tracking | None = None  # target we had to leave (battery) and must re-check
    _verified: dict[str, datetime] = field(default_factory=dict)  # checked up close, judged low risk

    # ------------------------------------------------------------------ main loop
    def process(self, frame: Frame) -> list[DroneCommand]:
        self.last_frame = frame
        dets = self.perceive(frame)
        taken: set[str] = set()
        new_segments: list[Segment] = []
        n_ref = len(self.memory.refinements)
        for d in dets:
            ent, seg, is_new = self.memory.observe(d, taken)
            taken.add(ent.entity_id)
            if is_new:
                new_segments.append(seg)
                self._log_sighting(d, seg)
        for ts, eid, old, new, fid in self.memory.refinements[n_ref:]:
            if old.startswith("Unidentified") or not old:
                continue
            self.logs.append(LogEntry(ts=ts, kind="system", entity_id=eid, frame_id=fid,
                                      text=f"Close-up identified {eid} as {new} (earlier logged as '{old}'); "
                                           "its earlier sightings are re-labelled in the index."))
        self.index.add_frame(frame, dets)

        alerts = self.rules.evaluate(RuleContext(frame, dets, new_segments, self.memory))
        for a in alerts:
            self._attach_to_incident(a)
        return self._policy(frame, dets, alerts)

    # ------------------------------------------------------------------ logging
    def _log_sighting(self, d: Detection, seg: Segment) -> None:
        ent = self.memory.entities[seg.entity_id]
        z = zone_label(d.zone).lower()
        act = d.activity or ""
        if act == "entering":
            phrase = f"entered through the {z}"
        elif act in ("exiting", "leaving"):
            phrase = f"left through the {z}"
        elif act == "passing slowly":
            phrase = f"passed slowly by the {z}"
        else:
            phrase = f"spotted at {z}" + (f" ({act})" if act else "")
        self.logs.append(LogEntry(ts=d.ts, text=f"{ent.label} {phrase}, {d.ts:%H:%M}.", entity_id=ent.entity_id,
                                  zone=d.zone, frame_id=d.frame_id, phrase=f"{phrase}, {d.ts:%H:%M}."))

    def system_log(self, ts: datetime, text: str, kind: str = "system") -> None:
        self.logs.append(LogEntry(ts=ts, text=text, kind=kind))  # type: ignore[arg-type]

    # ------------------------------------------------------------------ incidents
    def _attach_to_incident(self, a: Alert) -> None:
        if SEVERITY_RANK[a.severity] < SEVERITY_RANK["medium"]:
            return
        target = None
        for inc in self.incidents.values():
            if a.ts - inc.updated > INCIDENT_JOIN_WINDOW:
                continue
            shares_entity = bool(set(a.entity_ids) & set(inc.entity_ids))
            nearby = a.zone is not None and any(near(a.zone, z) for z in inc.zones)
            drone_issue = a.zone is None or a.rule_id.startswith("S")
            if shares_entity or nearby or (drone_issue and inc.severity != "info"):
                target = inc
                break
        escalated = False
        if target is None:
            self._inc_counter += 1
            target = Incident(incident_id=f"INC-{self._inc_counter:02d}", opened=a.ts, updated=a.ts,
                              severity=a.severity)
            self.incidents[target.incident_id] = target
            escalated = True
        elif SEVERITY_RANK[a.severity] > SEVERITY_RANK[target.severity]:
            target.severity = a.severity
            escalated = True
        target.updated = a.ts
        target.alert_ids.append(a.alert_id)
        if a.zone and a.zone not in target.zones:
            target.zones.append(a.zone)
        for e in a.entity_ids:
            if e not in target.entity_ids:
                target.entity_ids.append(e)
        a.incident_id = target.incident_id
        if escalated and self.reasoner is not None:
            assessment = self.reasoner(self, target)
            target.assessment = assessment
            self.assessments.append((a.ts, target.incident_id, assessment))

    def alert(self, alert_id: str) -> Alert | None:
        return next((a for a in self.rules.alerts if a.alert_id == alert_id), None)

    # ------------------------------------------------------------------ drone policy
    def _priority(self, d: Detection, now: datetime) -> int:
        if d.entity_id is None:
            return 0
        if d.cls == "hazard":
            return 3
        v = self._verified.get(d.entity_id)
        if v is not None and now - v < timedelta(hours=2) and not self._alerted(d.entity_id, v):
            return 0
        familiar = self.memory.familiar(d.entity_id, now)
        routine = self.memory.is_routine(d.entity_id, d.zone, now)
        if d.cls == "person" and not routine and (is_night(now) or (ZONES[d.zone].restricted and not familiar)):
            return 2
        if d.cls == "vehicle" and is_night(now) and not familiar:
            return 1
        return 0

    def _cmd(self, frame: Frame, command: str, reason: str, zone: str | None = None,
             entity_id: str | None = None, by: str = "policy") -> DroneCommand:
        return DroneCommand(ts=frame.ts, command=command, zone=zone, entity_id=entity_id, reason=reason,
                            issued_by=by)  # type: ignore[arg-type]

    def _policy(self, frame: Frame, dets: list[Detection], alerts: list[Alert]) -> list[DroneCommand]:
        tel, now, cmds = frame.telemetry, frame.ts, []
        # a dock-camera frame while the drone is away: only used to spot new targets
        secondary = tel.source == "dock_cam" and tel.airborne

        # 1. safety first: wind and battery
        if tel.airborne and tel.mode != "rtd" and not secondary:
            if tel.wind_mps > MAX_FLIGHT_WIND:
                self.tracking = None
                return [self._cmd(frame, "rtd", f"Wind {tel.wind_mps} m/s is above the {MAX_FLIGHT_WIND} m/s "
                                                "limit; recalling the drone")]
            if tel.battery_pct < RTD_BATTERY:
                gap = max(0, (LAUNCH_MIN_BATTERY - tel.battery_pct) / 2)
                reason = f"Battery {tel.battery_pct:.0f}%: returning to dock to recharge, relaunch possible in ~{gap:.0f} min"
                if self.tracking:
                    ent = self.memory.entities.get(self.tracking.entity_id)
                    label = ent.label if ent else self.tracking.entity_id
                    z = zone_label(self.tracking.zone).lower()
                    if self.tracking.zone in DOCK_CAM_ZONES:
                        reason += f". The dock camera can still see the {z}, so it takes over watching {label}"
                    elif self.tracking.priority == 3 or is_night(now):
                        reason += (f". COVERAGE GAP: the dock camera cannot see the {z}; {label} will be "
                                   f"re-checked as soon as the battery allows")
                        self.revisit = self.tracking
                    else:
                        reason += f". {label} was already verified as low risk"
                self.tracking = None
                return [self._cmd(frame, "rtd", reason)]

        # 2. keep track of what we are tracking
        if self.tracking and not secondary:
            tr = self.tracking
            ent = self.memory.entities.get(tr.entity_id)
            label = ent.label if ent else tr.entity_id
            seen = [d for d in dets if d.entity_id == tr.entity_id]
            if seen:
                tr.last_seen, tr.zone = now, seen[0].zone
            next_step = "resume_patrol" if tel.battery_pct >= LAUNCH_MIN_BATTERY else "rtd"
            then = "sweeping the property for 8 minutes" if next_step == "resume_patrol" else "returning to dock"
            if not seen and now - tr.last_seen > TARGET_LOST_AFTER and tel.mode == "track":
                self.tracking = None
                return [self._cmd(frame, next_step, f"{label} no longer in view; {then}")]
            if (tr.priority < 3 and now - tr.since > VERIFY_FOR and tel.mode == "track"
                    and not self._alerted(tr.entity_id, tr.since - timedelta(minutes=30))):
                acts = sorted({a for s in self.memory.segments_for(tr.entity_id)[-3:] for a in s.activities})
                self.tracking = None
                self._verified[tr.entity_id] = now
                return [self._cmd(frame, next_step, f"Verified {label} for 5 min: no alert-worthy behaviour "
                                  f"({', '.join(acts) or 'no activity'}); {then}")]

        # 3. go back for something we had to leave because of the battery
        if (not secondary and self.revisit and tel.mode == "docked" and tel.battery_pct >= LAUNCH_MIN_BATTERY
                and tel.wind_mps <= MAX_FLIGHT_WIND):
            r, self.revisit = self.revisit, None
            ent = self.memory.entities.get(r.entity_id)
            self.tracking = Tracking(r.entity_id, r.zone, r.priority, now, now)
            return [self._cmd(frame, "launch_track", f"Battery back to {tel.battery_pct:.0f}%: relaunching to "
                              f"re-check {ent.label if ent else r.entity_id} at {zone_label(r.zone).lower()}",
                              zone=r.zone, entity_id=r.entity_id)]

        # 4. should we task the drone at something?
        candidates = sorted(((self._priority(d, now), d) for d in dets), key=lambda p: -p[0])
        if candidates and candidates[0][0] > 0:
            prio, d = candidates[0]
            already = self.tracking and (self.tracking.entity_id == d.entity_id or self.tracking.priority >= prio)
            if not already or tel.mode == "docked":
                ent = self.memory.entities[d.entity_id]  # type: ignore[index]
                why = {3: "possible fire", 2: "unrecognised person", 1: "unknown vehicle at night"}[prio]
                holding = self._last_hold is not None and now - self._last_hold < timedelta(minutes=5)
                if holding and (tel.wind_mps > MAX_FLIGHT_WIND or (tel.mode == "docked" and tel.battery_pct < 30)):
                    pass  # already explained why we are not launching
                elif tel.wind_mps > MAX_FLIGHT_WIND:
                    cmds.append(self._cmd(frame, "hold_launch", f"Would launch to verify {why} at "
                                          f"{zone_label(d.zone).lower()}, but wind is {tel.wind_mps} m/s; relying on "
                                          "the dock camera"))
                    self._last_hold = now
                elif tel.mode == "docked" and tel.battery_pct < 30:
                    cmds.append(self._cmd(frame, "hold_launch", f"Would launch to verify {why}, but battery is "
                                          f"{tel.battery_pct:.0f}% (charging)"))
                    self._last_hold = now
                else:
                    verb = "Launching to verify" if tel.mode == "docked" else "Diverting to track"
                    cmds.append(self._cmd(frame, "launch_track", f"{verb} {why}: {ent.label} at "
                                          f"{zone_label(d.zone).lower()}", zone=d.zone, entity_id=d.entity_id))
                    self.tracking = Tracking(d.entity_id, d.zone, prio, now, now)  # type: ignore[arg-type]

        # 5. light up people at night so the camera gets a usable image
        if (not secondary and self.tracking and self.tracking.priority == 2 and is_night(now) and tel.mode == "track"
                and self._spotlight_for != self.tracking.entity_id):
            cmds.append(self._cmd(frame, "spotlight_on", "Night-time close-up of a person: spotlight on to deter "
                                                          "and to improve identification"))
            self._spotlight_for = self.tracking.entity_id
        return cmds

    def _alerted(self, entity_id: str, since: datetime) -> bool:
        return any(entity_id in a.entity_ids and a.ts >= since for a in self.rules.alerts)

    def record_command(self, cmd: DroneCommand, ok: bool, note: str) -> None:
        self.commands.append((cmd, ok, note))
        if not ok and cmd.command == "launch_track":
            self.tracking = None
        status = "" if ok else f" [refused: {note}]"
        self.logs.append(LogEntry(ts=cmd.ts, text=f"Drone {cmd.command.replace('_', ' ')}: {cmd.reason}.{status}",
                                  zone=cmd.zone, entity_id=cmd.entity_id, kind="drone"))
