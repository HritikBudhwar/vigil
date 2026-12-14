"""Simulated docked drone: cameras, battery, wind, patrol schedule and command handling.

This is the *environment* the agent acts on. It turns ground-truth scenes into what a
camera would actually report, so perception only ever gets partial information:

* docked   -> the dock's fixed wide camera sees main gate / driveway / garage, low detail
* patrol   -> the drone flies the patrol route, one zone per 30 s tick, high detail
* track    -> the drone follows a target the agent asked it to track, high detail
* rtd      -> returning to dock, camera not useful

The agent can launch, track, resume patrol and recall the drone. The firmware enforces
its own interlocks (wind, battery), and the agent cannot override them.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from datetime import datetime, time, timedelta

from .property_map import DOCK_CAM_ZONES, DOCK_XY, PATROL_ROUTE, ZONES
from .scenarios import Scene
from .schema import DroneCommand, Frame, Telemetry

TICK_S = 30
DRAIN_PER_TICK = 1.25  # 2.5 %/min -> ~40 min endurance
CHARGE_PER_TICK = 1.0  # 2 %/min in the dock
PATROL_MINUTES = 20
LAUNCH_MIN_BATTERY = 40.0  # on-demand launch by the agent
SCHEDULED_MIN_BATTERY = 60.0  # routine patrols only start with enough charge to finish
PATROL_RETURN_BATTERY = 35.0  # a routine patrol ends early to keep a reserve for incidents
FIRMWARE_RTD_BATTERY = 15.0
MAX_FLIGHT_WIND = 12.0  # m/s
PATROL_TIMES = [time(h, 0) for h in (7, 10, 12, 14, 15, 17, 20, 22, 23, 0, 1, 2, 3, 4, 5)]

ACTOR_CLS = {
    "owner_truck": "vehicle", "delivery_van": "vehicle", "sedan": "vehicle", "suv": "vehicle",
    "dog_walker": "person", "courier": "person", "gardener": "person", "intruder": "person",
    "intruder2": "person", "visitor": "person", "cat": "animal", "smoke": "hazard",
}


@dataclass
class World:
    scenes: list[Scene]
    wind_events: list[tuple[datetime, datetime, float]] = field(default_factory=list)
    seed: int = 0

    def __post_init__(self):
        self.scenes.sort(key=lambda s: s.start)
        self._rng = random.Random(self.seed)

    def active(self, ts: datetime) -> list[Scene]:
        return [s for s in self.scenes if s.start <= ts < s.end]

    def wind(self, ts: datetime) -> float:
        hour = ts.hour + ts.minute / 60
        w = 3.0 + 1.5 * math.sin((hour - 9) / 24 * 2 * math.pi) + self._rng.gauss(0, 0.4)
        for a, b, v in self.wind_events:
            if a <= ts < b:
                w = v + self._rng.gauss(0, 0.5)
        return round(max(0.0, w), 1)


@dataclass
class PatrolConfig:
    """Coverage strategy. evaluation.py compares several of these."""

    name: str = "baseline"
    patrol_times: list[time] = field(default_factory=lambda: list(PATROL_TIMES))
    patrol_minutes: int = PATROL_MINUTES
    route: list[str] = field(default_factory=lambda: list(PATROL_ROUTE))
    # cheap fixed sensors (PIR motion / smoke) that wake the drone; PIR cannot tell a cat from a person
    sensor_zones: tuple[str, ...] = ()


@dataclass
class DroneSim:
    world: World
    config: PatrolConfig = field(default_factory=PatrolConfig)
    drone_id: str = "DRN-1"
    mode: str = "docked"
    battery: float = 100.0
    x: float = DOCK_XY[0]
    y: float = DOCK_XY[1]
    zone: str | None = None
    patrol_idx: int = 0
    patrol_end: datetime | None = None
    lock_actor: str | None = None
    spotlight: bool = False
    next_frame_id: int = 1
    _sensor_quiet: dict = field(default_factory=dict)
    _route_override: list[str] | None = None
    events: list[str] = field(default_factory=list)  # system messages produced this tick

    # ------------------------------------------------------------------ commands
    def apply(self, cmd: DroneCommand, wind: float) -> tuple[bool, str]:
        c = cmd.command
        if c == "launch_track":
            if self.mode == "docked":
                if wind > MAX_FLIGHT_WIND:
                    return False, f"launch refused by firmware: wind {wind} m/s > {MAX_FLIGHT_WIND} m/s"
                if self.battery < 25:
                    return False, f"launch refused by firmware: battery {self.battery:.0f}%"
            self.mode, self.zone = "track", cmd.zone
            self.lock_actor = self._lock_target(cmd)
            return True, f"tracking at {cmd.zone}"
        if c == "spotlight_on":
            self.spotlight = True
            return True, "spotlight on"
        if c == "resume_patrol":
            if self.mode == "docked":
                return False, "drone is docked"
            self.mode, self.lock_actor, self.spotlight = "patrol", None, False
            self._route_override = None
            self.patrol_end = cmd.ts + timedelta(minutes=8)
            return True, "patrol resumed"
        if c == "rtd":
            if self.mode == "docked":
                return True, "already docked"
            self.mode, self.lock_actor, self.spotlight = "rtd", None, False
            return True, "returning to dock"
        if c == "launch_patrol":
            if self.mode != "docked":
                return False, "already airborne"
            self.mode, self.patrol_idx = "patrol", 0
            self.patrol_end = cmd.ts + timedelta(minutes=PATROL_MINUTES)
            return True, "patrol launched"
        return True, "noted"

    def _lock_target(self, cmd: DroneCommand) -> str | None:
        """The drone's visual lock: the actor in the commanded zone (simulator side)."""
        for s in self.world.active(cmd.ts + timedelta(seconds=1)):
            if s.zone == cmd.zone and ACTOR_CLS.get(s.actor) in ("person", "hazard"):
                return s.actor
        for s in self.world.active(cmd.ts + timedelta(seconds=1)):
            if s.zone == cmd.zone:
                return s.actor
        return None

    # ------------------------------------------------------------------ simulation step
    def step(self, ts: datetime) -> list[Frame]:
        """Frames for this tick: the drone camera, plus the dock camera while the drone is away."""
        self.events = []
        wind = self.world.wind(ts)
        self._scheduler(ts, wind)
        self._firmware_interlocks(wind)

        prev = (self.x, self.y)
        if self.mode == "docked":
            self.battery = min(100.0, self.battery + CHARGE_PER_TICK)
            self.x, self.y = DOCK_XY
            observed, source, alt = list(DOCK_CAM_ZONES), "dock_cam", 0.0
        elif self.mode == "rtd":
            self.battery -= DRAIN_PER_TICK / 2
            self.x, self.y = DOCK_XY
            observed, source, alt = [], "none", 10.0
            self.mode = "docked_next"
        else:
            self.battery -= DRAIN_PER_TICK
            if self.mode == "patrol":
                route = self._route_override or self.config.route
                self.zone = route[self.patrol_idx % len(route)]
                self.patrol_idx += 1
                if self.patrol_end and ts >= self.patrol_end:
                    self.mode, self._route_override = "rtd", None
                    self.events.append("Patrol complete, returning to dock")
                elif self.battery < PATROL_RETURN_BATTERY:
                    self.mode = "rtd"
                    self.events.append(f"Patrol ended early to keep a battery reserve ({self.battery:.0f}%)")
            elif self.mode == "track" and self.lock_actor:
                where = [s.zone for s in self.world.active(ts) if s.actor == self.lock_actor]
                if where:
                    self.zone = where[0]
            self.x, self.y = ZONES[self.zone].center
            observed, source = [self.zone], "drone_cam"
            alt = 20.0 if self.mode == "track" else 35.0

        mode_out = "docked" if self.mode == "docked" else ("rtd" if self.mode in ("rtd", "docked_next") else self.mode)
        if self.mode == "docked_next":
            self.mode = "docked"
        heading = (math.degrees(math.atan2(self.x - prev[0], self.y - prev[1])) + 360) % 360 if (self.x, self.y) != prev else 0.0

        tel = Telemetry(
            ts=ts, drone_id=self.drone_id, x=round(self.x, 1), y=round(self.y, 1), alt_m=alt,
            heading_deg=round(heading, 0), battery_pct=round(max(self.battery, 0), 1), wind_mps=wind,
            mode=mode_out, source=source, observed_zones=observed,
        )
        frames = [Frame(frame_id=self.next_frame_id, ts=ts, description=self._describe(ts, observed, source),
                        telemetry=tel)]
        self.next_frame_id += 1
        if source != "dock_cam":
            # the dock's own camera keeps watching the front while the drone is away
            dock_tel = tel.model_copy(update={"source": "dock_cam", "observed_zones": list(DOCK_CAM_ZONES)})
            frames.append(Frame(frame_id=self.next_frame_id, ts=ts, telemetry=dock_tel,
                                description=self._describe(ts, list(DOCK_CAM_ZONES), "dock_cam")))
            self.next_frame_id += 1
        return frames

    def _scheduler(self, ts: datetime, wind: float) -> None:
        self._sensors(ts, wind)
        if ts.second != 0 or ts.time().replace(second=0) not in self.config.patrol_times or self.mode != "docked":
            return
        if wind > MAX_FLIGHT_WIND:
            self.events.append(f"Scheduled {ts:%H:%M} patrol skipped: wind {wind} m/s exceeds {MAX_FLIGHT_WIND} m/s limit")
        elif self.battery < SCHEDULED_MIN_BATTERY:
            self.events.append(f"Scheduled {ts:%H:%M} patrol skipped: battery {self.battery:.0f}% (charging)")
        else:
            self.mode, self.patrol_idx = "patrol", 0
            self.patrol_end = ts + timedelta(minutes=self.config.patrol_minutes)
            self.events.append(f"Scheduled {ts:%H:%M} patrol launched (battery {self.battery:.0f}%)")

    def _sensors(self, ts: datetime, wind: float) -> None:
        if not self.config.sensor_zones or self.mode not in ("docked", "patrol"):
            return
        if wind > MAX_FLIGHT_WIND or self.battery < LAUNCH_MIN_BATTERY:
            return
        for s in self.world.active(ts):
            if s.zone in self.config.sensor_zones and ACTOR_CLS.get(s.actor) in ("person", "animal", "hazard"):
                kind = "smoke detector" if ACTOR_CLS[s.actor] == "hazard" else "motion sensor"
                if self._sensor_quiet.get(s.zone, ts) > ts:
                    continue
                self._sensor_quiet[s.zone] = ts + timedelta(minutes=15)
                # investigate the zone for 4 minutes; the agent decides whether to track
                self.mode, self.patrol_idx = "patrol", 0
                self.patrol_end = ts + timedelta(minutes=4)
                self._route_override = [s.zone]
                self.events.append(f"{kind.capitalize()} at {ZONES[s.zone].label.lower()} triggered: drone dispatched")
                return

    def _firmware_interlocks(self, wind: float) -> None:
        if self.mode in ("patrol", "track"):
            if self.battery <= FIRMWARE_RTD_BATTERY:
                self.mode, self.lock_actor = "rtd", None
                self.events.append(f"Firmware forced return to dock: battery {self.battery:.0f}%")
            elif wind > MAX_FLIGHT_WIND + 2:
                self.mode, self.lock_actor = "rtd", None
                self.events.append(f"Firmware forced return to dock: wind {wind} m/s")

    def _describe(self, ts: datetime, observed: list[str], source: str) -> str:
        if source == "none":
            return "camera stowed, drone in transit to dock"
        clauses = []
        for s in self.world.active(ts):
            if s.zone in observed:
                clauses.append(s.near_text() if source == "drone_cam" else s.far_text())
        if self.spotlight and source == "drone_cam":
            clauses.append("spotlight illuminating the scene")
        if not clauses:
            names = ", ".join(ZONES[z].label.lower() for z in observed)
            return f"no activity, clear view of {names}"
        return "; ".join(clauses)
