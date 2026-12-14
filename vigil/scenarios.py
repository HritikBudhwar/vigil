"""Ground-truth world for the simulator.

A *scene* is something that is really happening on the property: one actor, in one
zone, for a time window. Cameras only see scenes in the zones they are pointed at, so
what the agent knows always depends on where the drone is (see drone.py).

Three generators:
  * routine_day()  - the property's normal pattern of life (used for 7 baseline days)
  * demo_day()     - the scripted day used in the dashboard and the video
  * incident_day() - a routine day with randomly injected incidents, for evaluation
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

from .property_map import OP_DAY_START_HOUR

ZONE_PHRASE = {
    "main_gate": "at the main gate",
    "driveway": "on the driveway",
    "garage": "at the garage",
    "porch": "on the front porch",
    "garden": "in the garden",
    "pool": "by the pool",
    "shed": "near the tool shed",
    "east_fence": "along the east fence",
}

# How each actor looks up close (drone camera) and from far away (dock camera).
ACTORS = {
    "owner_truck": ("blue Ford F150 pickup truck", "blue pickup truck"),
    "dog_walker": ("person in grey jacket walking a dog", "person walking a dog"),
    "courier": ("courier in hi-vis vest", "person in hi-vis vest"),
    "delivery_van": ("white delivery van", "white van"),
    "gardener": ("person in green overalls trimming hedges", "person"),
    "sedan": ("grey Toyota Camry sedan with plate KA05MX4471", "grey sedan"),
    "intruder": ("person in dark hoodie", "person"),
    "intruder2": ("person in black jacket and cap", "person"),
    "visitor": ("person in white shirt", "person"),
    "cat": ("cat", "small animal"),
    "smoke": ("grey smoke rising", "smoke"),
    "suv": ("red Hyundai Creta SUV", "red SUV"),
}


@dataclass
class Scene:
    actor: str
    zone: str
    start: datetime
    end: datetime
    activity: str  # e.g. "entering through {zone}", "standing", "trying the latch on {zone}"
    truth: str = "benign"  # benign | suspicious | intrusion | hazard

    def near_text(self) -> str:
        return self._text(ACTORS[self.actor][0])

    def far_text(self) -> str:
        return self._text(ACTORS[self.actor][1])

    def _text(self, who: str) -> str:
        phrase = ZONE_PHRASE[self.zone]
        act = self.activity
        # activities that already name the zone end with a placeholder
        if "{zone}" in act:
            return f"{who} {act.format(zone=phrase.split(' ', 1)[1])}"
        return f"{who} {act} {phrase}".replace("  ", " ")

    def active(self, ts: datetime) -> bool:
        return self.start <= ts < self.end


@dataclass
class Injected:
    """An incident injected into an evaluation day, with what we expect the agent to do."""

    kind: str
    start: datetime
    end: datetime
    expect_rules: set[str]  # empty set = benign, must NOT raise a medium+ alert
    note: str = ""


@dataclass
class DayPlan:
    day: date
    scenes: list[Scene] = field(default_factory=list)
    wind_events: list[tuple[datetime, datetime, float]] = field(default_factory=list)
    injected: list[Injected] = field(default_factory=list)


def at(day: date, hhmm: str, plus_s: float = 0) -> datetime:
    """Clock time inside an operational day; times before 06:00 fall on the next date."""
    h, m = map(int, hhmm.split(":")[:2])
    base = datetime(day.year, day.month, day.day, h, m)
    if h < OP_DAY_START_HOUR:
        base += timedelta(days=1)
    return base + timedelta(seconds=plus_s)


def _m(minutes: float) -> timedelta:
    return timedelta(minutes=minutes)


# --------------------------------------------------------------------------- building blocks

def truck_leaves(t: datetime) -> list[Scene]:
    return [
        Scene("owner_truck", "driveway", t, t + _m(1.5), "driving down {zone}"),
        Scene("owner_truck", "main_gate", t + _m(1.5), t + _m(2.5), "exiting through {zone}"),
    ]


def truck_arrives(t: datetime, park_min: float = 3) -> list[Scene]:
    return [
        Scene("owner_truck", "main_gate", t, t + _m(1), "entering through {zone}"),
        Scene("owner_truck", "driveway", t + _m(1), t + _m(2), "driving up {zone}"),
        Scene("owner_truck", "garage", t + _m(2), t + _m(2 + park_min), "parked"),
    ]


def delivery(t: datetime) -> list[Scene]:
    return [
        Scene("delivery_van", "main_gate", t, t + _m(4), "parked"),
        Scene("courier", "driveway", t + _m(1), t + _m(2), "carrying a parcel up {zone}"),
        Scene("courier", "porch", t + _m(2), t + _m(3), "leaving a parcel"),
        Scene("courier", "driveway", t + _m(3), t + _m(4), "walking back down {zone}"),
    ]


def dog_walk(t: datetime, minutes: float) -> list[Scene]:
    return [Scene("dog_walker", "driveway", t, t + _m(minutes), "")]


# --------------------------------------------------------------------------- generators

def routine_day(day: date, rng: random.Random) -> DayPlan:
    """The normal pattern of life of this household."""
    plan = DayPlan(day)
    s = plan.scenes
    j = lambda spread: rng.uniform(-spread, spread)  # noqa: E731 - jitter in minutes
    weekday = day.weekday()  # 0 = Monday

    s += dog_walk(at(day, "06:28") + _m(j(6)), rng.uniform(7, 10))
    if weekday < 5:
        s += truck_leaves(at(day, "07:57") + _m(j(7)))
        s += truck_arrives(at(day, "18:05") + _m(j(15)))
    else:
        s += truck_leaves(at(day, "10:00") + _m(j(15)))
        s += truck_arrives(at(day, "13:10") + _m(j(20)))
    if weekday in (0, 2, 4, 5):
        s += delivery(at(day, "10:15") + _m(rng.uniform(0, 240)))
    if weekday in (0, 3):
        g0 = at(day, "14:05") + _m(j(5))
        s.append(Scene("gardener", "garden", g0, g0 + _m(rng.uniform(70, 85)), ""))
    if rng.random() < 0.3:
        c0 = at(day, "00:30") + _m(rng.uniform(0, 210))
        s.append(Scene("cat", "east_fence", c0, c0 + _m(rng.uniform(3, 7)), "walking"))
    return plan


def demo_day(day: date = date(2026, 12, 14)) -> DayPlan:
    """The scripted Monday shown in the dashboard. Times are exact so the story is stable."""
    plan = DayPlan(day)
    s = plan.scenes
    s += dog_walk(at(day, "06:32"), 9)
    s += truck_leaves(at(day, "07:58"))
    s += delivery(at(day, "10:20"))
    s += truck_arrives(at(day, "11:58"))  # -> "Blue Ford F150 spotted at garage, 12:00."
    s += truck_leaves(at(day, "13:30"))
    s.append(Scene("gardener", "garden", at(day, "14:05"), at(day, "15:20"), ""))
    plan.wind_events.append((at(day, "14:55"), at(day, "15:40"), 13.5))
    s += truck_arrives(at(day, "18:05"))  # second entry of the day

    # --- the night incident: a car scouts the gate, then a person probes the perimeter
    s.append(Scene("sedan", "main_gate", at(day, "23:40"), at(day, "23:42"), "driving slowly past {zone}", "suspicious"))
    s.append(Scene("sedan", "main_gate", at(day, "23:52"), at(day, "23:55"), "stopped with headlights off outside {zone}", "suspicious"))
    s.append(Scene("intruder", "main_gate", at(day, "00:00"), at(day, "00:02"), "standing and looking through the bars of {zone}", "intrusion"))
    s.append(Scene("intruder", "main_gate", at(day, "00:02"), at(day, "00:05"), "trying the latch on {zone}", "intrusion"))
    s.append(Scene("intruder", "east_fence", at(day, "00:05"), at(day, "00:09"), "walking and checking the fence height", "intrusion"))
    s.append(Scene("intruder", "main_gate", at(day, "00:09"), at(day, "00:11"), "walking back to {zone}", "intrusion"))
    s.append(Scene("sedan", "main_gate", at(day, "00:10"), at(day, "00:12"), "driving away from {zone}", "suspicious"))

    # --- traps: things that must NOT raise a security alert
    s.append(Scene("cat", "east_fence", at(day, "01:08"), at(day, "01:14"), "walking"))

    # --- safety emergency
    s.append(Scene("smoke", "shed", at(day, "02:08"), at(day, "02:45"), "from behind the roof", "hazard"))
    return plan


def demo_injected(day: date = date(2026, 12, 14)) -> list[Injected]:
    """What the demo day *should* produce, used by tests and the evaluation tab."""
    return [
        Injected("circling_car", at(day, "23:40"), at(day, "23:55"), {"R4"}, "grey sedan passes the gate twice"),
        Injected("gate_loiter", at(day, "00:00"), at(day, "00:11"), {"R1", "R2", "R6"}, "person probing the gate and fence"),
        Injected("shed_fire", at(day, "02:08"), at(day, "02:45"), {"R5"}, "smoke near the shed"),
        Injected("storm", at(day, "14:55"), at(day, "15:40"), {"S3"}, "wind above the safe flying limit"),
        Injected("cat_trap", at(day, "01:08"), at(day, "01:14"), set(), "a cat at the fence is not an intruder"),
        Injected("dog_walk_trap", at(day, "06:32"), at(day, "06:41"), set(), "owner walking the dog before sunrise"),
    ]


# --------------------------------------------------------------------------- evaluation days

def _night_time(day: date, rng: random.Random) -> datetime:
    # random minute between 22:00 and 04:30
    return at(day, "22:00") + _m(rng.uniform(0, 390))


def inject(plan: DayPlan, kind: str, rng: random.Random) -> None:
    day, s = plan.day, plan.scenes
    if kind == "gate_loiter":
        t = _night_time(day, rng)
        d = rng.uniform(3, 6)
        s.append(Scene("intruder", "main_gate", t, t + _m(d), "standing", "intrusion"))
        plan.injected.append(Injected(kind, t, t + _m(d), {"R1", "R2", "R6"}))
    elif kind == "pool_intruder":
        t = _night_time(day, rng)
        d = rng.uniform(4, 10)
        s.append(Scene("intruder2", "pool", t, t + _m(d), "walking", "intrusion"))
        plan.injected.append(Injected(kind, t, t + _m(d), {"R2", "R3"}))
    elif kind == "fence_climb":
        t = _night_time(day, rng)
        d = rng.uniform(2, 5)
        s.append(Scene("intruder", "east_fence", t, t + _m(d), "climbing over {zone}", "intrusion"))
        plan.injected.append(Injected(kind, t, t + _m(d), {"R2", "R3", "R6"}))
    elif kind == "circling_car":
        t = _night_time(day, rng)
        gap = rng.uniform(6, 20)
        s.append(Scene("suv", "main_gate", t, t + _m(1.5), "driving slowly past {zone}", "suspicious"))
        s.append(Scene("suv", "main_gate", t + _m(gap), t + _m(gap + 2), "driving slowly past {zone}", "suspicious"))
        plan.injected.append(Injected(kind, t, t + _m(gap + 2), {"R4"}))
    elif kind == "shed_fire":
        t = at(day, "06:30") + _m(rng.uniform(0, 1380))
        d = rng.uniform(20, 40)
        s.append(Scene("smoke", "shed", t, t + _m(d), "from behind the roof", "hazard"))
        plan.injected.append(Injected(kind, t, t + _m(d), {"R5"}))
    elif kind == "storm":
        t = at(day, "09:00") + _m(rng.uniform(0, 600))
        plan.wind_events.append((t, t + _m(40), rng.uniform(12.6, 15)))
        plan.injected.append(Injected(kind, t, t + _m(40), {"S3"}))
    elif kind == "late_owner_return":  # benign but unusual: only an info note is acceptable
        t = at(day, "01:00") + _m(rng.uniform(0, 60))
        s.extend(truck_arrives(t))
        plan.injected.append(Injected(kind, t, t + _m(5), set(), "owner home late"))
    elif kind == "day_visitor":  # benign daytime visitor at the porch
        t = at(day, "11:00") + _m(rng.uniform(0, 240))
        s.append(Scene("visitor", "driveway", t, t + _m(1), "walking up {zone}"))
        s.append(Scene("visitor", "porch", t + _m(1), t + _m(6), "standing"))
        plan.injected.append(Injected(kind, t, t + _m(6), set(), "daytime visitor"))
    else:
        raise ValueError(kind)


INCIDENT_KINDS = ["gate_loiter", "pool_intruder", "fence_climb", "circling_car", "shed_fire",
                  "storm", "late_owner_return", "day_visitor"]


def incident_day(day: date, rng: random.Random, kinds: list[str] | None = None) -> DayPlan:
    plan = routine_day(day, rng)
    if kinds is None:
        kinds = rng.sample(INCIDENT_KINDS, k=rng.choice([1, 2]))
    for k in kinds:
        inject(plan, k, rng)
    return plan


BASELINE_START = date(2026, 12, 7)  # Monday; 7 routine days before the demo Monday
DEMO_DAY = date(2026, 12, 14)


def baseline_plans(seed: int = 7, days: int = 7, start: date = BASELINE_START) -> list[DayPlan]:
    rng = random.Random(seed)
    return [routine_day(start + timedelta(days=i), rng) for i in range(days)]
