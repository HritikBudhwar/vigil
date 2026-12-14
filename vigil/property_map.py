"""Static description of the monitored property: zones, dock, patrol route, day/night.

Coordinates are metres in a local property frame (x to the east, y to the north),
origin at the south-west corner. The public road runs along the west edge, outside
the main gate.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, time


@dataclass(frozen=True)
class Zone:
    id: str
    label: str
    x0: float
    y0: float
    x1: float
    y1: float
    restricted: bool  # private area where nobody is expected at night
    entry_point: bool  # a place an intruder would try to get in

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x0 + self.x1) / 2, (self.y0 + self.y1) / 2)


PROPERTY_W, PROPERTY_H = 120.0, 80.0

ZONES: dict[str, Zone] = {
    z.id: z
    for z in [
        Zone("main_gate", "Main gate", 0, 34, 10, 46, restricted=False, entry_point=True),
        Zone("driveway", "Driveway", 10, 36, 48, 44, restricted=False, entry_point=False),
        Zone("garage", "Garage", 48, 40, 62, 56, restricted=False, entry_point=False),
        Zone("porch", "Front porch", 62, 28, 72, 36, restricted=False, entry_point=True),
        Zone("garden", "Garden", 20, 58, 60, 78, restricted=True, entry_point=False),
        Zone("pool", "Pool", 74, 8, 100, 28, restricted=True, entry_point=False),
        Zone("shed", "Tool shed", 100, 62, 114, 76, restricted=True, entry_point=False),
        Zone("east_fence", "East fence", 114, 0, 120, 80, restricted=True, entry_point=True),
    ]
}

# The house footprint is drawn on the map but is not a camera zone.
HOUSE = (62, 36, 90, 60)

DOCK_XY = (44.0, 8.0)
# The dock carries a fixed, wide-angle camera. It sees these zones at low detail.
DOCK_CAM_ZONES = ("main_gate", "driveway", "garage")
PATROL_ROUTE = ["main_gate", "driveway", "garage", "porch", "garden", "pool", "shed", "east_fence"]

# Zones that touch each other (used to group nearby events into one incident).
ADJACENT = {
    "main_gate": {"driveway", "east_fence"},  # fence wraps the property perimeter
    "driveway": {"main_gate", "garage", "porch", "garden"},
    "garage": {"driveway", "garden"},
    "porch": {"driveway", "pool"},
    "garden": {"driveway", "garage", "shed"},
    "pool": {"porch", "east_fence"},
    "shed": {"garden", "east_fence"},
    "east_fence": {"shed", "pool", "main_gate"},
}

# December at roughly 13 degrees N: dark from about 18:15 to 06:45. We use a
# conservative "night" window for security rules.
NIGHT_START = time(21, 0)
NIGHT_END = time(6, 45)

# An "operational day" runs 06:00 -> 06:00 so a night stays in one day.
OP_DAY_START_HOUR = 6


def is_night(ts: datetime) -> bool:
    t = ts.time()
    return t >= NIGHT_START or t < NIGHT_END


def op_day(ts: datetime) -> str:
    """The operational day a timestamp belongs to (YYYY-MM-DD of the 06:00 start)."""
    from datetime import timedelta

    d = ts.date() if ts.hour >= OP_DAY_START_HOUR else (ts - timedelta(days=1)).date()
    return d.isoformat()


def zone_label(zone_id: str | None) -> str:
    if zone_id is None:
        return "unknown location"
    z = ZONES.get(zone_id)
    return z.label if z else zone_id.replace("_", " ")


def near(zone_a: str, zone_b: str) -> bool:
    return zone_a == zone_b or zone_b in ADJACENT.get(zone_a, set())
