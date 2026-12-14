"""Entity memory and pattern-of-life baseline.

Detections are per frame. The memory turns them into *entities* (who/what, re-identified
across frames and across days) and *segments* (one entity staying in one zone). That
makes questions like "how many times did the blue F150 enter today?" a lookup, and lets
the agent judge whether something is normal *for this property*.

Re-identification rules:
1. Continuity: a detection that fits an entity seen in the same or an adjacent zone in the
   last few minutes is the same entity. This also lets a vague far view ("person")
   merge with the drone's close-up ("person in dark hoodie") once the drone arrives.
2. History: a detection with at least one distinguishing attribute (colour + type,
   make/model, plate, clothing, a dog) is matched to the best compatible known entity.
3. Otherwise it is a new entity. A vague far detection is never matched to history, so
   an unknown person at night is never mistaken for the owner because both are "person".
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta

from .property_map import near, op_day
from .schema import Detection, Entity, Segment

CONTINUITY_GAP = timedelta(minutes=5)
HAZARD_CONTINUITY = timedelta(minutes=60)
ROUTINE_WINDOW_MIN = 60
ROUTINE_MIN_DAYS = 2
FAMILIAR_MIN_DAYS = 2
NON_CLOTHING = {"with dog", "courier", "delivery", "carrying parcel"}
PREFIX = {"vehicle": "V", "person": "P", "animal": "A", "hazard": "H"}
COMPATIBLE_SUBTYPES = [{"pickup", "truck"}, {"sedan", "car"}, {"suv", "car"}, {"smoke", "fire"},
                       {"small animal", "cat"}, {"small animal", "dog"}, {"small animal", "fox"}]


def _subtype_ok(a: str, b: str) -> bool:
    return a == b or a == "person" or b == "person" or any({a, b} <= s for s in COMPATIBLE_SUBTYPES)


def _clothing(attrs: list[str]) -> set[str]:
    return {a for a in attrs if a not in NON_CLOTHING}


def _minute_of_opday(ts: datetime) -> int:
    return ((ts.hour - 6) % 24) * 60 + ts.minute


class EntityMemory:
    def __init__(self) -> None:
        self.entities: dict[str, Entity] = {}
        self.segments: list[Segment] = []
        self._open: dict[str, Segment] = {}  # entity_id -> its latest segment
        self._counters: dict[str, int] = defaultdict(int)
        self.refinements: list[tuple] = []  # (ts, entity_id, old label, new label, frame_id)
        self._seg_id = 0

    # ------------------------------------------------------------------ resolution
    def _compatible(self, e: Entity, d: Detection) -> bool:
        if e.cls != d.cls or not _subtype_ok(e.subtype, d.subtype):
            return False
        for f in ("color", "make", "model", "plate"):
            a, b = getattr(e, f), getattr(d, f)
            if a and b and a.lower() != b.lower():
                return False
        ce, cd = _clothing(e.attributes), _clothing(d.attributes)
        if ce and cd and not (ce & cd):
            return False
        if ("with dog" in e.attributes) != ("with dog" in d.attributes) and ce and cd:
            return False
        return True

    def _distinguishing(self, d: Detection) -> bool:
        if d.cls == "vehicle":
            return bool(d.plate or d.make or (d.color and d.subtype not in ("car",)))
        if d.cls == "person":
            return bool(_clothing(d.attributes) or "with dog" in d.attributes)
        if d.cls == "animal":
            return d.subtype != "small animal"
        return False  # hazards are always new events

    def _score(self, e: Entity, d: Detection) -> int:
        s = 0
        for f in ("color", "make", "model", "plate"):
            a, b = getattr(e, f), getattr(d, f)
            s += 2 if (a and b and a.lower() == b.lower() and f == "plate") else int(bool(a and b and a.lower() == b.lower()))
        s += 2 * len(_clothing(e.attributes) & _clothing(d.attributes))
        s += int("with dog" in e.attributes and "with dog" in d.attributes)
        s += int(e.subtype == d.subtype)
        return s

    def resolve(self, d: Detection, taken: set[str]) -> tuple[Entity, bool]:
        """Find (or create) the entity for a detection. Returns (entity, is_new)."""
        # 1. continuity with something currently on scene
        gap = HAZARD_CONTINUITY if d.cls == "hazard" else CONTINUITY_GAP  # smoke persists; people move
        live = [seg for eid, seg in self._open.items()
                if eid not in taken and d.ts - seg.end <= gap and near(seg.zone, d.zone)
                and self._compatible(self.entities[eid], d)]
        if live:
            live.sort(key=lambda s: (s.zone != d.zone, -s.end.timestamp()))
            ent = self.entities[live[0].entity_id]
            self._refine(ent, d)
            return ent, False
        # 2. history
        if self._distinguishing(d):
            cands = [e for e in self.entities.values() if e.entity_id not in taken and self._compatible(e, d)]
            cands = [e for e in cands if self._score(e, d) >= 2]
            if cands:
                ent = max(cands, key=lambda e: (self._score(e, d), e.sightings))
                self._refine(ent, d)
                return ent, False
        # 3. new entity
        self._counters[d.cls] += 1
        eid = f"{PREFIX[d.cls]}-{self._counters[d.cls]:02d}"
        ent = Entity(entity_id=eid, cls=d.cls, subtype=d.subtype, color=d.color, make=d.make, model=d.model,
                     plate=d.plate, attributes=list(d.attributes), first_seen=d.ts, last_seen=d.ts)
        self.entities[eid] = ent
        return ent, True

    def _refine(self, e: Entity, d: Detection) -> None:
        """Close-up views fill in details a far view could not see."""
        before = e.label
        self._refine_fields(e, d)
        if e.label != before:
            self.refinements.append((d.ts, e.entity_id, before, e.label, d.frame_id))

    def _refine_fields(self, e: Entity, d: Detection) -> None:
        for f in ("color", "make", "model", "plate"):
            if getattr(e, f) is None and getattr(d, f):
                setattr(e, f, getattr(d, f))
        if e.subtype in ("person", "small animal", "car", "truck") and d.subtype not in ("person", "small animal", "car"):
            e.subtype = d.subtype
        if d.detail == "near":
            for a in d.attributes:
                if a not in e.attributes:
                    e.attributes.append(a)

    # ------------------------------------------------------------------ observation
    def observe(self, d: Detection, taken: set[str]) -> tuple[Entity, Segment, bool]:
        """Record a detection. Returns (entity, segment, segment_is_new)."""
        ent, _ = self.resolve(d, taken)
        d.entity_id = ent.entity_id
        ent.last_seen = d.ts
        ent.sightings += 1
        day = op_day(d.ts)
        if day not in ent.days_seen:
            ent.days_seen.append(day)
        seg = self._open.get(ent.entity_id)
        is_new = False
        if seg is None or seg.zone != d.zone or d.ts - seg.end > CONTINUITY_GAP:
            self._seg_id += 1
            seg = Segment(seg_id=self._seg_id, entity_id=ent.entity_id, zone=d.zone, start=d.ts, end=d.ts)
            self.segments.append(seg)
            self._open[ent.entity_id] = seg
            is_new = True
        seg.end = d.ts
        seg.frame_ids.append(d.frame_id)
        if d.activity and d.activity not in seg.activities:
            seg.activities.append(d.activity)
        return ent, seg, is_new

    # ------------------------------------------------------------------ queries
    def active_segments(self, now: datetime) -> list[Segment]:
        return [s for s in self._open.values() if now - s.end <= CONTINUITY_GAP]

    def segments_for(self, entity_id: str) -> list[Segment]:
        return [s for s in self.segments if s.entity_id == entity_id]

    def prior_days(self, entity_id: str, day: str) -> list[str]:
        e = self.entities.get(entity_id)
        return [d for d in (e.days_seen if e else []) if d < day]

    def familiar(self, entity_id: str, now: datetime) -> bool:
        return len(self.prior_days(entity_id, op_day(now))) >= FAMILIAR_MIN_DAYS

    def routine_days(self, entity_id: str, zone: str, now: datetime) -> list[str]:
        """Prior days on which this entity was in this zone within +/-60 min of this time."""
        today, m = op_day(now), _minute_of_opday(now)
        days = set()
        for s in self.segments:
            if s.entity_id == entity_id and s.zone == zone:
                d = op_day(s.start)
                if d < today and _minute_of_opday(s.start) - ROUTINE_WINDOW_MIN <= m <= _minute_of_opday(s.end) + ROUTINE_WINDOW_MIN:
                    days.add(d)
        return sorted(days)

    def is_routine(self, entity_id: str, zone: str, now: datetime) -> bool:
        return len(self.routine_days(entity_id, zone, now)) >= ROUTINE_MIN_DAYS

    def usual_times(self, entity_id: str, zone: str | None = None, before_day: str | None = None) -> list[str]:
        times = sorted({s.start.strftime("%H:%M") for s in self.segments if s.entity_id == entity_id
                        and (zone is None or s.zone == zone) and (before_day is None or op_day(s.start) < before_day)},
                       key=lambda t: ((int(t[:2]) - 6) % 24, t))
        return times

    def anomaly(self, entity_id: str, zone: str, now: datetime) -> tuple[float, str]:
        """How unusual this sighting is for the property, with a short explanation."""
        prior = self.prior_days(entity_id, op_day(now))
        if not prior:
            return 1.0, "never seen on any previous day"
        rd = self.routine_days(entity_id, zone, now)
        if len(rd) >= ROUTINE_MIN_DAYS:
            return round(max(0.05, 1 - len(rd) / 7), 2), f"routine: seen here around this time on {len(rd)} previous days"
        return 0.6, f"known (seen on {len(prior)} previous days) but not usually here at this time"

    def entries(self, entity_id: str, day: str) -> list[Segment]:
        return [s for s in self.segments if s.entity_id == entity_id and s.zone == "main_gate"
                and op_day(s.start) == day and "entering" in s.activities]

    def recent_segments(self, now: datetime, within: timedelta) -> list[Segment]:
        return [s for s in self.segments if now - s.end <= within]
