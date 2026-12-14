"""Data contracts shared by every stage of the pipeline.

Whatever produces frames (the text simulator or a VLM captioning real video), the
rest of the system only ever sees these structures.
"""
from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

Severity = Literal["info", "low", "medium", "high", "critical"]
SEVERITY_RANK = {"info": 0, "low": 1, "medium": 2, "high": 3, "critical": 4}

ObjectClass = Literal["person", "vehicle", "animal", "hazard"]
DroneMode = Literal["docked", "patrol", "track", "rtd"]


class Telemetry(BaseModel):
    ts: datetime
    drone_id: str = "DRN-1"
    x: float
    y: float
    alt_m: float
    heading_deg: float
    battery_pct: float
    wind_mps: float
    mode: DroneMode
    source: Literal["dock_cam", "drone_cam", "none"]
    observed_zones: list[str]

    @property
    def airborne(self) -> bool:
        return self.mode != "docked"


class Frame(BaseModel):
    frame_id: int
    ts: datetime
    description: str  # "Frame 12: blue truck at gate" style text, or a VLM caption
    telemetry: Telemetry
    image_path: str | None = None  # set when the frame came from real video


class Detection(BaseModel):
    """One object seen in one frame, as perception understood it."""

    frame_id: int
    ts: datetime
    zone: str
    cls: ObjectClass
    subtype: str  # pickup, sedan, van, dog, cat, smoke, person...
    color: str | None = None
    make: str | None = None
    model: str | None = None
    plate: str | None = None
    attributes: list[str] = Field(default_factory=list)  # "dark hoodie", "with dog"...
    activity: str | None = None  # entering, parked, standing, trying the latch...
    detail: Literal["near", "far"] = "near"
    text: str = ""  # the clause this detection was parsed from
    entity_id: str | None = None  # filled in by entity memory


class Entity(BaseModel):
    entity_id: str
    cls: ObjectClass
    subtype: str
    color: str | None = None
    make: str | None = None
    model: str | None = None
    plate: str | None = None
    attributes: list[str] = Field(default_factory=list)
    first_seen: datetime
    last_seen: datetime
    days_seen: list[str] = Field(default_factory=list)
    sightings: int = 0

    @property
    def label(self) -> str:
        if self.cls == "vehicle":
            name = " ".join(p for p in [self.make, self.model] if p) or self.subtype
            parts = [self.color.capitalize() if self.color else None, name]
            if self.make and self.subtype not in (self.model or "").lower():
                parts.append(self.subtype)
            return " ".join(p for p in parts if p)
        if self.cls == "person":
            if self.attributes:
                return "Person " + ", ".join(self._person_bits())
            return "Unidentified person"
        if self.cls == "animal":
            return (self.color + " " if self.color else "").capitalize() + self.subtype
        return self.subtype.capitalize()

    def _person_bits(self) -> list[str]:
        bits = []
        for a in self.attributes:
            bits.append(a if a.startswith("with ") else f"in {a}")
        return bits


class Segment(BaseModel):
    """A continuous stay of one entity in one zone (what logs and dwell rules use)."""

    seg_id: int
    entity_id: str
    zone: str
    start: datetime
    end: datetime
    activities: list[str] = Field(default_factory=list)
    frame_ids: list[int] = Field(default_factory=list)

    @property
    def dwell_s(self) -> float:
        return (self.end - self.start).total_seconds()


class LogEntry(BaseModel):
    ts: datetime
    text: str
    entity_id: str | None = None
    zone: str | None = None
    frame_id: int | None = None
    kind: Literal["sighting", "drone", "system"] = "sighting"
    phrase: str | None = None  # sighting text without the label, so it can be re-labelled later


class Alert(BaseModel):
    alert_id: str
    ts: datetime
    rule_id: str
    category: Literal["security", "safety"]
    severity: Severity
    title: str
    message: str  # the one-liner, e.g. "Person loitering at main gate, 00:01."
    zone: str | None = None
    entity_ids: list[str] = Field(default_factory=list)
    frame_ids: list[int] = Field(default_factory=list)
    why: list[str] = Field(default_factory=list)  # human-readable reasoning chain
    anomaly: float = 0.0  # 0 = completely routine for this property, 1 = never seen
    incident_id: str | None = None


class DroneCommand(BaseModel):
    ts: datetime
    command: Literal["launch_track", "spotlight_on", "resume_patrol", "rtd", "hold_launch", "launch_patrol"]
    zone: str | None = None
    entity_id: str | None = None
    reason: str
    issued_by: str = "policy"  # policy | scheduler | alert id


class Assessment(BaseModel):
    """The slow-path reasoner's view of an incident (LLM or deterministic fallback)."""

    headline: str
    narrative: str
    threat_level: Literal["low", "medium", "high", "critical"]
    confidence: float = Field(ge=0, le=1)
    linked_evidence: list[str] = Field(default_factory=list)
    recommended_actions: list[str] = Field(default_factory=list)
    false_alarm_check: str = ""
    source: Literal["llm", "fallback"] = "fallback"


class Incident(BaseModel):
    incident_id: str
    opened: datetime
    updated: datetime
    severity: Severity
    zones: list[str] = Field(default_factory=list)
    entity_ids: list[str] = Field(default_factory=list)
    alert_ids: list[str] = Field(default_factory=list)
    assessment: Assessment | None = None
