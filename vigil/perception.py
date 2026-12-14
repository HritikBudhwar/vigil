"""Perception: frame -> structured detections.

Two interchangeable front-ends produce the same `Detection` objects:

1. `parse_description()` parses the simulator's text frames ("blue Ford F150 pickup
   truck entering through the main gate"). It is deterministic, fast and testable.
2. `caption_image()` sends a real video frame to a vision-language model (Claude) and
   gets back a caption plus structured detections in the same schema. This is used by
   scripts/caption_video.py for real drone footage.

Everything downstream (memory, rules, index, Q&A) is identical for both.
"""
from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field

from .property_map import ZONES
from .schema import Detection, Frame

COLORS = ["blue", "grey", "gray", "white", "black", "red", "silver", "green", "yellow", "orange", "brown", "dark"]
MAKES = ["ford", "toyota", "honda", "hyundai", "tesla", "maruti", "suzuki", "mahindra", "tata", "kia", "bmw",
         "mercedes", "audi", "volkswagen", "nissan", "chevrolet"]

# (phrase, class, subtype); longest phrases first so "pickup truck" wins over "truck"
NOUNS: list[tuple[str, str, str]] = sorted([
    ("pickup truck", "vehicle", "pickup"), ("pickup", "vehicle", "pickup"), ("truck", "vehicle", "truck"),
    ("sedan", "vehicle", "sedan"), ("suv", "vehicle", "suv"), ("van", "vehicle", "van"), ("car", "vehicle", "car"),
    ("motorcycle", "vehicle", "motorcycle"), ("scooter", "vehicle", "motorcycle"),
    ("person", "person", "person"), ("people", "person", "person"), ("man", "person", "person"),
    ("woman", "person", "person"), ("courier", "person", "person"), ("child", "person", "person"),
    ("gardener", "person", "person"),
    ("small animal", "animal", "small animal"), ("dog", "animal", "dog"), ("cat", "animal", "cat"),
    ("deer", "animal", "deer"), ("fox", "animal", "fox"),
    ("smoke", "hazard", "smoke"), ("fire", "hazard", "fire"), ("flames", "hazard", "fire"),
], key=lambda n: -len(n[0]))

ZONE_WORDS = [("main gate", "main_gate"), ("driveway", "driveway"), ("garage", "garage"), ("porch", "porch"),
              ("garden", "garden"), ("pool", "pool"), ("shed", "shed"), ("east fence", "east_fence"),
              ("fence", "east_fence"), ("gate", "main_gate")]

# normalised activity vocabulary, most specific first
ACTIVITIES = [
    ("trying the latch", "trying the latch"), ("forcing", "forcing entry"), ("climbing", "climbing"),
    ("looking through", "looking through gate"), ("checking the fence", "checking fence"),
    ("headlights off", "stopped, lights off"), ("driving slowly past", "passing slowly"),
    ("driving away", "leaving"), ("exiting", "exiting"), ("leaving a parcel", "delivering"),
    ("carrying a parcel", "delivering"), ("entering", "entering"), ("driving up", "arriving"),
    ("driving down", "departing"), ("parked", "parked"), ("stopped", "stopped"),
    ("trimming", "gardening"), ("walking a dog", "walking dog"), ("walking back", "walking"),
    ("walking", "walking"), ("standing", "standing"), ("rising", "rising"),
]

CLOTHING = r"(?:hoodie|jacket|vest|overalls|shirt|coat|uniform|cap|dress|t-shirt|raincoat|helmet)"
_CLOTHES_RE = re.compile(rf"\bin (?:a |an )?((?:[a-z\-]+ ){{0,3}}?{CLOTHING}(?: and (?:[a-z\-]+ )?{CLOTHING})?)")
_MAKE_RE = re.compile(rf"\b({'|'.join(MAKES)})\s+([a-z0-9][\w-]*)", re.I)
_PLATE_RE = re.compile(r"\bplate\s+([A-Z0-9-]{5,})")


def _first_noun(clause: str) -> tuple[int, str, str, str] | None:
    low = clause.lower()
    best = None
    for phrase, cls, sub in NOUNS:
        m = re.search(rf"\b{re.escape(phrase)}\b", low)
        if m and (best is None or m.start() < best[0]):
            best = (m.start(), phrase, cls, sub)
    return best


def _zone(clause: str, fallback: str | None) -> str | None:
    low = clause.lower()
    hits = [(low.find(w), z) for w, z in ZONE_WORDS if w in low]
    return min(hits)[1] if hits else fallback


def parse_clause(clause: str, frame: Frame) -> Detection | None:
    noun = _first_noun(clause)
    if noun is None:
        return None
    pos, phrase, cls, sub = noun
    low = clause.lower()
    observed = frame.telemetry.observed_zones
    zone = _zone(clause, observed[0] if len(observed) == 1 else None)
    if zone is None:
        return None
    color = make = model = plate = None
    attributes: list[str] = []
    if cls == "vehicle":
        before = low[:pos].split()[-4:]
        color = next((c for c in before if c in COLORS), None)
        if m := _MAKE_RE.search(clause):
            make, model = m.group(1).capitalize(), m.group(2).upper() if m.group(2).isalnum() and any(ch.isdigit() for ch in m.group(2)) else m.group(2).capitalize()
        if m := _PLATE_RE.search(clause):
            plate = m.group(1)
        if "delivery" in low:
            attributes.append("delivery")
    elif cls == "person":
        if m := _CLOTHES_RE.search(low):
            attributes.append(m.group(1).strip())
        if re.search(r"\b(walking|with) (a |the )?dog\b", low):
            attributes.append("with dog")
        if "courier" in low:
            attributes.append("courier")
    elif cls in ("animal", "hazard"):
        before = low[:pos].split()[-2:]
        color = next((c for c in before if c in COLORS), None)
    activity = next((norm for key, norm in ACTIVITIES if key in low), None)
    if color == "gray":
        color = "grey"
    detail: Literal["near", "far"] = "far" if frame.telemetry.source == "dock_cam" else "near"
    return Detection(frame_id=frame.frame_id, ts=frame.ts, zone=zone, cls=cls, subtype=sub, color=color,
                     make=make, model=model, plate=plate, attributes=attributes, activity=activity,
                     detail=detail, text=clause.strip())


def parse_description(frame: Frame) -> list[Detection]:
    """Turn a text frame into detections. One clause (split on ';') = one object."""
    text = frame.description
    if ":" in text and text.lower().startswith("frame"):
        text = text.split(":", 1)[1]
    out = []
    for clause in text.split(";"):
        if clause.strip() and not clause.strip().startswith(("no activity", "camera stowed", "spotlight")):
            if (d := parse_clause(clause, frame)) is not None:
                out.append(d)
    return out


# --------------------------------------------------------------------------- VLM front-end

class VLMObject(BaseModel):
    cls: Literal["person", "vehicle", "animal", "hazard"]
    subtype: str = Field(description="e.g. pickup, sedan, van, suv, motorcycle, person, dog, cat, smoke, fire")
    color: str | None = None
    make: str | None = None
    model: str | None = None
    attributes: list[str] = Field(default_factory=list, description="clothing, carried items, companions")
    activity: str | None = Field(default=None, description="short verb phrase: walking, parked, entering...")
    zone: str | None = Field(default=None, description=f"one of {list(ZONES)} if identifiable, else null")


class VLMFrame(BaseModel):
    caption: str = Field(description="one factual sentence describing the security-relevant content")
    objects: list[VLMObject]


VLM_SYSTEM = (
    "You are the perception module of a drone security system watching a residential property. "
    "Describe only what is visible. Be specific about vehicles (colour, type, make/model only if clearly "
    "identifiable) and people (clothing, what they carry, what they are doing). Do not speculate about "
    "intent; that is done later by the reasoning module. If nothing security-relevant is visible, "
    "return an empty object list and a short caption of the scene."
)


def caption_image(jpeg_b64: str, frame: Frame) -> tuple[str, list[Detection]] | None:
    """Real-video path: one VLM call per sampled frame. Returns (caption, detections)."""
    from . import llm

    tel = frame.telemetry
    prompt = (f"Frame {frame.frame_id} at {frame.ts:%H:%M:%S}. Drone telemetry: altitude {tel.alt_m} m, "
              f"heading {tel.heading_deg} deg, observing zone(s) {tel.observed_zones}. "
              "Return the caption and every person, vehicle, animal or hazard you can see.")
    image = {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": jpeg_b64}}
    out = llm.structured(VLM_SYSTEM, prompt, VLMFrame, effort="low", images=[image])
    if out is None:
        return None
    dets = []
    for o in out.objects:
        zone = o.zone if o.zone in ZONES else (tel.observed_zones[0] if tel.observed_zones else "main_gate")
        dets.append(Detection(frame_id=frame.frame_id, ts=frame.ts, zone=zone, cls=o.cls, subtype=o.subtype.lower(),
                              color=(o.color or None), make=o.make, model=o.model, attributes=o.attributes,
                              activity=o.activity, detail="near", text=out.caption))
    return out.caption, dets
