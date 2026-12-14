"""Frame-by-frame index in SQLite (with FTS5 full-text search).

Every frame is stored with its timestamp, telemetry and description; every detection is
stored with its object class, attributes, zone and resolved entity. That supports:
  * by time      -> frames_between("23:30", "00:30")
  * by object    -> detections(term="truck")  ("show all truck events")
  * by entity    -> segments(entity_id="V-01")
  * free text    -> search("hoodie gate")

Production note: the same schema maps onto Postgres + TimescaleDB (time partitioning)
with pgvector for embedding search. SQLite keeps the prototype dependency-free.
"""
from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime
from pathlib import Path

from .property_map import op_day, zone_label
from .schema import Detection, Frame

SCHEMA = """
CREATE TABLE IF NOT EXISTS frames(
  frame_id INTEGER PRIMARY KEY, ts TEXT, op_day TEXT, source TEXT, observed TEXT, description TEXT,
  x REAL, y REAL, alt REAL, heading REAL, battery REAL, wind REAL, mode TEXT, n_objects INTEGER, image_path TEXT);
CREATE INDEX IF NOT EXISTS ix_frames_ts ON frames(ts);
CREATE VIRTUAL TABLE IF NOT EXISTS frames_fts USING fts5(description, content='frames', content_rowid='frame_id');
CREATE TABLE IF NOT EXISTS detections(
  id INTEGER PRIMARY KEY AUTOINCREMENT, frame_id INTEGER, ts TEXT, op_day TEXT, zone TEXT, cls TEXT, subtype TEXT,
  color TEXT, make TEXT, model TEXT, plate TEXT, attributes TEXT, activity TEXT, detail TEXT, text TEXT, entity_id TEXT);
CREATE INDEX IF NOT EXISTS ix_det_ts ON detections(ts);
CREATE INDEX IF NOT EXISTS ix_det_entity ON detections(entity_id);
CREATE INDEX IF NOT EXISTS ix_det_cls ON detections(cls, subtype);
CREATE TABLE IF NOT EXISTS entities(
  entity_id TEXT PRIMARY KEY, cls TEXT, subtype TEXT, label TEXT, color TEXT, make TEXT, model TEXT, plate TEXT,
  attributes TEXT, first_seen TEXT, last_seen TEXT, days_seen TEXT, sightings INTEGER);
CREATE TABLE IF NOT EXISTS segments(
  seg_id INTEGER PRIMARY KEY, entity_id TEXT, zone TEXT, start TEXT, end TEXT, op_day TEXT, dwell_s REAL,
  activities TEXT, frame_ids TEXT);
CREATE TABLE IF NOT EXISTS alerts(
  alert_id TEXT PRIMARY KEY, ts TEXT, op_day TEXT, rule_id TEXT, category TEXT, severity TEXT, title TEXT, message TEXT,
  zone TEXT, entity_ids TEXT, frame_ids TEXT, why TEXT, anomaly REAL, incident_id TEXT);
CREATE TABLE IF NOT EXISTS logs(id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, op_day TEXT, kind TEXT, text TEXT,
  entity_id TEXT, zone TEXT, frame_id INTEGER);
CREATE TABLE IF NOT EXISTS kv(k TEXT PRIMARY KEY, v TEXT);
"""

SYNONYMS = {
    "truck": ("subtype", ["pickup", "truck"]), "trucks": ("subtype", ["pickup", "truck"]),
    "pickup": ("subtype", ["pickup", "truck"]), "car": ("subtype", ["sedan", "suv", "car"]),
    "cars": ("subtype", ["sedan", "suv", "car"]), "sedan": ("subtype", ["sedan"]), "van": ("subtype", ["van"]),
    "suv": ("subtype", ["suv"]), "vehicle": ("cls", ["vehicle"]), "vehicles": ("cls", ["vehicle"]),
    "person": ("cls", ["person"]), "people": ("cls", ["person"]), "persons": ("cls", ["person"]),
    "animal": ("cls", ["animal"]), "animals": ("cls", ["animal"]), "cat": ("subtype", ["cat", "small animal"]),
    "dog": ("attr", ["with dog"]), "smoke": ("cls", ["hazard"]), "fire": ("cls", ["hazard"]),
    "hazard": ("cls", ["hazard"]),
}


def _iso(ts: datetime | str) -> str:
    return ts if isinstance(ts, str) else ts.isoformat(timespec="seconds")


class FrameIndex:
    def __init__(self, path: str | Path = ":memory:"):
        self.path = str(path)
        self.conn = sqlite3.connect(self.path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        self._lock = threading.Lock()
        self._frame_rows: list[tuple] = []
        self._det_rows: list[tuple] = []

    # ------------------------------------------------------------------ writes
    def add_frame(self, f: Frame, dets: list[Detection]) -> None:
        t = f.telemetry
        self._frame_rows.append((f.frame_id, _iso(f.ts), op_day(f.ts), t.source, ",".join(t.observed_zones),
                                 f.description, t.x, t.y, t.alt_m, t.heading_deg, t.battery_pct, t.wind_mps, t.mode,
                                 len(dets), f.image_path))
        for d in dets:
            self._det_rows.append((d.frame_id, _iso(d.ts), op_day(d.ts), d.zone, d.cls, d.subtype, d.color, d.make,
                                   d.model, d.plate, json.dumps(d.attributes), d.activity, d.detail, d.text,
                                   d.entity_id))
        if len(self._frame_rows) >= 1000:
            self.flush()

    def flush(self) -> None:
        with self._lock:
            if self._frame_rows:
                self.conn.executemany(f"INSERT OR REPLACE INTO frames VALUES ({','.join('?' * 15)})", self._frame_rows)
                self.conn.executemany("INSERT INTO frames_fts(rowid, description) VALUES (?, ?)",
                                      [(r[0], r[5]) for r in self._frame_rows])
            if self._det_rows:
                self.conn.executemany(
                    "INSERT INTO detections(frame_id, ts, op_day, zone, cls, subtype, color, make, model, plate, "
                    "attributes, activity, detail, text, entity_id) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    self._det_rows)
            self.conn.commit()
            self._frame_rows, self._det_rows = [], []

    def write_state(self, memory, alerts, logs, kv: dict[str, str]) -> None:
        """Persist entities, segments, alerts and logs (called at the end of a run)."""
        self.flush()
        with self._lock:
            c = self.conn
            c.execute("DELETE FROM entities")
            c.executemany("INSERT INTO entities VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", [
                (e.entity_id, e.cls, e.subtype, e.label, e.color, e.make, e.model, e.plate, json.dumps(e.attributes),
                 _iso(e.first_seen), _iso(e.last_seen), json.dumps(e.days_seen), e.sightings)
                for e in memory.entities.values()])
            c.execute("DELETE FROM segments")
            c.executemany("INSERT INTO segments VALUES (?,?,?,?,?,?,?,?,?)", [
                (s.seg_id, s.entity_id, s.zone, _iso(s.start), _iso(s.end), op_day(s.start), s.dwell_s,
                 json.dumps(s.activities), json.dumps(s.frame_ids)) for s in memory.segments])
            c.execute("DELETE FROM alerts")
            c.executemany("INSERT INTO alerts VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", [
                (a.alert_id, _iso(a.ts), op_day(a.ts), a.rule_id, a.category, a.severity, a.title, a.message, a.zone,
                 json.dumps(a.entity_ids), json.dumps(a.frame_ids), json.dumps(a.why), a.anomaly, a.incident_id)
                for a in alerts])
            c.execute("DELETE FROM logs")
            c.executemany("INSERT INTO logs(ts, op_day, kind, text, entity_id, zone, frame_id) VALUES (?,?,?,?,?,?,?)", [
                (_iso(l.ts), op_day(l.ts), l.kind, self._relabel(l, memory), l.entity_id, l.zone, l.frame_id)
                for l in logs])
            c.executemany("INSERT OR REPLACE INTO kv VALUES (?, ?)", list(kv.items()))
            c.commit()

    @staticmethod
    def _relabel(log, memory) -> str:
        """Sightings are stored with the best identity known now (e.g. 'blue pickup' -> 'Blue Ford F150')."""
        if log.kind == "sighting" and log.phrase and log.entity_id in memory.entities:
            return f"{memory.entities[log.entity_id].label} {log.phrase}"
        return log.text

    # ------------------------------------------------------------------ reads
    def q(self, sql: str, args: tuple | list = ()) -> list[dict]:
        with self._lock:
            return [dict(r) for r in self.conn.execute(sql, args).fetchall()]

    def kv(self, k: str, default: str | None = None) -> str | None:
        r = self.q("SELECT v FROM kv WHERE k=?", (k,))
        return r[0]["v"] if r else default

    def frame(self, frame_id: int) -> dict | None:
        r = self.q("SELECT * FROM frames WHERE frame_id=?", (frame_id,))
        return r[0] if r else None

    def frames_between(self, start: datetime | str, end: datetime | str, *, only_objects: bool = False,
                       limit: int = 500) -> list[dict]:
        sql = "SELECT * FROM frames WHERE ts >= ? AND ts < ?" + (" AND n_objects > 0" if only_objects else "")
        return self.q(sql + " ORDER BY ts LIMIT ?", (_iso(start), _iso(end), limit))

    def search(self, text: str, start: str | None = None, end: str | None = None, limit: int = 50) -> list[dict]:
        terms = [t for t in "".join(ch if ch.isalnum() or ch.isspace() else " " for ch in text).split() if t]
        if not terms:
            return []
        match = " OR ".join(f'"{t}"' for t in terms)
        sql = ("SELECT f.*, bm25(frames_fts) AS score FROM frames_fts JOIN frames f ON f.frame_id = frames_fts.rowid "
               "WHERE frames_fts MATCH ?")
        args: list = [match]
        if start:
            sql += " AND f.ts >= ?"
            args.append(start)
        if end:
            sql += " AND f.ts < ?"
            args.append(end)
        return self.q(sql + " ORDER BY score, f.ts LIMIT ?", (*args, limit))

    def detections(self, term: str | None = None, *, zone: str | None = None, start: str | None = None,
                   end: str | None = None, entity_id: str | None = None, day: str | None = None,
                   limit: int = 500) -> list[dict]:
        sql = ("SELECT d.*, e.label FROM detections d LEFT JOIN entities e ON e.entity_id = d.entity_id WHERE 1=1")
        args: list = []
        if term:
            kind, vals = SYNONYMS.get(term.lower().strip(), (None, None))
            if kind in ("cls", "subtype"):
                sql += f" AND d.{kind} IN ({','.join('?' * len(vals))})"
                args += vals
            elif kind == "attr":
                sql += " AND d.attributes LIKE ?"
                args.append(f"%{vals[0]}%")
            else:
                like = f"%{term.lower()}%"
                sql += " AND (lower(e.label) LIKE ? OR lower(d.text) LIKE ? OR d.entity_id = ?)"
                args += [like, like, term.upper()]
        for col, val in (("zone", zone), ("entity_id", entity_id), ("op_day", day)):
            if val:
                sql += f" AND d.{col} = ?"
                args.append(val)
        if start:
            sql += " AND d.ts >= ?"
            args.append(start)
        if end:
            sql += " AND d.ts < ?"
            args.append(end)
        return self.q(sql + " ORDER BY d.ts LIMIT ?", (*args, limit))

    def segments(self, *, entity_id: str | None = None, day: str | None = None, zone: str | None = None,
                 cls: str | None = None, start: str | None = None, end: str | None = None) -> list[dict]:
        sql = ("SELECT s.*, e.label, e.cls FROM segments s JOIN entities e ON e.entity_id = s.entity_id WHERE 1=1")
        args: list = []
        for col, val in (("s.entity_id", entity_id), ("s.op_day", day), ("s.zone", zone), ("e.cls", cls)):
            if val:
                sql += f" AND {col} = ?"
                args.append(val)
        if start:
            sql += " AND s.end >= ?"
            args.append(start)
        if end:
            sql += " AND s.start < ?"
            args.append(end)
        rows = self.q(sql + " ORDER BY s.start", args)
        for r in rows:
            r["zone_label"] = zone_label(r["zone"])
        return rows

    def entities(self) -> list[dict]:
        return self.q("SELECT * FROM entities ORDER BY cls, entity_id")

    def alerts(self, *, day: str | None = None, min_rank: int = 0) -> list[dict]:
        from .schema import SEVERITY_RANK

        rows = self.q("SELECT * FROM alerts" + (" WHERE op_day = ?" if day else "") + " ORDER BY ts",
                      (day,) if day else ())
        return [r for r in rows if SEVERITY_RANK[r["severity"]] >= min_rank]

    def logs(self, *, day: str | None = None, kind: str | None = None) -> list[dict]:
        sql, args = "SELECT * FROM logs WHERE 1=1", []
        if day:
            sql += " AND op_day = ?"
            args.append(day)
        if kind:
            sql += " AND kind = ?"
            args.append(kind)
        return self.q(sql + " ORDER BY ts, id", args)

    def stats(self, day: str | None = None) -> dict:
        w, a = (" WHERE op_day = ?", (day,)) if day else ("", ())
        one = lambda sql: self.q(sql + w, a)[0]["n"]  # noqa: E731
        return {"frames": one("SELECT COUNT(*) n FROM frames"),
                "frames_with_objects": self.q("SELECT COUNT(*) n FROM frames" + (w + " AND" if w else " WHERE") +
                                              " n_objects > 0", a)[0]["n"],
                "detections": one("SELECT COUNT(*) n FROM detections"),
                "alerts": one("SELECT COUNT(*) n FROM alerts")}
