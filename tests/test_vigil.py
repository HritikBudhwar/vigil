"""Behavioural tests: what the agent logs, alerts on, ignores, remembers and does with the drone."""
from datetime import datetime

from vigil import qa, rule_builder
from vigil.agent import VigilAgent
from vigil.drone import DroneSim, World
from vigil.memory import EntityMemory
from vigil.perception import parse_description
from vigil.scenarios import Scene
from vigil.schema import DroneCommand, Frame, Telemetry

T = datetime(2026, 12, 14, 12, 0)


def frame(desc: str, ts: datetime = T, source: str = "drone_cam", zones=("main_gate",), fid: int = 1, **tel) -> Frame:
    t = dict(ts=ts, x=5, y=40, alt_m=30, heading_deg=0, battery_pct=80, wind_mps=3, mode="patrol",
             source=source, observed_zones=list(zones))
    t.update(tel)
    return Frame(frame_id=fid, ts=ts, description=desc, telemetry=Telemetry(**t))


def night_alerts(agent, rule_id=None):
    return [a for a in agent.rules.alerts if a.ts >= datetime(2026, 12, 14, 6)
            and (rule_id is None or a.rule_id == rule_id)]


# ----------------------------------------------------------------------------- perception
def test_parses_the_assignment_style_frame():
    dets = parse_description(frame("Frame 1: blue truck at gate"))
    assert len(dets) == 1
    d = dets[0]
    assert (d.cls, d.subtype, d.color, d.zone) == ("vehicle", "truck", "blue", "main_gate")


def test_parses_make_model_plate_and_people_attributes():
    dets = parse_description(frame("grey Toyota Camry sedan with plate KA05MX4471 driving slowly past the main gate; "
                                   "person in dark hoodie trying the latch on the main gate"))
    car, person = dets
    assert (car.make, car.model, car.plate, car.activity) == ("Toyota", "Camry", "KA05MX4471", "passing slowly")
    assert person.attributes == ["dark hoodie"] and person.activity == "trying the latch"


def test_garbage_and_empty_frames_do_not_crash():
    for desc in ["", "no activity, clear view of main gate", "%%%% ???", "Frame 9:", "spotlight illuminating the scene"]:
        assert parse_description(frame(desc)) == []


# ----------------------------------------------------------------------------- logging + memory
def test_truck_logged_correctly(demo):
    texts = [l["text"] for l in demo.index.logs(day="2026-12-14", kind="sighting")]
    assert "Blue Ford F150 pickup spotted at garage (parked), 12:00." in texts


def test_close_up_identification_is_logged(demo):
    assert any("Close-up identified V-01 as Blue Ford F150 pickup (earlier logged as 'Blue pickup')" in l.text
               for l in demo.logs)


def test_truck_entered_twice_today(demo):
    v01 = next(e for e in demo.memory.entities.values() if e.make == "Ford")
    entries = demo.memory.entries(v01.entity_id, "2026-12-14")
    assert [s.start.strftime("%H:%M") for s in entries] == ["11:58", "18:05"]


def test_far_view_and_close_up_merge_into_one_entity():
    mem = EntityMemory()
    far = parse_description(frame("person standing at the main gate", source="dock_cam", zones=("main_gate", "driveway")))[0]
    e1, _, _ = mem.observe(far, set())
    near = parse_description(frame("person in dark hoodie trying the latch on the main gate",
                                   ts=T.replace(second=30)))[0]
    e2, _, _ = mem.observe(near, set())
    assert e1.entity_id == e2.entity_id and e2.label == "Person in dark hoodie"


def test_vague_detection_is_never_matched_to_a_known_person(demo):
    """An unknown 'person' at night must not be mistaken for the owner just because both are 'person'."""
    intruder = next(e for e in demo.memory.entities.values() if "dark hoodie" in e.attributes)
    assert intruder.days_seen == ["2026-12-14"]


# ----------------------------------------------------------------------------- alerts
def test_alert_raised_at_midnight_for_loitering(demo):
    r1 = [a for a in night_alerts(demo, "R1") if a.zone == "main_gate"]
    assert r1, "expected a loitering alert at the main gate"
    a = r1[0]
    assert a.severity == "high" and a.ts.strftime("%H:%M") == "00:02"
    assert a.message == "Person in dark hoodie loitering at main gate, 00:02."
    assert any("2 min" in w for w in a.why) and a.frame_ids


def test_tampering_circling_car_and_fire_are_detected(demo):
    assert night_alerts(demo, "R6")[0].message.startswith("Person in dark hoodie attempting entry")
    assert night_alerts(demo, "R4")[0].ts.strftime("%H:%M") == "23:52"  # second pass, not the first
    fire = night_alerts(demo, "R5")
    assert fire and fire[0].severity == "critical" and fire[0].category == "safety"


def test_sedan_and_person_grouped_into_one_incident(demo):
    r4, r1 = night_alerts(demo, "R4")[0], night_alerts(demo, "R1")[0]
    assert r4.incident_id == r1.incident_id
    inc = demo.incidents[r1.incident_id]
    assert inc.severity == "high" and len(inc.entity_ids) == 2


def test_trap_owner_dog_walk_is_suppressed_not_alerted(demo):
    walker = next(e for e in demo.memory.entities.values() if "with dog" in e.attributes)
    today = [a for a in night_alerts(demo) if walker.entity_id in a.entity_ids]
    assert today == []
    assert any(s.entity_id == walker.entity_id and "routine" in s.reason for s in demo.rules.suppressed
               if s.ts >= datetime(2026, 12, 14, 6))


def test_trap_cat_at_fence_raises_nothing(demo):
    cats = {e.entity_id for e in demo.memory.entities.values() if e.cls == "animal"}
    assert not [a for a in demo.rules.alerts if set(a.entity_ids) & cats]


def test_baseline_learning_curve(demo):
    """Day 1-2 the dog walk is unknown and alerts; from day 3 it is routine."""
    by_day = {}
    for a in demo.rules.alerts:
        if a.rule_id == "R2" and a.ts < datetime(2026, 12, 14, 6):
            by_day.setdefault(a.ts.date().isoformat(), []).append(a)
    assert sorted(by_day) == ["2026-12-07", "2026-12-08"]


def test_telemetry_alerts_are_edge_triggered(demo):
    wind = night_alerts(demo, "S3")
    assert len(wind) == 1  # 45 minutes of high wind = one alert, not 90


# ----------------------------------------------------------------------------- drone loop
def test_battery_handoff_flags_coverage_gap_and_relaunches(demo):
    cmds = [(c, ok) for c, ok, _ in demo.commands if c.ts >= datetime(2026, 12, 15)]
    rtd = [c for c, _ in cmds if c.command == "rtd" and "COVERAGE GAP" in c.reason]
    relaunch = [c for c, ok in cmds if c.command == "launch_track" and "re-check" in c.reason and ok]
    assert rtd and relaunch and relaunch[0].ts > rtd[0].ts


def test_wind_blocks_scheduled_patrol(demo):
    assert any("15:00 patrol skipped: wind" in l.text for l in demo.logs)


def test_firmware_refuses_launch_in_high_wind():
    drone = DroneSim(World([]))
    ok, note = drone.apply(DroneCommand(ts=T, command="launch_track", zone="pool", reason="test"), wind=15)
    assert not ok and "wind" in note


def test_out_of_order_and_duplicate_frames_do_not_crash():
    agent = VigilAgent()
    f = frame("blue Ford F150 pickup truck parked at the garage", zones=("garage",))
    agent.process(f)
    agent.process(f)  # duplicate
    agent.process(frame("blue Ford F150 pickup truck parked at the garage", ts=T.replace(hour=11), zones=("garage",), fid=2))
    assert len(agent.memory.entities) == 1


def test_scene_text_matches_parser_for_every_actor():
    from vigil.scenarios import ACTORS

    for actor in ACTORS:
        s = Scene(actor, "driveway", T, T, "")
        assert parse_description(frame(s.near_text(), zones=("driveway",))), actor


# ----------------------------------------------------------------------------- index + Q&A + rules
def test_index_query_by_object_and_time(demo):
    trucks = demo.index.detections("truck", day="2026-12-14")
    assert trucks and all(d["subtype"] in ("pickup", "truck") for d in trucks)
    frames = demo.index.frames_between("2026-12-15T00:00:00", "2026-12-15T00:05:00", only_objects=True)
    assert frames and all("00:0" in f["ts"] for f in frames)
    assert any("hoodie" in r["description"] for r in demo.index.search("hoodie"))


def test_offline_qa_counts_entries(demo):
    ans = qa.offline_answer(demo.index, "How many times did the blue Ford F150 enter today?")
    assert "2 times" in ans.text and ans.frame_ids


def test_rule_builder_compiles_and_backtests(demo):
    rule, how = rule_builder.compile_rule("Tell me if a person stays at the main gate for more than 2 minutes after 10pm")
    assert how == "offline" and rule.type == "dwell" and rule.zones == ["main_gate"]
    hits = rule_builder.backtest(rule, demo.index)
    assert len(hits) == 1 and "dark hoodie" in hits[0]["entity"]
