"""Closed-loop simulation: world -> drone/camera -> agent -> drone commands -> world..."""
from __future__ import annotations

import json
import time as _time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Callable

from .agent import VigilAgent
from .drone import TICK_S, DroneSim, World
from .index import FrameIndex
from .scenarios import DEMO_DAY, DayPlan, at, baseline_plans, demo_day

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DB_PATH = DATA_DIR / "vigil.db"


def run_day(plan: DayPlan, agent: VigilAgent, drone: DroneSim, *, seed: int = 0,
            on_frame: Callable | None = None) -> None:
    drone.world = World(list(plan.scenes), list(plan.wind_events), seed=seed or plan.day.toordinal())
    ts = at(plan.day, "06:00")
    end = ts + timedelta(days=1)
    while ts < end:
        frames = drone.step(ts)
        for msg in drone.events:
            agent.system_log(ts, msg)
        for frame in frames:
            for cmd in agent.process(frame):
                ok, note = drone.apply(cmd, frame.telemetry.wind_mps)
                agent.record_command(cmd, ok, note)
        if on_frame:
            on_frame(frames[0])
        ts += timedelta(seconds=TICK_S)


def build_demo(db_path: Path | str = DB_PATH, *, use_llm: bool = True, baseline_days: int = 7,
               verbose: bool = True) -> VigilAgent:
    """7 routine days (the agent learns the property) followed by the scripted demo day."""
    from . import reasoner, summary

    db_path = Path(db_path)
    if str(db_path) != ":memory:":
        db_path.parent.mkdir(exist_ok=True)
        if db_path.exists():
            db_path.unlink()
    agent = VigilAgent(index=FrameIndex(db_path))
    drone = DroneSim(World([]))
    t0 = _time.time()
    for plan in baseline_plans(days=baseline_days, start=DEMO_DAY - timedelta(days=baseline_days)):
        run_day(plan, agent, drone)
        if verbose:
            print(f"  baseline {plan.day} done ({_time.time() - t0:.1f}s), entities so far: {len(agent.memory.entities)}")
    agent.reasoner = reasoner.assess if use_llm else reasoner.fallback
    run_day(demo_day(DEMO_DAY), agent, drone)
    if verbose:
        print(f"  demo day done ({_time.time() - t0:.1f}s)")
    kv = {"demo_day": DEMO_DAY.isoformat(), "built_at": datetime.now().isoformat(timespec="seconds"),
          "suppressed": json.dumps([{"ts": s.ts.isoformat(), "rule_id": s.rule_id, "entity_id": s.entity_id,
                                     "zone": s.zone, "reason": s.reason} for s in agent.rules.suppressed]),
          "incidents": json.dumps([i.model_dump(mode="json") for i in agent.incidents.values()]),
          "assessments": json.dumps([{"ts": ts.isoformat(), "incident_id": iid, **a.model_dump(mode="json")}
                                     for ts, iid, a in agent.assessments]),
          "commands": json.dumps([{**c.model_dump(mode="json"), "ok": ok, "note": note}
                                  for c, ok, note in agent.commands])}
    agent.index.write_state(agent.memory, agent.rules.alerts, agent.logs, kv)
    s = summary.day_summary(agent.index, DEMO_DAY.isoformat(), use_llm=use_llm)
    agent.index.write_state(agent.memory, agent.rules.alerts, agent.logs, {"summary": s})
    return agent


def demo_date() -> date:
    return DEMO_DAY
