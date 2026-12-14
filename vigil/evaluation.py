"""Does it work? Randomised scenario testing.

The agent learns the 7 routine days once. Then for each trial we copy that learned state
and run one fresh day with 1-2 randomly timed incidents injected (intruders, a fence climb,
a circling car, a shed fire, a storm) or benign look-alikes (owner home late, a daytime
visitor). We measure:
  * detection rate per incident type, and time-to-detect
  * benign traps that wrongly raised a medium+ security alert
  * false alarms: medium+ security alerts that match no injected incident
  * for misses, whether the camera could even see the zone (a coverage gap, not a logic bug)
"""
from __future__ import annotations

import copy
import json
import random
import statistics
from collections import defaultdict
from datetime import timedelta
from pathlib import Path

from .agent import VigilAgent
from datetime import time

from .drone import PATROL_ROUTE, DroneSim, PatrolConfig, World
from .index import FrameIndex
from .reasoner import fallback
from .scenarios import DEMO_DAY, Injected, baseline_plans, incident_day
from .schema import SEVERITY_RANK, Alert
from .simulation import run_day

GRACE = timedelta(minutes=10)
RESULTS_PATH = Path(__file__).resolve().parent.parent / "data" / "eval_results.json"


def _learned_agent() -> VigilAgent:
    agent = VigilAgent(index=FrameIndex(":memory:"))
    drone = DroneSim(World([]))
    for plan in baseline_plans():
        run_day(plan, agent, drone)
    return agent


def score_incident(inc: Injected, alerts: list[Alert]) -> dict:
    window = [a for a in alerts if inc.start - timedelta(seconds=1) <= a.ts <= inc.end + GRACE]
    if inc.expect_rules:
        hits = [a for a in window if a.rule_id in inc.expect_rules]
        first = min((a.ts for a in hits), default=None)
        return {"kind": inc.kind, "expected": sorted(inc.expect_rules), "detected": bool(hits),
                "rules_fired": sorted({a.rule_id for a in window}),
                "time_to_detect_s": (first - inc.start).total_seconds() if first else None,
                "start": inc.start.isoformat(), "benign": False}
    bad = [a for a in window if a.category == "security" and SEVERITY_RANK[a.severity] >= 2]
    return {"kind": inc.kind, "expected": [], "detected": not bad, "rules_fired": sorted({a.rule_id for a in window}),
            "time_to_detect_s": None, "start": inc.start.isoformat(), "benign": True}


def _coverage(agent: VigilAgent, inc: Injected, zone: str | None) -> float | None:
    if zone is None:
        return None
    frames = agent.index.frames_between(inc.start, inc.end, limit=10000)
    if not frames:
        agent.index.flush()
        frames = agent.index.frames_between(inc.start, inc.end, limit=10000)
    seen = sum(1 for f in frames if zone in (f["observed"] or "").split(","))
    return round(seen / len(frames), 2) if frames else 0.0


ZONE_OF = {"gate_loiter": "main_gate", "pool_intruder": "pool", "fence_climb": "east_fence",
           "circling_car": "main_gate", "shed_fire": "shed"}


STRATEGIES = {
    "A. Baseline schedule": PatrolConfig(name="baseline"),
    "B. Dense night patrols": PatrolConfig(
        name="dense", patrol_minutes=10,
        patrol_times=[time(h, m) for h in (7, 10, 12, 14, 15, 17, 20) for m in (0,)] +
                     [time(h, m) for h in (21, 22, 23, 0, 1, 2, 3, 4, 5) for m in (0, 30)]),
    "C. Risk-weighted route": PatrolConfig(
        name="weighted", route=["main_gate", "pool", "east_fence", "shed", "garden", "east_fence", "pool", "porch",
                                "driveway", "garage"]),
    "D. Baseline + fixed sensors": PatrolConfig(name="sensors", sensor_zones=("pool", "shed", "east_fence", "garden")),
}


def run(trials: int = 40, seed: int = 2026, save: bool = True, config: PatrolConfig | None = None) -> dict:
    base = _learned_agent()
    rng = random.Random(seed)
    config = config or PatrolConfig()
    flight_ticks = 0
    launches = 0
    results, false_alarms, per_day_fa = [], [], []
    for i in range(trials):
        day = DEMO_DAY + timedelta(days=1 + i)
        plan = incident_day(day, rng)
        agent = VigilAgent(index=FrameIndex(":memory:"), memory=copy.deepcopy(base.memory),
                           rules=copy.deepcopy(base.rules), reasoner=fallback)
        n_before = len(agent.rules.alerts)
        state = {"prev": "docked"}

        def count(frame, state=state):
            nonlocal flight_ticks, launches
            m = frame.telemetry.mode
            flight_ticks += m != "docked"
            launches += m != "docked" and state["prev"] == "docked"
            state["prev"] = m

        run_day(plan, agent, DroneSim(World([]), config=copy.deepcopy(config)), on_frame=count)
        agent.index.flush()
        alerts = agent.rules.alerts[n_before:]
        for inc in plan.injected:
            r = score_incident(inc, alerts)
            r["day"] = day.isoformat()
            if not r["detected"] and not r["benign"]:
                r["zone_coverage"] = _coverage(agent, inc, ZONE_OF.get(inc.kind))
            results.append(r)
        windows = [(inc.start - timedelta(seconds=1), inc.end + GRACE) for inc in plan.injected]
        fa = [a for a in alerts if a.category == "security" and SEVERITY_RANK[a.severity] >= 2
              and not any(s <= a.ts <= e for s, e in windows)]
        per_day_fa.append(len(fa))
        false_alarms += [{"day": day.isoformat(), "ts": a.ts.isoformat(), "rule": a.rule_id, "message": a.message}
                         for a in fa]

    by_kind: dict[str, list[dict]] = defaultdict(list)
    for r in results:
        by_kind[r["kind"]].append(r)
    table = []
    for kind, rs in sorted(by_kind.items()):
        ttd = [r["time_to_detect_s"] for r in rs if r["time_to_detect_s"] is not None]
        table.append({"incident": kind, "benign_trap": rs[0]["benign"], "trials": len(rs),
                      "passed": sum(r["detected"] for r in rs),
                      "pass_rate": round(sum(r["detected"] for r in rs) / len(rs), 2),
                      "median_time_to_detect_s": statistics.median(ttd) if ttd else None})
    threats = [r for r in results if not r["benign"]]
    summary = {
        "strategy": config.name, "trials": trials, "seed": seed,
        "flight_min_per_day": round(flight_ticks * 0.5 / trials, 1),
        "launches_per_day": round(launches / trials, 1),
        "detection_rate": round(sum(r["detected"] for r in threats) / max(1, len(threats)), 3),
        "benign_pass_rate": round(sum(r["detected"] for r in results if r["benign"]) /
                                  max(1, sum(r["benign"] for r in results)), 3),
        "false_alarms_per_day": round(sum(per_day_fa) / trials, 2),
        "by_kind": table,
        "misses": [r for r in threats if not r["detected"]],
        "false_alarms": false_alarms[:30],
    }
    return summary


def compare(trials: int = 40, seed: int = 2026, save: bool = True) -> dict:
    """Same random incidents (same seed) under each coverage strategy."""
    out = {name: run(trials, seed, save=False, config=cfg) for name, cfg in STRATEGIES.items()}
    if save:
        RESULTS_PATH.parent.mkdir(exist_ok=True)
        RESULTS_PATH.write_text(json.dumps(out, indent=1), "utf-8")
    return out


if __name__ == "__main__":
    res = compare()
    for name, s in res.items():
        print(f"{name:32s} detect {s['detection_rate']:.0%}  benign ok {s['benign_pass_rate']:.0%}  "
              f"false alarms/day {s['false_alarms_per_day']}  flight {s['flight_min_per_day']} min/day  "
              f"launches {s['launches_per_day']}/day")
        print("   ", {r['incident']: r['pass_rate'] for r in s['by_kind']})
