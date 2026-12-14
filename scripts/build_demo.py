"""Precompute everything the deployed app shows.

    uv run python scripts/build_demo.py            # uses Claude if ANTHROPIC_API_KEY is set
    VIGIL_DISABLE_LLM=1 uv run python scripts/build_demo.py   # deterministic fallbacks only

Writes data/vigil.db (frame index + state), data/llm_cache.json (Claude responses, so the
deployed app shows them without calling the API again) and data/eval_results.json.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vigil import evaluation, llm  # noqa: E402
from vigil.simulation import DB_PATH, build_demo  # noqa: E402

t0 = time.time()
print(f"LLM enabled: {llm.enabled()} (model {llm.MODEL})")
agent = build_demo(DB_PATH, use_llm=llm.enabled())
print(f"demo built in {time.time() - t0:.1f}s: {len(agent.rules.alerts)} alerts, {len(agent.incidents)} incidents")
for ts, iid, a in agent.assessments:
    print(f"  {ts:%H:%M} {iid} [{a.source}] {a.headline}")
print("summary:", agent.index.kv("summary"))
if "--skip-eval" not in sys.argv:
    res = evaluation.compare()
    for name, s in res.items():
        print(f"  {name:30s} detected {s['detection_rate']:.0%}, false alarms/day {s['false_alarms_per_day']}")
print(f"done in {time.time() - t0:.1f}s")
