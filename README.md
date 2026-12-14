# Vigil: a drone security analyst agent

Vigil watches a property through a docked drone and a fixed dock camera. It turns every
frame into an indexed, searchable record. It remembers who and what it has seen before,
learns what a normal day looks like, raises alerts with the reason attached, and decides
what the drone should do next. It knows when it is blind: low battery, wind above the
flight limit, or a zone no camera covers.

> **Why it is different:** most prototypes stop at "detect object, then alert". Vigil
> closes the loop. Its alerts send the drone to look, and every miss can be traced to a
> camera or sensor gap. A 40-day randomised evaluation showed that the misses come from
> where the cameras are, not from the reasoning. Adding four cheap fixed sensors took
> detection from 71% to 100% for about one extra flight minute per day.

## Run it locally

```bash
uv sync                                   # Python 3.12, installs dependencies
uv run streamlit run app.py               # opens http://localhost:8501
uv run pytest -q                          # 23 tests
```

Without an API key everything still works: every LLM step has a deterministic fallback,
and the page labels each output with where it came from (`llm` or `fallback`).

### Turning on Claude

```bash
ant auth login        # or: export ANTHROPIC_API_KEY=...
uv run python scripts/build_demo.py      # rebuilds data/vigil.db, caches Claude outputs
```

`build_demo.py` simulates 7 baseline days plus the demo day, asks Claude for incident
assessments and the day summary, and stores the answers in `data/llm_cache.json`. The
deployed app replays that cache, so the demo works the same on every run. A live API
call is needed only for new questions in **Ask Vigil** and for the plain-English rule
builder.

Environment switches:

| Variable | Effect |
|---|---|
| `ANTHROPIC_API_KEY` | API key (also read from Streamlit secrets) |
| `VIGIL_MODEL` | Model override (default `claude-opus-5-5`) |
| `VIGIL_DISABLE_LLM=1` | Force the deterministic fallbacks (the tests use this) |

### Real video (optional)

```bash
uv add --optional video opencv-python-headless
uv run python scripts/caption_video.py path/to/drone_clip.mp4
```

This samples frames from a real clip and captions each one with Claude vision. The
captions go through the same parser, memory and index as the simulation, and a
one-sentence video summary is written. The results appear in the **Real video** tab.

## Deploy (Streamlit Community Cloud)

1. Push this folder to a public GitHub repo, keeping `data/vigil.db` and
   `data/eval_results.json` (and `data/llm_cache.json` if you built one).
2. At share.streamlit.io, choose **New app**, pick the repo, and set the main file to
   `app.py`. Under **Advanced settings**, pick Python 3.12.
3. Under **Secrets**, add `ANTHROPIC_API_KEY = "..."`. This is optional; without it the
   app runs on fallbacks and the cache.

Ask Vigil is capped at 15 questions per session, which limits how much a public link can
spend.

## Project layout

```
app.py                  Streamlit dashboard (9 tabs)
vigil/
  property_map.py       zones, the dock, the patrol route, night hours
  scenarios.py          scripted days: routine life, the demo incident, traps, random incidents
  drone.py              drone + dock-camera simulator: battery, wind, patrols, firmware interlocks
  perception.py         caption text -> structured detections (Claude vision for real frames)
  memory.py             entity re-identification, visit segments, pattern-of-life baseline
  rules.yaml / rules.py declarative alert rules with a "why" chain and baseline suppression
  agent.py              the loop: perceive -> remember -> index -> rules -> incidents -> drone policy
  reasoner.py           Claude incident assessment from an evidence packet (+ fallback)
  index.py              SQLite + FTS5 frame index; queries by time, object, zone, text
  qa.py                 Ask Vigil: Claude tool-use over the index (+ offline intents)
  rule_builder.py       plain English -> rule, backtested on history
  summary.py            one-sentence day summary
  evaluation.py         randomised incident days, patrol strategy comparison
  llm.py                one structured-output helper, disk cache, fallbacks
scripts/build_demo.py   precompute the demo database, LLM cache and evaluation
scripts/caption_video.py real-video pipeline
tests/test_vigil.py     the assignment's required tests and the edge cases
```

More detail: [DECISIONS.md](DECISIONS.md) (why it is built this way),
[PROMPTS.md](PROMPTS.md) (AI usage log), and [docs/REPORT_DRAFT.md](docs/REPORT_DRAFT.md).
