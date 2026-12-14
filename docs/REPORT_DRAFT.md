# Vigil: Drone Security Analyst Agent

**Prototype:** <deployed link> · **Video:** <video link> · **Code:** <repo link>

## 1. Summary

Vigil is an agent for a docked security drone. It indexes every frame, remembers who it
has seen, learns what a normal day looks like, raises alerts with the reason attached,
and directs the drone. It also knows when it cannot see: on low battery, in high wind,
or in zones with no camera. A 40-day randomised evaluation found that the misses were
caused by camera coverage, not by reasoning, and that four fixed sensors raise detection
from 71% to 100% for about one extra flight minute per day.

## 2. Feature specification

**Value.** A property owner wants three things: to be told when something matters, not
to be woken by the dog walker, and to be able to ask "what happened last night?" and get
an answer backed by evidence. A security team wants the same thing at fleet scale. Vigil
turns hours of drone footage into a short, cited story and a drone that acts on it.

**Requirements**

1. **Index and recall.** Every frame is stored with its telemetry and detections and can
   be queried by time, object, zone or free text ("show all truck events", "what happened
   at the gate between 23:00 and 01:00").
2. **Context-aware alerting.** Alerts come from declarative rules evaluated against
   entity memory and a learned baseline, so routine activity is suppressed with a logged
   reason and unusual activity is escalated with a "why" chain.
3. **Closed-loop response.** Alerts drive the drone (launch, track, spotlight, return to
   dock) within safety limits, and the agent reports coverage gaps when it cannot look.

## 3. Architecture

```
 Scenes (world) ─▶ Drone + dock camera sim ─▶ Frame (text + telemetry)
                       ▲                            │
                       │ commands                   ▼
                  Drone policy ◀── Incidents ◀── Rules ◀── Entity memory ◀── Perception
                       │              │                        │
                       │        Claude reasoner          Frame index (SQLite + FTS5)
                       ▼              ▼                        ▼
                    Agent log   Assessment         Ask Vigil (Claude + tools), summary
```

- **Fast path, every frame:** perception, memory, index, rules. Deterministic, about
  28,000 frames per simulated day.
- **Slow path, per incident:** Claude receives an evidence packet (alerts with why
  chains, entity histories, nearby activity, drone state) and returns a structured
  assessment: threat level, narrative, linked evidence, actions, false-alarm check.
- **Drone policy:** deterministic. Its priorities are hazard, then an unknown person at
  night, then an unknown vehicle. Wind and battery force a return to dock and an
  explicit coverage-gap message, and the drone relaunches when it can.

Key components: entity re-identification with far-to-near refinement; visit segments;
pattern-of-life baseline (routine = same zone within ±60 min on ≥2 prior days); YAML
rules (R1–R6 security, S1–S3 drone safety, A1 anomaly); incident grouping within 20 min.

## 4. Demo day (Monday 14 Dec 2026)

| Time | What happens | Vigil's response |
|---|---|---|
| 06:32 | Owner walks the dog | Logged; suppressed as routine |
| 12:00 | Owner's truck parks | "Blue Ford F150 pickup spotted at garage (parked), 12:00." |
| 14:55 | Wind 13.5 m/s | S3; the 15:00 patrol is skipped |
| 23:40, 23:52 | Grey Camry passes the gate twice | Drone launched; R4 at 23:52 |
| 00:00–00:11 | Person in hoodie at the gate, tries the latch, moves to the east fence | R2, R1, R6, R3; drone tracks with spotlight; one incident linked to the car |
| 00:07 | Battery low mid-track | Return to dock, **coverage gap** declared, relaunch at 00:18 |
| 01:08 | Cat at the fence | No alert (trap) |
| 02:08 | Smoke at the shed | R5 critical; drone investigates, recharges, relaunches at 02:41 to re-confirm |

Day summary: *"Routine activity by known visitors (Blue Ford F150 pickup; Person with
dog, in grey jacket; White van) until 23:52, then: grey Toyota Camry sedan passed the
main gate 2 times in 30 min, 23:52; person in dark hoodie loitering at main gate, 00:02;
smoke detected at tool shed, 02:11."*

<!-- If you rebuild with an API key, paste Claude's summary and one assessment here. -->

## 5. Testing and evaluation

**Unit and scenario tests:** 23, all passing. They include the assignment's examples:
"truck logged correctly" (the exact log line at 12:00) and "alert raised at midnight" (R1
at 00:02: "Person in dark hoodie loitering at main gate, 00:02."). Also covered:
re-identification merges and non-merges, entry counting, the dog-walk and cat traps, the
learning curve (the dog walk alerts on days 1–2, then becomes routine), edge-triggered
telemetry, wind, the battery coverage gap, firmware refusal and duplicate frames.

**Randomised evaluation:** 40 trial days per strategy, each with a random incident
injected (gate loitering, pool intruder, fence climb, circling car, shed fire, storm, late
owner return, day visitor) on top of a learned baseline.

| Strategy | Detection | False alarms/day | Benign traps passed | Flight min/day |
|---|---|---|---|---|
| A. Baseline schedule | 71% | 0.0 | 100% | 315.7 |
| B. Dense night patrols | 67% | 0.0 | 100% | 278.1 |
| C. Risk-weighted route | 67% | 0.0 | 100% | 315.4 |
| **D. Baseline + 4 fixed sensors** | **100%** | 0.0 | 100% | 316.8 |

**Finding:** in A, all 12 misses happened in zones with no camera coverage at that
moment. Flying more (B) or reordering the route (C) did not help. Low-cost PIR and smoke
sensors at the pool, shed, garden and east fence that summon the drone closed every gap.
The design takeaway is that the agent's main limit is sensing, so the product should
ship with a coverage map and sensor recommendations.

## 6. Assumptions

- Frames are text descriptions, as a captioning model would produce. A real-video script
  shows the same pipeline on Claude-vision captions.
- One property, one drone with a dock and a fixed dock camera. A 30-second tick, a
  20-minute patrol, a 12 m/s wind limit, and battery thresholds of 40% to launch and 15%
  for firmware return to dock.
- Night is 21:00–06:45. The baseline is learned from 7 prior days.

## 7. Tool choices

| Need | Choice | Why |
|---|---|---|
| Reasoning, Q&A, captioning | Claude API (`claude-opus-5-5`), structured outputs, tool runner | Typed outputs, built-in tool loop, vision |
| Index | SQLite + FTS5 | Structured and text queries, in-process, ships with the app |
| Rules | YAML + Python engine | Readable by non-engineers, testable, auditable |
| Dashboard | Streamlit + Plotly | Fast to build, free hosting |
| Dev | Claude Code in VS Code, uv, pytest | |

## 8. How AI was used

<!-- Write this section yourself, in your own words. Cover:
     - What you asked first and why (see PROMPTS.md).
     - One place where you disagreed with or corrected the AI.
     - What you verified yourself and how (ran the tests, read the demo log, checked an edge case).
     - What you would not let an AI decide in production (the drone actuation stays deterministic). -->

## 9. Scaling and next steps

- **Many properties and drones:** one agent per site, with the frame index partitioned by
  site and day. Rules and baselines are per site. The fast path is stateless apart from
  memory, so it scales horizontally. LLM calls scale with incidents, not frames.
- **Real cameras:** replace text captions with a detector plus Claude vision on key
  frames only, and use appearance embeddings for re-identification.
- **Storage:** move from SQLite to Postgres with time partitioning and keep FTS. Add a
  vector index once visual similarity search is needed.
- **Fleet:** multi-drone handover for coverage gaps (the battery gap at 00:07 is the
  case for a second dock).
- **Evaluation:** grow the randomised suite into a regression gate for rule and prompt
  changes. Add an LLM-judge eval for assessment quality.
