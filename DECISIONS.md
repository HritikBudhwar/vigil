# Design decisions

Each entry gives the decision, the alternative, and the reason. The second half lists
what went wrong while building and what changed because of it.

## Architecture

**1. A closed loop, not a pipeline.** The agent's output (drone commands) changes its
next input (what the drone camera sees). *Alternative:* a one-way stream of frames into
alerts. *Why:* a security drone that only reports is a camera. The interesting problems
appear only when the loop is closed: tracking, coverage gaps, battery trade-offs.

**2. Two speeds.** Deterministic rules run on every frame. Claude runs only when an
incident opens or escalates. *Alternative:* an LLM call per frame. *Why:* 28,113 frames
on the demo day against 5 incidents. Per-frame LLM calls would cost about 5,000 times
more, be slower than the frame rate, and give a different answer each run. Rules are
cheap, testable and explainable. The LLM is used where judgement pays: linking evidence
and writing for a human.

**3. The LLM never flies the drone.** A deterministic policy issues the commands;
Claude only assesses and recommends. *Why:* safety-critical actuation must be
predictable and testable, and firmware interlocks (wind, battery) can still refuse a
command. Everything the drone does can be replayed and tested.

**4. Memory before rules.** Every detection is first resolved to an entity (V-01,
P-04), then to a visit segment (one entity, one zone, one stay). The rules then work on
segments, not raw frames. *Why:* "loitering 2 minutes" and "passed the gate twice" are
facts about visits, not frames. This also makes "how many times did the truck enter"
answerable.

**5. Re-identification: continuity first, history only with evidence.** A detection
continues the entity seen in the same place within 5 minutes. It matches an older
entity only if it shares at least 2 distinguishing attributes (colour, make, clothing,
plate). *Why:* a far-off "person" must not be merged with the owner. Vague detections
start a new entity, and a later close-up can refine it ("blue pickup" becomes "Blue
Ford F150 pickup"). Earlier logs are then relabelled and a refinement line is logged.

**6. Pattern-of-life baseline instead of a fixed whitelist.** "Routine" means the same
entity in the same zone within ±60 minutes on at least 2 prior days. *Why:* the dog
walker at 06:30 and the gardener on Mondays should not page anyone, and nobody should
have to type in a whitelist. Every suppression is recorded with its reason, so "why
didn't you alert?" has an answer.

**7. Rules in YAML with a "why" chain.** Each alert carries the conditions that fired,
the baseline facts checked, and an anomaly score. *Why:* an operator, or a reviewer who
does not read code, can see exactly why the system raised an alert or stayed quiet.

**8. Incidents group alerts.** Alerts of medium severity or above join an open incident
if they share an entity, are in an adjacent zone, or are a drone issue within 20
minutes. *Why:* the car circling at 23:52 and the person at the gate at 00:00 are one
story. The reasoner receives the whole evidence packet and says so.

**9. SQLite + FTS5 as the frame index.** *Alternative:* a vector database. *Why:* the
assignment's queries ("all truck events", "between 23:00 and 01:00 at the gate") are
structured filters plus keyword search. SQLite runs in-process, the file ships with the
deployed app, and FTS5 gives ranked text search. Embeddings would be the next step for
fuzzy visual similarity across real camera footage.

**10. Structured outputs plus a fallback for every LLM call.** Claude returns Pydantic
models via `messages.parse`, and each call has a deterministic fallback with the same
schema. Outputs are cached on disk by prompt hash. *Why:* the demo cannot break when an
API key is missing or a call fails, the tests run offline, and the deployed app gives
the same answer every time.

**11. Simulated scenes as text, with a real-video path.** The assignment allows text
frames. The simulator writes text like a captioning model would (near and far variants),
and `scripts/caption_video.py` shows that real frames captioned by Claude vision enter
the same parser. *Why:* this makes the tests reproducible and still shows the path to
real footage.

## Experiments and what they changed

- **The evaluation changed the product.** Strategy A (the baseline schedule) caught 71%
  of random incidents. More night patrols (B) and a risk-weighted route (C) did *worse*
  (67%): shorter flights miss longer events, and reordering the route does not add
  coverage. The coverage analysis showed all 12 misses happened where no camera was
  pointing at that moment. Strategy D, four fixed sensors that summon the drone, reached
  100% for +1.1 flight minutes per day. The recommendation is therefore a sensor
  placement, not a smarter prompt.
- **The battery alert was noisy.** S1 fired on every tick below 30%. It is now
  edge-triggered (fires once per crossing), and a test checks this.
- **Tracking loop with the gardener.** The drone kept relaunching on the gardener
  because the verification step was never reached. A "verified within 2 hours" check now
  sets priority to 0.
- **Smoke became a new entity every frame.** Hazards now use a 60-minute continuity
  window.
- **The dock camera was blind while the drone flew.** It now emits its own frames, so the
  gate stays watched during a patrol.
- **"Blue pickup spotted at garage, 12:00" was wrong.** The required test expects
  "Blue Ford F150". The far view gave the vague label and the close-up came later. Fix:
  retroactive relabelling of sighting logs, plus an explicit refinement line, so the
  history is honest about when the identity was learned.
- **Traps.** A cat at the fence at 01:08 and the 06:32 dog walk are scripted to check that
  nothing fires. Both are tested.

## Known limits

- Re-identification is attribute-based, not visual. With real cameras it would use
  appearance embeddings, and plates where legal.
- The simulated world is one property with one drone. The scaling notes are in the
  report.
- The live Claude paths depend on an API key. All logic is covered by fallbacks and
  tests, but the quality of LLM output was checked by reading it, not by an automated eval.
