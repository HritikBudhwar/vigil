# AI usage log

Tools: **Claude Code** (VS Code extension, model Claude Opus 5.5) for design and code.
At runtime the app calls the **Claude API** (`claude-opus-5-5`) for incident assessment,
day summary, Q&A with tool use, the rule builder and video frame captioning.

## Prompts, in order

### 1. First prompt (verbatim)

> [assignment PDF and submission-portal screenshot attached]
> i want you to design a solution in such a way that i pass all there security checks and
> then i will be getting shortlisted for the future rounds and then i wanted to be the one
> who clears this round with something which maybe none thought and unique and i should be
> easily able to make a demo video of this on top of that so that i get the best out of
> this i should be able to explain this easily in the video and in the panel this is thing
> i have to make

### 2. Second prompt (verbatim)

> anything whatever suits

This handed the open choices to the agent: Claude API, simulated text frames plus a
real-video script, and Streamlit for the dashboard.

### 3. Your later prompts

<!-- Add every prompt you send from here on, verbatim, with one line on why you sent it.
     Reviewers weight process at 20%: the prompts that question or redirect the AI count
     the most. Examples to try and record:
     - "Show me a case where the re-identification merges two different people."
     - "Why did strategy B do worse than A? Prove it from the data."
     - "Add a test for <edge case you thought of>." -->

## Where the AI was steered or corrected

The useful part of the log is where the first answer was wrong:

| What the AI first produced | What was wrong | Change |
|---|---|---|
| Battery alert on every tick below 30% | Alert spam | Edge-triggered telemetry rules |
| Drone relaunching on the gardener | Verification branch never reached | "Verified within 2 h" gives priority 0 |
| New smoke entity per frame | Continuity window too short for hazards | 60-min hazard continuity |
| Log "Blue pickup spotted at garage, 12:00" | Identity learned later from a close-up | Retroactive relabel plus a refinement log line |
| Dock camera silent while the drone flew | Gate unwatched during patrols | Secondary dock-camera frames |
| Night patrols assumed to help | Evaluation showed 71% → 67% | Recommend fixed sensors (100%) |

## Prompts used inside the product

- Incident reasoner system prompt: `vigil/reasoner.py` (`SYSTEM`)
- Q&A agent system prompt and tools: `vigil/qa.py`
- Vision captioning prompt: `vigil/perception.py` (`VLM_SYSTEM`)
- Rule compiler prompt: `vigil/rule_builder.py`
- Day summary prompt: `vigil/summary.py`
