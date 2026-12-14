# Walkthrough video script (about 7 minutes)

About 80% demo and 20% process, in that order. Record the screen at 1080p and zoom the
browser to 110% so the text is readable. Speak in your own words; the lines below are a
guide, not a script to read aloud.

---

### 0:00–0:30 · Hook (header of the app)

"This is Vigil, a security analyst agent for a docked drone. Most prototypes for this
task detect objects and raise alerts. Vigil also flies the drone in response, knows
when it is blind, and I tested it on 40 random incident days to find where it fails.
The answer surprised me."

Point at: the one-sentence day summary and the KPI tiles (frames indexed, alerts,
incidents, 71% → 100%).

### 0:30–2:30 · Live ops replay: the night of the incident

1. Click **23:52 sedan returns**. "The same grey Camry has passed the gate twice in
   30 minutes. On the map: the drone is out, and the shaded cone is what it can see."
2. Click **00:02 gate tampering**. "A person in a hoodie is trying the latch. Three
   rules fire: loitering, entry attempt, unrecognised person at night. The drone tracks
   with the spotlight on." Show the frame cards: drone camera and dock camera.
3. Click **00:07 battery hand-off**. "Battery is low, so the drone returns to the dock.
   It doesn't hide this: it logs a coverage gap and relaunches at 00:18." Point at the
   agent log.
4. Click **06:32 dog walk (trap)**. "A person at 6:30 in the morning. No alert, because
   the agent learned this person walks the dog at this time every day."
5. Click **12:00 F150 at garage**. "This is the assignment's example log line, word
   for word."

### 2:30–3:30 · Alerts & incidents

- Open the midnight incident card. "The car and the person were grouped into one
  incident. Here is Claude's assessment: threat level, narrative, linked evidence and a
  false-alarm check."
- Expand one **why** chain: "Every alert says which conditions fired and which baseline
  facts were checked."
- Scroll to **Suppressed**: "These are the times the agent decided not to alert, with
  the reason for each."

### 3:30–4:45 · Ask Vigil (follow-up Q&A)

Ask, in order:
1. "Show all truck events" (the assignment's query)
2. "How many times did the blue Ford F150 enter today?"
3. "Was the person at the gate connected to the grey sedan?"
4. "Why didn't you alert on the person at 06:32?"

"Claude answers by calling tools on the frame index, and every answer cites frame IDs."

### 4:45–5:15 · Frame index, Memory and Rules (quick)

- Frame index: filter object = truck, then show a time range.
- Memory: the entity table and the zone × hour heatmap: "this is the learned normal".
- Rules: type "Tell me if a person stays at the main gate for more than 2 minutes after
  10pm" and click backtest. "The plain-English rule is compiled and tested on history: 1
  hit, the intruder."

### 5:15–6:00 · Evaluation (the insight)

"40 random days per strategy. More night patrols made it *worse*: 71% to 67%. Every
miss was in a zone no camera covered at that moment. Adding four cheap sensors that
summon the drone gave 100% for about one extra flight minute per day. So the main
limit is sensing, not the AI, and I designed the product around that."

### 6:00–7:15 · Process (20%)

- Show VS Code with Claude Code. "I built this with Claude Code. My first prompt was
  the assignment PDF plus my goal." Show PROMPTS.md.
- "The AI's first version had problems that I found by running it": show one or two
  rows from the 'steered or corrected' table (battery alert spam; the truck logged as a
  'blue pickup').
- "Design choices I'd defend in the panel: the LLM never flies the drone; rules run
  every frame and Claude only runs per incident; every LLM call has a deterministic
  fallback and a cache." Show the **How it works** tab.
- Run `uv run pytest -q`: 23 passed.

### 7:15–7:30 · Close

"Vigil: it indexes, remembers, alerts with reasons, acts, and tells you what it couldn't
see. Thanks for watching."

---

**Before recording:** open the deployed link in a fresh window, click through every tab
once so it is warm, and have the four questions ready to paste.
