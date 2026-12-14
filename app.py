"""Vigil dashboard: replay the day, inspect alerts, query the frame index, ask questions."""
from __future__ import annotations

import html
import json
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from vigil import llm, qa, rule_builder
from vigil.index import FrameIndex
from vigil.property_map import DOCK_XY, HOUSE, PROPERTY_H, PROPERTY_W, ZONES, zone_label
from vigil.rules import load_rules
from vigil.scenarios import demo_injected
from vigil.simulation import DB_PATH, build_demo

st.set_page_config(page_title="Vigil - Drone Security Analyst", page_icon="🛰️", layout="wide")

# ----------------------------------------------------------------------------- style
CLASS_COLOR = {"vehicle": "#338ced", "person": "#e76624", "animal": "#00a888", "hazard": "#dc3c3d"}
CLASS_SYMBOL = {"vehicle": "square", "person": "circle", "animal": "triangle-up", "hazard": "x"}
SEV = {"info": ("#8b95a5", "ℹ", "INFO"), "low": ("#fbb315", "▲", "LOW"), "medium": ("#fbb315", "▲", "MEDIUM"),
       "high": ("#f18a59", "◆", "HIGH"), "critical": ("#dc3c3d", "✖", "CRITICAL")}
GRID, INK2, SURF = "#2a313b", "#9aa4b2", "#14181e"

st.markdown("""
<style>
.block-container {padding-top: 1.6rem; max-width: 1500px;}
.v-card {background:#181d24; border:1px solid #262d37; border-radius:10px; padding:12px 14px; margin-bottom:10px;}
.v-muted {color:#9aa4b2; font-size:0.85rem;}
.v-badge {display:inline-block; padding:1px 8px; border-radius:999px; font-size:0.72rem; font-weight:700;
          letter-spacing:.04em; border:1px solid; margin-right:6px;}
.v-chip {display:inline-block; background:#20262f; border:1px solid #2d3541; border-radius:6px; padding:1px 7px;
         font-size:0.78rem; margin:2px 4px 2px 0; color:#cfd5dd;}
.v-kpi {background:#181d24; border:1px solid #262d37; border-radius:10px; padding:10px 14px;}
.v-kpi .n {font-size:1.7rem; font-weight:700; line-height:1.1;}
.v-kpi .l {color:#9aa4b2; font-size:0.8rem;}
.v-log {font-family: ui-monospace, Menlo, Consolas, monospace; font-size:0.82rem; line-height:1.5;}
.v-hero {font-size:1.05rem; line-height:1.5; border-left:3px solid #338ced; padding:6px 12px; background:#151a21;
         border-radius:0 8px 8px 0;}
</style>""", unsafe_allow_html=True)


def badge(sev: str) -> str:
    color, icon, label = SEV[sev]
    return f'<span class="v-badge" style="color:{color};border-color:{color}">{icon} {label}</span>'


def esc(s) -> str:
    return html.escape(str(s))


# ----------------------------------------------------------------------------- data
@st.cache_resource(show_spinner="Running the 8-day simulation and building the index (first load only)...")
def load_index() -> FrameIndex:
    if not Path(DB_PATH).exists():
        build_demo(DB_PATH, use_llm=llm.enabled(), verbose=False)
    return FrameIndex(DB_PATH)


ix = load_index()
DAY = ix.kv("demo_day", "2026-12-14")
DAY_START = datetime.fromisoformat(DAY + "T06:00:00")
DAY_END = DAY_START + timedelta(days=1) - timedelta(seconds=30)
incidents = json.loads(ix.kv("incidents", "[]"))
assessments = json.loads(ix.kv("assessments", "[]"))
suppressed = json.loads(ix.kv("suppressed", "[]"))
eval_path = Path(__file__).parent / "data" / "eval_results.json"
evals = json.loads(eval_path.read_text()) if eval_path.exists() else {}
alerts_today = ix.alerts(day=DAY)
entities = {e["entity_id"]: e for e in ix.entities()}

# ----------------------------------------------------------------------------- header
st.markdown("## 🛰️ Vigil &nbsp;<span class='v-muted'>drone security analyst agent · prototype</span>",
            unsafe_allow_html=True)
st.markdown(f"<div class='v-hero'><b>Day summary</b> ({DAY}) &nbsp;·&nbsp; {esc(ix.kv('summary', ''))}</div>",
            unsafe_allow_html=True)
st.write("")
stats = ix.stats(DAY)
sev_counts = pd.Series([a["severity"] for a in alerts_today]).value_counts()
ev_a = evals.get("A. Baseline schedule")
ev_d = evals.get("D. Baseline + fixed sensors")
kpis = [
    (f"{stats['frames']:,}", "frames indexed today (8 days in index)"),
    (str(len({s['entity_id'] for s in ix.segments(day=DAY)})), "distinct objects re-identified today"),
    (f"{int(sev_counts.get('high', 0) + sev_counts.get('critical', 0))} / {len(alerts_today)}", "high+critical / all alerts"),
    (str(len([i for i in incidents if i['opened'] >= DAY])), "incidents (related alerts grouped)"),
    (f"{ev_a['detection_rate']:.0%} → {ev_d['detection_rate']:.0%}" if ev_a and ev_d else "–",
     f"threats caught in {ev_a['trials'] if ev_a else 0} random test days: patrols only → + fixed sensors"),
]
for col, (n, l) in zip(st.columns(len(kpis)), kpis):
    col.markdown(f"<div class='v-kpi'><div class='n'>{n}</div><div class='l'>{l}</div></div>", unsafe_allow_html=True)
st.write("")

tabs = st.tabs(["🛰️ Live ops replay", "🚨 Alerts & incidents", "💬 Ask Vigil", "🗂️ Frame index",
                "🧠 Memory & patterns", "⚙️ Rules", "🧪 Evaluation", "🎥 Real video", "🏗️ How it works"])


# ============================================================================= helpers
def property_map(t: datetime, frames_now: list[dict], dets_now: list[dict], trail: list[dict]) -> go.Figure:
    fig = go.Figure()
    fig.add_shape(type="rect", x0=-9, y0=-2, x1=0, y1=PROPERTY_H + 2, fillcolor="#1b2027", line_width=0, layer="below")
    fig.add_annotation(x=-4.5, y=PROPERTY_H / 2, text="public road", textangle=-90, showarrow=False,
                       font=dict(color=INK2, size=11))
    fig.add_shape(type="rect", x0=0, y0=0, x1=PROPERTY_W, y1=PROPERTY_H, line=dict(color="#3a4350", width=2),
                  fillcolor="#151a20", layer="below")
    drone_view = {z for f in frames_now if f["source"] == "drone_cam" for z in (f["observed"] or "").split(",") if z}
    dock_view = {z for f in frames_now if f["source"] == "dock_cam" for z in (f["observed"] or "").split(",") if z}
    for z in ZONES.values():
        fill = "rgba(51,140,237,0.28)" if z.id in drone_view else ("rgba(51,140,237,0.10)" if z.id in dock_view else "rgba(255,255,255,0.03)")
        fig.add_shape(type="rect", x0=z.x0, y0=z.y0, x1=z.x1, y1=z.y1, fillcolor=fill, layer="below",
                      line=dict(color="#4a5563" if not z.restricted else "#6b5a4a", width=1,
                                dash="dot" if z.restricted else "solid"))
        fig.add_annotation(x=(z.x0 + z.x1) / 2, y=z.y1 - 2.2, text=z.label, showarrow=False,
                           font=dict(color=INK2, size=10))
    hx0, hy0, hx1, hy1 = HOUSE
    fig.add_shape(type="rect", x0=hx0, y0=hy0, x1=hx1, y1=hy1, fillcolor="#232a33", line=dict(color="#3a4350"))
    fig.add_annotation(x=(hx0 + hx1) / 2, y=(hy0 + hy1) / 2, text="House", showarrow=False, font=dict(color=INK2))
    fig.add_trace(go.Scatter(x=[DOCK_XY[0]], y=[DOCK_XY[1]], mode="markers+text", text=["Dock"], textposition="bottom center",
                             marker=dict(symbol="square", size=13, color="#2b323c", line=dict(color="#9aa4b2", width=2)),
                             textfont=dict(color=INK2, size=10), hoverinfo="text", hovertext="Drone dock + fixed camera",
                             showlegend=False))
    if trail:
        fig.add_trace(go.Scatter(x=[p["x"] for p in trail], y=[p["y"] for p in trail], mode="lines",
                                 line=dict(color="#6f7b8b", width=2, dash="dot"), hoverinfo="skip", showlegend=False))
    primary = frames_now[0] if frames_now else None
    if primary:
        fig.add_trace(go.Scatter(
            x=[primary["x"]], y=[primary["y"]], mode="markers", showlegend=False,
            marker=dict(symbol="diamond", size=16, color="#e8eaed", line=dict(color=SURF, width=2)),
            hovertext=f"Drone · {primary['mode']} · alt {primary['alt']:.0f} m · battery {primary['battery']:.0f}%",
            hoverinfo="text"))
    seen = set()
    uniq = {}
    for d in dets_now:  # both cameras may see the same entity: one marker, prefer the close-up text
        if d["entity_id"] not in uniq or d["detail"] == "near":
            uniq[d["entity_id"]] = d
    dets_now = list(uniq.values())
    for i, d in enumerate(dets_now):
        z = ZONES[d["zone"]]
        cx, cy = z.center
        k = sum(1 for e in dets_now[:i] if e["zone"] == d["zone"])
        cls = d["cls"]
        fig.add_trace(go.Scatter(
            x=[cx - 3 + 6 * k], y=[cy - 1], mode="markers", name=cls, legendgroup=cls, showlegend=cls not in seen,
            marker=dict(symbol=CLASS_SYMBOL[cls], size=15, color=CLASS_COLOR[cls], line=dict(color=SURF, width=2)),
            hovertext=f"{d['label'] or cls} ({d['entity_id']})<br>{d['text']}", hoverinfo="text"))
        seen.add(cls)
    fig.update_layout(height=480, margin=dict(l=0, r=0, t=4, b=0), plot_bgcolor=SURF, paper_bgcolor=SURF,
                      xaxis=dict(visible=False, range=[-10, PROPERTY_W + 2]), legend=dict(orientation="h", y=-0.02, font=dict(color=INK2)),
                      yaxis=dict(visible=False, range=[-3, PROPERTY_H + 3], scaleanchor="x"), hoverlabel=dict(bgcolor="#20262f"))
    return fig


def frame_card(f: dict) -> str:
    cam = "Drone camera" if f["source"] == "drone_cam" else ("Dock camera" if f["source"] == "dock_cam" else "No camera")
    chips = [f"mode {f['mode']}", f"battery {f['battery']:.0f}%", f"wind {f['wind']} m/s", f"alt {f['alt']:.0f} m",
             f"pos ({f['x']:.0f}, {f['y']:.0f})"]
    return (f"<div class='v-card'><div class='v-muted'>F{f['frame_id']} · {f['ts'][11:19]} · {cam} → "
            f"{esc(', '.join(zone_label(z) for z in (f['observed'] or '').split(',') if z) or '–')}</div>"
            f"<div style='margin:6px 0 6px'>“{esc(f['description'])}”</div>"
            + "".join(f"<span class='v-chip'>{esc(c)}</span>" for c in chips) + "</div>")


def assessment_at(incident_id: str, t: datetime | None = None) -> dict | None:
    rows = [a for a in assessments if a["incident_id"] == incident_id and (t is None or a["ts"] <= t.isoformat())]
    return rows[-1] if rows else None


def show_frames(frame_ids: list[int], key: str) -> None:
    rows = [ix.frame(f) for f in frame_ids[:12]]
    rows = [r for r in rows if r]
    if rows:
        st.dataframe(pd.DataFrame([{"frame": f"F{r['frame_id']}", "time": r["ts"][5:19].replace("T", " "),
                                    "camera": r["source"], "description": r["description"],
                                    "battery %": r["battery"], "mode": r["mode"]} for r in rows]),
                     hide_index=True, width="stretch", key=key)


# ============================================================================= 1. live ops
with tabs[0]:
    JUMPS = [("06:32 dog walk (trap)", "06:33"), ("12:00 F150 at garage", "12:01:30"), ("15:00 high wind", "15:00"),
             ("23:52 sedan returns", "23:52:30"), ("00:02 gate tampering", "00:02:30"), ("00:07 battery hand-off", "00:07:30"),
             ("02:11 smoke", "02:11:30")]
    if "t" not in st.session_state:
        st.session_state.t = datetime.fromisoformat(DAY + "T23:52:30")

    def jump(hhmm: str) -> None:
        h = int(hhmm[:2])
        base = DAY_START.date() + (timedelta(days=1) if h < 6 else timedelta(0))
        st.session_state.t = datetime.fromisoformat(f"{base.isoformat()}T{hhmm if len(hhmm) > 5 else hhmm + ':00'}")

    cols = st.columns(len(JUMPS))
    for c, (lbl, hh) in zip(cols, JUMPS):
        c.button(lbl, on_click=jump, args=(hh,), width="stretch")
    t = st.slider("Replay time (operational day 06:00 → 06:00)", min_value=DAY_START, max_value=DAY_END,
                  step=timedelta(seconds=30), format="ddd HH:mm:ss", key="t")
    ts = t.isoformat(timespec="seconds")
    frames_now = ix.q("SELECT * FROM frames WHERE ts = ? ORDER BY frame_id", (ts,))
    dets_now = ix.q("SELECT d.*, e.label FROM detections d LEFT JOIN entities e USING(entity_id) WHERE d.ts = ?", (ts,))
    trail = ix.q("SELECT ts, MIN(x) AS x, MIN(y) AS y FROM frames WHERE ts > ? AND ts <= ? GROUP BY ts ORDER BY ts",
                 ((t - timedelta(minutes=2)).isoformat(timespec="seconds"), ts))

    left, right = st.columns([1.35, 1])
    with left:
        st.plotly_chart(property_map(t, frames_now, dets_now, trail), width="stretch", config={"displayModeBar": False})
        st.caption("Bright blue = what the drone camera sees now · faint blue = dock camera · dotted border = restricted "
                   "zone · ◆ drone · ■ vehicle · ● person · ▲ animal · ✖ hazard")
    with right:
        st.markdown("**What the cameras report at this moment**")
        for f in frames_now:
            st.markdown(frame_card(f), unsafe_allow_html=True)
        if dets_now:
            st.markdown("**Perception → memory** (parsed detections, resolved to entities)")
            st.dataframe(pd.DataFrame([{"entity": d["entity_id"], "label": d["label"], "class": d["cls"],
                                        "zone": zone_label(d["zone"]), "activity": d["activity"], "view": d["detail"]}
                                       for d in dets_now]), hide_index=True, width="stretch")
        recent = [a for a in alerts_today if (t - timedelta(minutes=20)).isoformat() <= a["ts"] <= ts]
        st.markdown("**Alerts in the last 20 minutes**")
        if not recent:
            st.markdown("<span class='v-muted'>none</span>", unsafe_allow_html=True)
        for a in recent[::-1][:5]:
            st.markdown(f"<div class='v-card'>{badge(a['severity'])}<b>{esc(a['message'])}</b> "
                        f"<span class='v-muted'>{a['rule_id']} · {a['incident_id'] or ''}</span></div>", unsafe_allow_html=True)
        inc_ids = {a["incident_id"] for a in recent if a["incident_id"]}
        for iid in inc_ids:
            asm = assessment_at(iid, t)
            if asm:
                who = "Claude" if asm["source"] == "llm" else "rule-based fallback"
                st.markdown(f"<div class='v-card'><div class='v-muted'>Agent assessment of {iid} ({who})</div>"
                            f"<b>{esc(asm['headline'])}</b><br>{esc(asm['narrative'])}<br>"
                            + "".join(f"<div>→ {esc(x)}</div>" for x in asm['recommended_actions'][:4]) + "</div>",
                            unsafe_allow_html=True)

    st.markdown("**Agent log** (sightings, drone decisions, system events) up to the replay time")
    logs = [l for l in ix.logs(day=DAY) if l["ts"] <= ts][::-1][:40]
    icon = {"sighting": "👁", "drone": "🛰", "system": "⚙"}
    st.markdown("<div class='v-card v-log'>" + "<br>".join(
        f"{l['ts'][11:19]} {icon.get(l['kind'], '·')} {esc(l['text'])}" for l in logs) + "</div>", unsafe_allow_html=True)

# ============================================================================= 2. alerts
with tabs[1]:
    st.markdown("Alerts come from deterministic rules (fast path). Related alerts are grouped into **incidents**; "
                "each time an incident opens or escalates, the reasoner (Claude, with a rule-based fallback) reads the "
                "evidence packet from memory and writes an assessment.")
    day_inc = [i for i in incidents if i["opened"] >= DAY_START.isoformat()]
    for inc in sorted(day_inc, key=lambda i: -["info", "low", "medium", "high", "critical"].index(i["severity"])):
        asm = assessment_at(inc["incident_id"])
        with st.container(border=True):
            st.markdown(f"{badge(inc['severity'])} <b>{inc['incident_id']}</b> · {inc['opened'][11:16]}–{inc['updated'][11:16]} "
                        f"· zones: {esc(', '.join(zone_label(z) for z in inc['zones']) or 'drone')} · entities: "
                        f"{esc(', '.join(entities[e]['label'] + ' (' + e + ')' for e in inc['entity_ids']) or '–')}",
                        unsafe_allow_html=True)
            if asm:
                who = "🤖 Claude" if asm["source"] == "llm" else "⚙ rule-based fallback (no API key at build time)"
                c1, c2 = st.columns([1.4, 1])
                c1.markdown(f"#### {asm['headline']}\n{asm['narrative']}")
                c1.caption(f"Assessment by {who} · threat {asm['threat_level']} · confidence {asm['confidence']:.0%} · "
                           f"evidence {', '.join(asm['linked_evidence'][:8])}")
                c2.markdown("**Recommended actions**\n" + "\n".join(f"1. {a}" for a in asm["recommended_actions"]))
                c2.markdown(f"**False-alarm check:** {asm['false_alarm_check']}")
            for a in [a for a in alerts_today if a["incident_id"] == inc["incident_id"]]:
                with st.expander(f"{a['ts'][11:19]}  [{a['severity'].upper()}]  {a['message']}  ({a['rule_id']})"):
                    st.markdown("**Why the rule fired**\n" + "\n".join(f"- {w}" for w in json.loads(a["why"])))
                    st.caption(f"anomaly score {a['anomaly']:.2f} (0 = routine for this property, 1 = never seen)")
                    show_frames(json.loads(a["frame_ids"]), key=f"fr-{a['alert_id']}")
    info = [a for a in alerts_today if a["severity"] in ("info", "low")]
    if info:
        st.markdown("**Informational notes**")
        for a in info:
            st.markdown(f"{badge(a['severity'])} {esc(a['message'])}", unsafe_allow_html=True)
    st.markdown("#### 🛡️ Suppressed by the pattern of life (would have alerted without memory)")
    sup_today = [s for s in suppressed if s["ts"] >= DAY_START.isoformat()]
    if sup_today:
        st.dataframe(pd.DataFrame([{"time": s["ts"][11:16], "rule": s["rule_id"],
                                    "entity": f"{entities[s['entity_id']]['label']} ({s['entity_id']})",
                                    "zone": zone_label(s["zone"]), "why suppressed": s["reason"]} for s in sup_today]),
                     hide_index=True, width="stretch")
    st.caption("Rule R2 (person on property at night) matched the owner walking the dog at 06:32, but memory knows this "
               "happens every morning, so no alert. On the first two baseline days, before the pattern was learned, the "
               "same walk did raise an alert; see the Evaluation tab.")

# ============================================================================= 3. ask
with tabs[2]:
    mode = "Claude (tool use over the frame index)" if llm.enabled() else "offline rule-based router (no API key configured)"
    st.markdown(f"Ask about anything in the index. Answering with: **{mode}**. Answers cite frames like [F1234].")
    if "chat" not in st.session_state:
        st.session_state.chat = []
        st.session_state.llm_questions = 0
    sugg = ["What objects were in the video?", "Show all truck events", "How many times did the blue Ford F150 enter today?",
            "What happened around midnight and should I be worried?", "Was the person at the gate connected to the grey sedan?",
            "Why didn't you alert on the person at 06:32?"]
    picked = None
    sc = st.columns(3)
    for i, s in enumerate(sugg):
        if sc[i % 3].button(s, key=f"s{i}", width="stretch"):
            picked = s
    question = st.chat_input("Ask Vigil about the day...") or picked
    for q, a in st.session_state.chat:
        st.chat_message("user").write(q)
        with st.chat_message("assistant", avatar="🛰️"):
            st.markdown(a.text)
            if a.tool_calls:
                st.caption("Tools used: " + " → ".join(c.split("(")[0] for c in a.tool_calls))
    if question:
        st.chat_message("user").write(question)
        with st.chat_message("assistant", avatar="🛰️"):
            with st.spinner("Querying the index..."):
                if llm.enabled() and st.session_state.llm_questions >= 15:
                    ans = qa.offline_answer(ix, question)
                    ans.text += "\n\n_(LLM question limit for this session reached)_"
                else:
                    st.session_state.llm_questions += int(llm.enabled())
                    ans = qa.ask(ix, question, [(q, a.text) for q, a in st.session_state.chat])
            st.markdown(ans.text)
            if ans.tool_calls:
                st.caption("Tools used: " + " → ".join(c.split("(")[0] for c in ans.tool_calls))
            if ans.frame_ids:
                with st.expander(f"Evidence: {len(ans.frame_ids)} cited frames"):
                    show_frames(ans.frame_ids, key=f"ans-{len(st.session_state.chat)}")
        st.session_state.chat.append((question, ans))

# ============================================================================= 4. index
with tabs[3]:
    st.markdown("Every frame is stored with its timestamp, telemetry and description; every detection with its object "
                "class, attributes, zone and entity. Query by **object**, **time**, **zone** or **free text**.")
    c1, c2, c3, c4 = st.columns([1.2, 1, 1, 1.4])
    term = c1.text_input("Object (truck, car, van, person, dog, cat, smoke, or a word like 'blue')", "truck")
    zone = c2.selectbox("Zone", ["any"] + list(ZONES), format_func=lambda z: "any" if z == "any" else zone_label(z))
    day_opt = c3.selectbox("Day", ["all days"] + sorted({s["op_day"] for s in ix.segments()}), index=0)
    text = c4.text_input("Free-text search over frame descriptions", "")
    segs = ix.segments(day=None if day_opt == "all days" else day_opt, zone=None if zone == "any" else zone)
    if term.strip():
        ents = {d["entity_id"] for d in ix.detections(term.strip(), limit=100000)}
        segs = [s for s in segs if s["entity_id"] in ents]
    st.markdown(f"**{len(segs)} events** (an event = one object staying in one zone) for "
                f"`object={term or '*'}` `zone={zone}` `day={day_opt}`")
    st.dataframe(pd.DataFrame([{"day": s["op_day"], "start": s["start"][11:19], "end": s["end"][11:19],
                                "entity": s["entity_id"], "label": s["label"], "zone": s["zone_label"],
                                "dwell (s)": int(s["dwell_s"]), "activities": ", ".join(json.loads(s["activities"])),
                                "first frame": f"F{json.loads(s['frame_ids'])[0]}"} for s in segs]),
                 hide_index=True, width="stretch", height=320)
    if text.strip():
        rows = ix.search(text, limit=60)
        st.markdown(f"**{len(rows)} frames** matching “{esc(text)}” (SQLite FTS5, BM25 ranked)")
        st.dataframe(pd.DataFrame([{"frame": f"F{r['frame_id']}", "time": r["ts"].replace("T", " "), "camera": r["source"],
                                    "description": r["description"]} for r in rows]), hide_index=True, width="stretch")
    with st.expander("Browse raw frames by time"):
        a, b = st.columns(2)
        t0 = a.time_input("from", value=datetime(2000, 1, 1, 23, 50).time(), step=60)
        t1 = b.time_input("to", value=datetime(2000, 1, 1, 0, 15).time(), step=60)
        d0 = DAY_START.date() + (timedelta(days=1) if t0.hour < 6 else timedelta(0))
        d1 = DAY_START.date() + (timedelta(days=1) if t1.hour < 6 else timedelta(0))
        rows = ix.frames_between(datetime.combine(d0, t0), datetime.combine(d1, t1), limit=400)
        st.dataframe(pd.DataFrame([{"frame": f"F{r['frame_id']}", "time": r["ts"][11:19], "camera": r["source"],
                                    "mode": r["mode"], "battery %": r["battery"], "wind": r["wind"],
                                    "description": r["description"]} for r in rows]), hide_index=True, width="stretch")

# ============================================================================= 5. memory
with tabs[4]:
    st.markdown("Detections become **entities** through re-identification (attributes + continuity), so the agent can "
                "say *\"V-01 entered twice today\"* and judge what is normal for this property.")
    ent_rows = []
    for e in entities.values():
        days = json.loads(e["days_seen"])
        prior = [d for d in days if d < DAY]
        ent_rows.append({"entity": e["entity_id"], "label": e["label"], "class": e["cls"], "plate": e["plate"] or "",
                         "days seen (of 8)": len(days), "familiar today": "yes" if len(prior) >= 2 else "no",
                         "frames": e["sightings"], "first seen": e["first_seen"][5:16].replace("T", " ")})
    st.dataframe(pd.DataFrame(ent_rows), hide_index=True, width="stretch")
    v01 = [s for s in ix.segments(entity_id="V-01", day=DAY, zone="main_gate") if "entering" in s["activities"]]
    if v01:
        st.markdown(f"**Blue Ford F150 (V-01) entered {len(v01)} times today**: " +
                    ", ".join(f"{s['start'][11:16]} (F{json.loads(s['frame_ids'])[0]})" for s in v01))

    st.markdown("#### Today's timeline")
    segs = ix.segments(day=DAY)
    if segs:
        fig = go.Figure()
        order = sorted({s["label"] + f" ({s['entity_id']})" for s in segs},
                       key=lambda l: ["vehicle", "person", "animal", "hazard"].index(next(s["cls"] for s in segs if s["label"] + f" ({s['entity_id']})" == l)))
        for cls in ["vehicle", "person", "animal", "hazard"]:
            cs = [s for s in segs if s["cls"] == cls]
            if not cs:
                continue
            fig.add_trace(go.Bar(
                base=[s["start"] for s in cs],
                x=[max(9 * 60_000, (datetime.fromisoformat(s["end"]) - datetime.fromisoformat(s["start"])).total_seconds() * 1000 + 30_000) for s in cs],
                y=[s["label"] + f" ({s['entity_id']})" for s in cs], orientation="h", name=cls,
                marker=dict(color=CLASS_COLOR[cls], line=dict(color=SURF, width=1)),
                hovertext=[f"{s['label']} at {s['zone_label']}<br>{s['start'][11:16]}-{s['end'][11:16]}<br>"
                           f"{', '.join(json.loads(s['activities']))}" for s in cs], hoverinfo="text"))
        for a in [a for a in alerts_today if a["severity"] in ("high", "critical")]:
            fig.add_vline(x=a["ts"], line=dict(color=SEV[a["severity"]][0], width=1, dash="dot"))
        fig.update_layout(height=60 + 28 * len(order), barmode="overlay", plot_bgcolor=SURF, paper_bgcolor=SURF,
                          margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h", y=1.08, font=dict(color=INK2)),
                          xaxis=dict(type="date", gridcolor=GRID, tickformat="%H:%M", color=INK2),
                          yaxis=dict(categoryorder="array", categoryarray=order[::-1], color=INK2))
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        st.caption("Dotted lines mark high and critical alerts. Bars are drawn at least 9 minutes wide so short visits stay visible; hover a bar for exact times.")

    st.markdown("#### Pattern of life learned from the 7 baseline days")
    base = [s for s in ix.segments() if s["op_day"] < DAY]
    hours = [(h + 6) % 24 for h in range(24)]
    zones = list(ZONES)
    grid = [[0] * 24 for _ in zones]
    for s in base:
        h = int(s["start"][11:13])
        grid[zones.index(s["zone"])][hours.index(h)] += 1
    heat = go.Figure(go.Heatmap(z=grid, x=[f"{h:02d}:00" for h in hours], y=[zone_label(z) for z in zones],
                                colorscale=[[0, "#14181e"], [0.01, "#0e3d7e"], [0.35, "#1b64be"], [0.7, "#338ced"], [1, "#9dc8f7"]],
                                xgap=2, ygap=2, hovertemplate="%{y} at %{x} · %{z} visits<extra></extra>",
                                colorbar=dict(title=dict(text="visits", font=dict(color=INK2)), tickfont=dict(color=INK2))))
    heat.update_layout(height=320, plot_bgcolor=SURF, paper_bgcolor=SURF, margin=dict(l=0, r=0, t=10, b=0),
                       xaxis=dict(title="hour (operational day starts 06:00)", color=INK2, type="category"), yaxis=dict(color=INK2, type="category"))
    st.plotly_chart(heat, width="stretch", config={"displayModeBar": False})
    st.caption("Each cell counts visits that started in that zone and hour over Dec 7-13. At night, restricted zones see "
               "nothing but an occasional cat at the fence, which is why a person there at night is anomalous.")

# ============================================================================= 6. rules
with tabs[5]:
    rules = load_rules()
    st.markdown("Rules are **data** (`rules.yaml`). They run on every frame in microseconds; `unless` uses the learned "
                "pattern of life to suppress known, routine activity.")
    st.dataframe(pd.DataFrame([{"id": r.id, "name": r.name, "type": r.type, "category": r.category, "severity": r.severity,
                                "object": r.cls or "", "zones": ", ".join(r.zones) if isinstance(r.zones, list) else r.zones,
                                "when": r.describe_when(), "unless": r.unless or ""} for r in rules]),
                 hide_index=True, width="stretch")
    st.markdown("#### ✍️ Write a rule in plain English, then backtest it against 8 days of history")
    nl = st.text_input("Rule", "Tell me if a person stays at the main gate for more than 2 minutes after 10pm")
    if st.button("Compile & backtest", type="primary"):
        rule, how = rule_builder.compile_rule(nl)
        st.caption(f"Compiled by {'Claude (structured output)' if how == 'llm' else 'offline parser'}:")
        st.code(json.dumps(rule.model_dump(exclude_defaults=True), indent=1), language="json")
        hits = rule_builder.backtest(rule, ix)
        st.markdown(f"**This rule would have fired {len(hits)} times** over the indexed days "
                    f"({len({h['day'] for h in hits})} distinct days).")
        if hits:
            st.dataframe(pd.DataFrame(hits), hide_index=True, width="stretch")

# ============================================================================= 7. evaluation
with tabs[6]:
    st.markdown("#### Demo day: expected vs actual")
    exp_rows = []
    for inc in demo_injected():
        window = [a for a in alerts_today if inc.start.isoformat() <= a["ts"] <= (inc.end + timedelta(minutes=10)).isoformat()]
        fired = sorted({a["rule_id"] for a in window})
        if inc.expect_rules:
            ok = bool(set(fired) & inc.expect_rules)
        else:
            ok = not any(a["category"] == "security" and a["severity"] in ("medium", "high", "critical") for a in window)
        exp_rows.append({"scenario": inc.kind, "what": inc.note, "time": inc.start.strftime("%H:%M"),
                         "expected": ", ".join(sorted(inc.expect_rules)) or "no security alert",
                         "fired": ", ".join(fired) or "–", "result": "✅ pass" if ok else "❌ fail"})
    st.dataframe(pd.DataFrame(exp_rows), hide_index=True, width="stretch")

    if evals:
        st.markdown("#### Randomised testing: which coverage strategy actually catches incidents?")
        first = next(iter(evals.values()))
        st.markdown(f"{first['trials']} random days per strategy (same seed, so the same incidents), each with 1-2 injected "
                    "incidents or benign look-alikes at random times. The agent logic is identical; only the coverage "
                    "strategy changes.")
        names = list(evals)
        rates = [evals[n]["detection_rate"] for n in names]
        bar = go.Figure(go.Bar(x=rates, y=names, orientation="h", marker=dict(color="#338ced"),
                               text=[f"{r:.0%}" for r in rates], textposition="outside", textfont=dict(color="#e8eaed"),
                               hovertext=[f"{n}: {evals[n]['detection_rate']:.0%} detected, "
                                          f"{evals[n]['flight_min_per_day']} flight min/day" for n in names],
                               hoverinfo="text"))
        bar.update_layout(height=230, plot_bgcolor=SURF, paper_bgcolor=SURF, margin=dict(l=0, r=40, t=10, b=0),
                          xaxis=dict(range=[0, 1.12], tickformat=".0%", gridcolor=GRID, color=INK2, title="threats detected"),
                          yaxis=dict(autorange="reversed", color="#e8eaed"))
        st.plotly_chart(bar, width="stretch", config={"displayModeBar": False})
        st.dataframe(pd.DataFrame([{"strategy": n, "threats detected": f"{s['detection_rate']:.0%}",
                                    "benign traps passed": f"{s['benign_pass_rate']:.0%}",
                                    "false alarms / day": s["false_alarms_per_day"],
                                    "flight min / day": s["flight_min_per_day"], "launches / day": s["launches_per_day"]}
                                   for n, s in evals.items()]), hide_index=True, width="stretch")
        pick = st.selectbox("Per-incident breakdown for", names, index=0)
        st.dataframe(pd.DataFrame([{"incident": r["incident"], "type": "benign trap" if r["benign_trap"] else "threat",
                                    "trials": r["trials"], "passed": r["passed"], "pass rate": f"{r['pass_rate']:.0%}",
                                    "median time to detect": (f"{r['median_time_to_detect_s'] / 60:.1f} min"
                                                              if r["median_time_to_detect_s"] is not None else "–")}
                                   for r in evals[pick]["by_kind"]]), hide_index=True, width="stretch")
        misses = evals[pick]["misses"]
        if misses:
            cov = [m.get("zone_coverage") for m in misses]
            blind = sum(1 for c in cov if c is not None and c <= 0.1)
            st.info(f"{len(misses)} misses with **{pick}**; in {blind} of them the camera never (or almost never) "
                    "looked at the zone during the incident. The misses are a sensor-coverage problem, not a reasoning "
                    "problem, which is why adding cheap fixed sensors (strategy D) helps far more than flying more.")

    st.markdown("#### Learning curve: false alarms while the agent learns the property")
    base_alerts = [a for a in ix.alerts() if a["op_day"] < DAY and a["category"] == "security"
                   and a["severity"] in ("medium", "high", "critical")]
    days = sorted({s["op_day"] for s in ix.segments()})
    st.dataframe(pd.DataFrame([{"day": d, "day #": i + 1,
                                "security alerts on a normal day": sum(1 for a in base_alerts if a["op_day"] == d)}
                               for i, d in enumerate(days) if d < DAY]).set_index("day").T, width="stretch")
    st.caption("Days 1-2: the owner's early dog walk triggers 'unrecognised person at night'. From day 3 it is routine "
               "and suppressed, with the reason shown in the Alerts tab.")

# ============================================================================= 8. real video
with tabs[7]:
    vpath = Path(__file__).parent / "data" / "video_results.json"
    if not vpath.exists():
        st.info("No real video processed yet. Run `uv run python scripts/caption_video.py <clip.mp4>` with an API key: "
                "Claude vision captions sampled frames into the same detection schema, and the same agent indexes them.")
    else:
        vr = json.loads(vpath.read_text(encoding="utf-8"))
        st.markdown(f"<div class='v-hero'><b>One-sentence AI summary</b> of <code>{esc(vr['video'])}</code> "
                    f"({vr['frames']} frames sampled): {esc(vr['summary'] or '–')}</div>", unsafe_allow_html=True)
        st.write("")
        if vr["alerts"]:
            for a in vr["alerts"]:
                st.markdown(f"{badge(a['severity'])} {esc(a['message'])}", unsafe_allow_html=True)
        st.markdown("**Entities re-identified:** " + ", ".join(f"{e['label']} ({e['id']}, {e['sightings']} frames)"
                                                             for e in vr["entities"]))
        img_dir = Path(__file__).parent / "data" / "video_frames"
        shown = [c for c in vr["captions"] if (img_dir / f"frame_{c['frame'] - 1:04d}.jpg").exists()]
        step = max(1, len(shown) // 12)
        cols = st.columns(4)
        for k, c in enumerate(shown[::step][:12]):
            with cols[k % 4]:
                st.image(str(img_dir / f"frame_{c['frame'] - 1:04d}.jpg"), width="stretch")
                st.caption(f"F{c['frame']} · {c['ts'][11:19]} · {c['caption']}")
        with st.expander("All frame captions"):
            st.dataframe(pd.DataFrame([{"frame": c["frame"], "time": c["ts"][11:19], "caption": c["caption"],
                                        "objects": ", ".join(o["subtype"] for o in c["objects"])} for c in vr["captions"]]),
                         hide_index=True, width="stretch")

# ============================================================================= 9. how it works
with tabs[8]:
    st.graphviz_chart("""
digraph G { rankdir=LR; bgcolor="transparent";
 node [shape=box, style="rounded,filled", fillcolor="#1d232b", color="#3a4350", fontcolor="#e8eaed", fontname="Helvetica", fontsize=11];
 edge [color="#6f7b8b", fontcolor="#9aa4b2", fontname="Helvetica", fontsize=9];
 subgraph cluster_in { label="Sources"; fontcolor="#9aa4b2"; color="#2a313b";
   tel [label="Telemetry\\n(pos, alt, battery, wind, mode)"]; dock [label="Dock camera\\n(fixed, wide, low detail)"];
   drone [label="Drone camera\\n(patrol / track, close-up)"]; }
 perc [label="Perception\\ntext parser | VLM (Claude vision)\\n-> structured detections"];
 mem [label="Entity memory\\nre-ID, stays per zone,\\npattern-of-life baseline"];
 idx [label="Frame index\\nSQLite + FTS5\\n(time, object, zone, entity, text)", fillcolor="#16263a"];
 rules [label="Rule engine (fast path)\\nYAML rules, every frame,\\n'why' chain + suppression"];
 inc [label="Incident manager\\ngroups related alerts"];
 llm [label="Reasoner (slow path)\\nClaude on escalation only\\nevidence packet -> assessment", fillcolor="#2a2236"];
 pol [label="Drone policy\\ndeterministic + interlocks\\n(wind, battery, coverage gaps)"];
 ui [label="Dashboard / alerts\\nQ&A agent (Claude + tools)", fillcolor="#16263a"];
 tel -> perc; dock -> perc; drone -> perc; perc -> mem; perc -> idx; mem -> rules; rules -> inc; inc -> llm;
 mem -> llm [label="context"]; rules -> pol; mem -> pol; pol -> drone [label="launch / track / RTD"];
 llm -> ui; inc -> ui; idx -> ui [label="tools"]; mem -> idx;
}""", width="stretch")
    st.markdown("""
**Design principles**
1. **Two speeds.** Rules run on every frame (microseconds, deterministic, testable). Claude runs only when an incident
   opens or escalates (a handful of calls a day), reading an evidence packet built from memory.
2. **Memory is the product.** Re-identification turns detections into entities, and the baseline tells the agent what is
   normal *for this property*. Alerts are about deviations, not just objects.
3. **The LLM advises; it never flies.** Drone commands come from a deterministic policy with firmware interlocks, so a
   hallucination cannot crash the drone or leave the property unwatched.
4. **Every claim has evidence.** Alerts carry a "why" chain and frame ids; Q&A answers cite frames.
5. **Degrade gracefully.** Without an API key every LLM feature has a deterministic fallback; responses are cached.

**How it scales** (one property → a fleet)
- *Ingest*: one stream per dock into a queue (Kafka / Kinesis), partitioned by site; perception workers scale out.
- *Perception cost*: sample at 1 fps, skip frames with no change (frame differencing), run a small detector on the edge
  (dock GPU) and send only *keyframes* to the VLM; about 86k frames/day/drone become a few thousand VLM calls.
- *Storage*: frames and detections in Postgres + TimescaleDB (time partitions) with pgvector for semantic search;
  video in object storage, referenced by frame id.
- *State*: entity memory and baselines are per site (sharded by site id); the reasoner is stateless and reads them.
- *LLM*: on the slow path only, with prompt caching of the static system prompt and per-site budgets.
""")
    st.caption("Prototype: Python, Pydantic, SQLite FTS5, Streamlit, Plotly, Anthropic SDK (claude-opus-5-5).")
