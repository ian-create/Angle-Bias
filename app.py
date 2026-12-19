# -*- coding: utf-8 -*-
"""
Angle bias explorer (Streamlit).

    python data.py          # once: downloads the data and builds ./data
    streamlit run app.py

Table page: search / filter / sort the players in the sidebar, click a player to open their page.
Player page: the sidebar lists the players; pick which of their matches to use (e.g. one position only); players
with body pose data can switch between the velocity analysis (all matches) and the body pose analysis (hips).
All the methods are in analysis.py; this file only loads, caches and draws.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # draw figures off-screen; Streamlit shows them as images
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.colors import LinearSegmentedColormap
import plotly.graph_objects as go
import streamlit as st
from scipy.ndimage import gaussian_filter
from mplsoccer import Pitch

import analysis as an

st.set_page_config(page_title="Angle bias explorer", layout="wide")

VELOCITY, HIPS = an.VELOCITY, an.HIPS
MIN_TABLE = 30           # default minimum of passes + shots for the table
MIN_SUBSET_BIAS = 20     # a bias for a chosen set of matches needs at least this many passes + shots
ANGLE_BIN_DEG, SPEED_BINS = 15, 8   # heat map version of the angle diagram
HEAT_X_EDGES, HEAT_Y_EDGES = np.linspace(-52.5, 52.5, 36), np.linspace(-34, 34, 24)   # pass-start shading

# Dark theme (also in .streamlit/config.toml), same colours for every team: teal = interface and pass-map routes,
# lavender = angle diagram, coral = where passes start and where the ball is, gold = small highlights.
# Neighbouring colours were checked to stay apart for colour-blind readers.
BG, PITCH_LINE, TEXT = "#14161C", "#2C3442", "#E6EDF3"
PRIMARY, SECONDARY, AMBER, CORAL = "#66E0C2", "#C59BFF", "#FFC46B", "#FF8FA3"
SHOT_COLOR, FAILED_COLOR, MUTED = "#FFFFFF", "#6B7280", "#8B93A1"

# No ./data yet (hosted app, or a fresh clone): download the prepared tables (python data.py --package) from
# this repo's GitHub release. python data.py instead rebuilds ./data from the raw open data.
if not an.tablesExist():
    try:
        with st.spinner("Downloading the prepared tables (once)..."):
            an.downloadTables()
    except Exception:
        st.error("No data yet: run  `python data.py`  once (it downloads the open data and builds ./data).")
        st.stop()


# ---------------------------------------------------------------- data (st.cache_data: computed once, then reused)
def dataVersion():
    """Changes when data.py rebuilds the tables, so the cached results are recomputed."""
    return tuple(f.stat().st_mtime for f in an.TABLE_FILES)


@st.cache_data
def loadBase(version):
    return an.loadEvents(), an.loadPlayers()


@st.cache_data
def loadKicks(mode, version):
    return an.loadKicks(mode, loadBase(version)[0])


@st.cache_data
def computeBias(mode, pid, matchIds, version):
    return an.computeBias(loadKicks(mode, version), mode, pid, matchIds)


@st.cache_data(persist="disk", show_spinner="Working out every player's angle bias (once, about a minute)...")
def biasTable(mode, version):
    return an.biasTable(loadKicks(mode, version), mode)


@st.cache_data
def ballFrames(version):
    return an.loadBallFrames()


@st.cache_data
def passClusters(coords):
    return an.passClusters(coords)


@st.cache_data
def playerTable(mode, version):
    """One row per player: name, team, positions, matches, passes + shots measured, bias (% above chance)."""
    _, players = loadBase(version)
    k = loadKicks(mode, version)
    if mode == HIPS:
        players = players[players["match_id"].isin(an.POSE_MATCHES)]
    latest = players.sort_values("match_date").groupby("player_id").last()
    t = pd.DataFrame({
        "Player": latest["player_name"], "Team": latest["team_name"],
        "Positions": players.groupby("player_id")["position_acronym"].agg(lambda s: "/".join(s.value_counts().index)),
        "Matches": players.groupby("player_id").size(), "Measured": k.groupby("player_id").size(),
    })
    t = t[t["Measured"].fillna(0) > 0]
    t["Bias"] = 100 * biasTable(mode, version).set_index("player_id")["bias"]
    return t.reset_index(names="player_id")


# ---------------------------------------------------------------- charts
def polarLayout(fig, rTop, height=360):
    """0° at the top, angles counter-clockwise (+ = left); no gridlines or radial labels."""
    fig.update_layout(
        height=height, margin=dict(l=30, r=30, t=6, b=20), paper_bgcolor=BG, plot_bgcolor=BG, font_color=TEXT,
        showlegend=False,
        polar=dict(bgcolor=BG,
                   angularaxis=dict(rotation=90, direction="counterclockwise", showgrid=False, ticks="",
                                    tickmode="array", tickvals=[90, 270], ticktext=["L", "R"],
                                    tickfont=dict(color=MUTED), linecolor=PITCH_LINE),
                   radialaxis=dict(range=[0, rTop], showgrid=False, showticklabels=False, showline=False, ticks="")))
    return fig


def ringLabel(fig, rTop, text):
    """Label on the outer ring (top right): what the distance from the centre means."""
    fig.add_trace(go.Scatterpolar(r=[rTop], theta=[-35], mode="text", text=[text],
                                  textposition="top right", textfont=dict(color=MUTED, size=11)))


def upLine(fig, rTop):
    """Thin line from the centre straight up: the reference direction (moving direction / hip facing)."""
    fig.add_trace(go.Scatterpolar(r=[0, rTop], theta=[0, 0], mode="lines", line=dict(color=MUTED, width=1)))


def polarHeat(fig, angles, radii, rTop, color):
    """Heat map on a polar grid: 15° direction bins x 8 distance bands (Barpolar: one wedge per cell)."""
    thetaEdges = np.arange(-180, 181, ANGLE_BIN_DEG)
    rEdges = np.linspace(0, rTop, SPEED_BINS + 1)
    counts, _, _ = np.histogram2d(np.asarray(angles), np.minimum(np.asarray(radii), rTop * 0.999), bins=[thetaEdges, rEdges])
    smooth = gaussian_filter(counts / max(counts.sum(), 1), sigma=(0.7, 0.5), mode=("wrap", "nearest"))
    centres = (thetaEdges[:-1] + thetaEdges[1:]) / 2
    T, R0 = np.meshgrid(centres, rEdges[:-1], indexing="ij")
    fig.add_trace(go.Barpolar(theta=T.ravel(), r=np.full(T.size, rEdges[1]), base=R0.ravel(), width=ANGLE_BIN_DEG,
                              marker=dict(color=smooth.ravel(), colorscale=[[0, BG], [1, color]], line_width=0)))


def angleDiagram(kicks, heat, rTop):
    """Pass direction vs the reference (↑); distance from the centre = ball speed. Line view: one line per pass/shot."""
    fig = go.Figure()
    if heat:
        polarHeat(fig, kicks["angle"], kicks["ball_speed"], rTop, SECONDARY)
    else:
        for isShot, c in [(False, SECONDARY), (True, SHOT_COLOR)]:
            sub = kicks[(kicks["end_type"] == "shot") == isShot]
            if sub.empty:
                continue
            r = np.minimum(sub["ball_speed"].to_numpy(), rTop * 0.999)
            # one line per pass: centre -> (angle, speed), with a gap (NaN) between passes
            fig.add_trace(go.Scatterpolar(r=np.column_stack([np.zeros_like(r), r, np.full_like(r, np.nan)]).ravel(),
                                          theta=np.repeat(sub["angle"].to_numpy(), 3), mode="lines",
                                          line=dict(color=c, width=1.3),
                                          opacity=0.9 if isShot else float(np.clip(12 / np.sqrt(len(r)), 0.2, 0.8))))
    upLine(fig, rTop)
    ringLabel(fig, rTop, f"{rTop:.0f} m/s ball speed")
    return polarLayout(fig, rTop)


def biasOverlay(b):
    """The player's actual angle distribution (gold line) over the expected one (grey area)."""
    top = max(b["actual"].max(), b["expected"].max()) * 1.1
    th = np.append(an.ANGLE_GRID, an.ANGLE_GRID[0])
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(r=np.append(b["expected"], b["expected"][0]), theta=th, fill="toself", mode="lines",
                                  line=dict(color=MUTED, width=0), fillcolor="rgba(139,147,161,0.35)"))
    fig.add_trace(go.Scatterpolar(r=np.append(b["actual"], b["actual"][0]), theta=th, mode="lines", line=dict(color=AMBER, width=2)))
    return polarLayout(fig, top)


def showChart(where, fig):
    """Plotly chart as a still image (staticPlot: no hover, zoom or toolbar)."""
    where.plotly_chart(fig, width="stretch", config={"staticPlot": True})


def passMap(passes, clustered):
    coords = an.passCoords(passes)
    fig, ax = plt.subplots(figsize=(8, 5.4), facecolor=BG)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.05)
    pitch = Pitch(pitch_type="skillcorner", pitch_length=105, pitch_width=68, line_alpha=0.75,
                  pitch_color=BG, line_color=PITCH_LINE, linewidth=1.5, line_zorder=2)
    pitch.draw(ax=ax)
    if len(coords):
        # shading: where the passes were played from (smoothed counts, drawn as a smooth surface)
        counts, _, _ = np.histogram2d(coords["x0"].clip(-52.49, 52.49), coords["y0"].clip(-33.99, 33.99), bins=[HEAT_X_EDGES, HEAT_Y_EDGES])
        dim = mcolors.to_hex(0.55 * np.array(mcolors.to_rgb(CORAL)) + 0.45 * np.array(mcolors.to_rgb(BG)))
        ax.imshow(gaussian_filter(counts / counts.sum(), 1.5).T, extent=(-52.5, 52.5, -34, 34), origin="lower",
                  interpolation="bicubic", aspect="auto", cmap=LinearSegmentedColormap.from_list("ramp", [BG, dim]), zorder=1)
    if clustered:
        # every pass faintly, then one arrow per common route (cluster)
        pitch.arrows(coords["x0"], coords["y0"], coords["x1"], coords["y1"], ax=ax, color=TEXT, alpha=0.16,
                     width=0.8, headwidth=5, headlength=5, zorder=2.5)
        for c in passClusters(coords).itertuples():
            pitch.arrows(c.x0, c.y0, c.x1, c.y1, ax=ax, color=PRIMARY, alpha=0.95, zorder=3, width=2, headwidth=4, headlength=4)
    else:
        ok = coords["ok"]
        for sel, c, label in [(ok, PRIMARY, f"completed ({ok.sum()})"), (~ok, FAILED_COLOR, f"not completed ({(~ok).sum()})")]:
            pitch.arrows(coords["x0"][sel], coords["y0"][sel], coords["x1"][sel], coords["y1"][sel], ax=ax, color=c,
                         alpha=0.75, width=1.2, headwidth=4, headlength=4, label=label, zorder=3)
        ax.legend(loc="upper left", bbox_to_anchor=(0, -0.01), ncol=2, frameon=False, labelcolor=TEXT, fontsize=9)
    return fig


def facts(items):
    """Label / value pairs as a compact block."""
    st.markdown("".join(f"<div style='color:{MUTED};font-size:0.85rem;margin-top:0.55rem'>{label}</div>"
                        f"<div style='font-size:1.0rem'>{value}</div>" for label, value in items), unsafe_allow_html=True)


def chartTitle(where, title, sub=""):
    """Centred title (and grey subtitle) above a chart."""
    where.markdown(f"<div style='text-align:center;font-weight:600'>{title}"
                   f"<div style='font-size:0.75rem;font-weight:400;color:{MUTED};min-height:1.1rem'>{sub}</div></div>",
                   unsafe_allow_html=True)


def spacer(where, rem):
    where.markdown(f"<div style='height:{rem}rem'></div>", unsafe_allow_html=True)


# ---------------------------------------------------------------- clickable player table (small custom component)
# st.dataframe can only select a whole row through a checkbox column, so the table is plain HTML: hovering a row
# highlights it, clicking it sends that player's id back to Python (setTriggerValue). Cells are filled with
# textContent (never as HTML), so names are shown as plain text.
TABLE_CSS = f"""
.wrap {{ max-height: 640px; overflow-y: auto; border: 1px solid {PITCH_LINE}; border-radius: 8px; }}
table {{ width: 100%; border-collapse: collapse; font-family: inherit; font-size: 0.92rem; color: {TEXT}; }}
th {{ position: sticky; top: 0; background: #1D2029; color: {MUTED}; font-weight: 500; text-align: left; padding: 9px 14px; }}
td {{ padding: 8px 14px; border-top: 1px solid #232733; }}
.num {{ text-align: right; }}
tbody tr {{ cursor: pointer; }}
tbody tr:hover {{ background: rgba(102, 224, 194, 0.10); }}
tbody tr.sel {{ background: rgba(102, 224, 194, 0.25); }}
td.pose {{ color: {AMBER}; }}
"""
TABLE_JS = """
export default function(component) {
    const { data, setTriggerValue, parentElement } = component;
    let wrap = parentElement.querySelector('.wrap');
    if (!wrap) {
        wrap = document.createElement('div');
        wrap.className = 'wrap';
        parentElement.appendChild(wrap);
    }
    wrap.replaceChildren();
    const table = document.createElement('table');
    const head = table.createTHead().insertRow();
    data.columns.forEach((name, i) => {
        const th = document.createElement('th');
        th.textContent = name;
        if (data.numeric[i]) th.className = 'num';
        head.appendChild(th);
    });
    const body = table.createTBody();
    data.rows.forEach((row) => {
        const tr = body.insertRow();
        row.cells.forEach((value, i) => {
            const td = tr.insertCell();
            td.textContent = value;
            if (data.numeric[i]) td.className = 'num';
            if (data.columns[i] === 'Body pose') td.className = 'pose';
        });
        tr.onclick = () => {
            body.querySelectorAll('tr.sel').forEach((other) => other.classList.remove('sel'));
            tr.classList.add('sel');
            setTriggerValue('clicked', row.id);
        };
    });
    wrap.appendChild(table);
}
"""
clickableTable = st.components.v2.component("player_table", css=TABLE_CSS, js=TABLE_JS)

# ---------------------------------------------------------------- state
# Streamlit forgets a widget's value when the widget isn't drawn on a run (the filters are hidden on player pages).
# Writing each value back into st.session_state keeps it.
FILTER_DEFAULTS = {"who": "All players", "teams": [], "positions": [], "sortBy": "Passes",
                   "minMeasured": MIN_TABLE, "analysis": VELOCITY}
for key, default in FILTER_DEFAULTS.items():
    st.session_state[key] = st.session_state.get(key, default)
st.session_state.setdefault("pid", None)   # the open player (None = table page)


def openPlayer(pid):
    st.session_state.pid = pid


def openSearched():
    """Search box: picking a name opens that player's page; the box is then cleared for the next search."""
    pid = st.session_state["playerSearch"]
    st.session_state["playerSearch"] = None
    if pid is not None:
        openPlayer(pid)


def backToTable():
    st.session_state.pid = None


version = dataVersion()
events, players = loadBase(version)
table = playerTable(VELOCITY, version)                     # the table: all 20 matches
poseIds = set(playerTable(HIPS, version)["player_id"])     # players with body pose passes
table["Body pose"] = np.where(table["player_id"].isin(poseIds), "✓", "")
if st.session_state.pid not in set(table["player_id"]):
    st.session_state.pid = None
playerOpen = st.session_state.pid is not None

# the filtered and sorted players (used by the table and by the sidebar list)
shown = table[table["Measured"] >= st.session_state["minMeasured"]]
if st.session_state["who"] == "Body pose only":
    shown = shown[shown["player_id"].isin(poseIds)]
if st.session_state["teams"]:
    shown = shown[shown["Team"].isin(st.session_state["teams"])]
if st.session_state["positions"]:
    shown = shown[shown["Positions"].apply(lambda s: any(p in s.split("/") for p in st.session_state["positions"]))]
sortColumn = {"Passes": "Measured", "Bias": "Bias"}[st.session_state["sortBy"]]
shown = shown.sort_values(sortColumn, ascending=False, na_position="last").reset_index(drop=True)

# ---------------------------------------------------------------- sidebar: search & sort (table page) or player list
# Search: a selectbox filters its options as you type and shows them as a dropdown. It searches every player,
# whatever the filters below are set to, and picking one opens their page.
searchNames = table.set_index("player_id").sort_values("Player").apply(lambda r: f"{r.Player} · {r.Team}", axis=1)
st.sidebar.selectbox("Search player", searchNames.index, index=None, key="playerSearch", on_change=openSearched,
                     format_func=lambda pid: searchNames[pid], placeholder="Type a name...")
if not playerOpen:
    st.sidebar.segmented_control("Players", ["All players", "Body pose only"], key="who", width="stretch")
    if st.session_state["who"] is None:
        st.session_state["who"] = "All players"
    st.sidebar.multiselect("Team", sorted(table["Team"].unique()), key="teams")
    st.sidebar.multiselect("Position", sorted({p for s in table["Positions"] for p in s.split("/")}), key="positions")
    st.sidebar.slider("Minimum passes + shots measured", 1, int(table["Measured"].max()), key="minMeasured")
    st.sidebar.radio("Sort by (highest first)", ["Passes", "Bias"], horizontal=True, key="sortBy")
else:
    st.sidebar.caption(f"{len(shown)} players · sorted by {st.session_state['sortBy'].lower()}")
    with st.sidebar.container(height=680):   # scrollable list
        for r in shown.itertuples():
            st.button(f"{r.Player} · {r.Team}", key=f"player_{r.player_id}", on_click=openPlayer, args=(int(r.player_id),),
                      type="primary" if r.player_id == st.session_state.pid else "tertiary")

# ---------------------------------------------------------------- page: table
if not playerOpen:
    st.title("Angle bias explorer")
    st.caption("Click a player to open their page. **Passes measured** = passes + shots made while moving (all 20 matches). "
               "**Bias** = share of their passes (%) at angles other players wouldn't use for the same passes, beyond "
               "what luck explains (blank = too few passes). **Body pose** = also in the two matches with body pose data.")
    cols = ["Player", "Team", "Positions", "Matches", "Body pose", "Passes measured", "Bias"]
    data = {"columns": cols, "numeric": [False, False, False, True, False, True, True],
            "rows": [{"id": int(r["player_id"]),
                      "cells": [r["Player"], r["Team"], r["Positions"], str(int(r["Matches"])), r["Body pose"],
                                str(int(r["Measured"])), "" if pd.isna(r["Bias"]) else f"{r['Bias']:.1f}"]}
                     for r in shown.to_dict("records")]}
    clicked = clickableTable(data=data, key="player_table", on_clicked_change=lambda: None).clicked
    st.caption(f"{len(shown)} players")
    if clicked is not None:
        openPlayer(int(clicked))
        st.rerun()   # start again, now showing the player page
    st.stop()

# ---------------------------------------------------------------- page: player
pid = st.session_state.pid
row = table[table["player_id"] == pid].iloc[0]
st.button("← Back to the table", on_click=backToTable)
if pid in poseIds:   # switch between the velocity analysis (all matches) and the body pose analysis (hips)
    st.segmented_control("Analysis", [VELOCITY, HIPS], key="analysis", label_visibility="collapsed",
                         format_func={VELOCITY: "Velocity (all matches)", HIPS: "Body pose (hips)"}.get)
    if st.session_state["analysis"] is None:
        st.session_state["analysis"] = VELOCITY
    mode = st.session_state["analysis"]
else:
    mode = VELOCITY
pRows = players[players["player_id"] == pid].sort_values("match_date")
if mode == HIPS:
    pRows = pRows[pRows["match_id"].isin(an.POSE_MATCHES)]
last = pRows.iloc[-1]
st.header(f"#{last['number']}  {last['player_name']}")
st.markdown(f"{last['team_name']} · {row['Positions']}")

# which matches to use: all, the matches in one position, or any selection
matchTeams = players.groupby("match_id")["team_name"].unique()
label = {r.match_id: f"vs {[t for t in matchTeams[r.match_id] if t != r.team_name][0]} · {r.position_acronym}"
         for r in pRows.itertuples()}
if len(pRows) > 1:
    boxKey = {m: f"use_{mode}_{pid}_{m}" for m in pRows["match_id"]}   # one checkbox per match
    for k in boxKey.values():
        st.session_state.setdefault(k, True)
    positions = pRows["position_acronym"].value_counts()
    if len(positions) > 1:
        presets = ["All matches"] + [f"{p} only ({n} {'match' if n == 1 else 'matches'})" for p, n in positions.items()]
        posOf = dict(zip(pRows["match_id"], pRows["position_acronym"]))

        def applyPreset():
            choice = st.session_state[f"preset_{mode}_{pid}"]
            for m, k in boxKey.items():
                st.session_state[k] = choice == "All matches" or posOf[m] == positions.index[presets.index(choice) - 1]

        st.radio("Matches", presets, horizontal=True, key=f"preset_{mode}_{pid}", on_change=applyPreset)
    boxCols = st.columns(min(4, len(pRows)))
    for i, (m, k) in enumerate(boxKey.items()):
        boxCols[i % len(boxCols)].checkbox(label[m], key=k)
    matchIds = [m for m, k in boxKey.items() if st.session_state[k]]
else:
    matchIds = list(pRows["match_id"])
    st.caption(f"Match: {label[matchIds[0]]}")
spacer(st, 3)
if not matchIds:
    st.warning("Pick at least one match.")
    st.stop()
allSelected = set(matchIds) == set(pRows["match_id"])

kicks = loadKicks(mode, version)
mine = kicks[(kicks["player_id"] == pid) & kicks["match_id"].isin(matchIds)]
myPasses = events[(events["player_id"] == pid) & events["match_id"].isin(matchIds) & (events["end_type"] == "pass")]
sel = pRows[pRows["match_id"].isin(matchIds)]
rTop = float(np.percentile(kicks["ball_speed"], 99.5))   # outer ring of the angle diagram
b = computeBias(mode, pid, None if allSelected else tuple(sorted(matchIds)), version)
minBias = an.SETTINGS[mode]["min_bias"] if allSelected else MIN_SUBSET_BIAS
hasBias = b is not None and b["n"] >= minBias

# top row: facts, the angle diagram (heat map switch under its title), and actual vs expected
colFacts, colA, colBias = st.columns([0.9, 1.3, 1.3])
chartTitle(colA, "Moving direction angle" if mode == VELOCITY else "Hip facing angle",
           f"{(mine['end_type'] == 'pass').sum()} passes · {(mine['end_type'] == 'shot').sum()} shots")
viewHeat = colA.toggle("Heatmap version", value=False, key="heatVersion")
chartTitle(colBias, f"<span style='color:{AMBER}'>Actual</span> vs <span style='color:#B4BAC4'>expected</span>")
spacer(colBias, 2.5)   # same height as the switch, so the two circles line up
with colFacts:
    completed = (myPasses["pass_outcome"] == "successful").sum()
    items = []
    if hasBias:
        items += [("Own angle bias", f"{100 * b['bias']:.1f}"),
                  ("Certainty", f"p = {b['p_value']:.3f} ({'clearly above chance' if b['p_value'] < 0.05 else 'could be chance'})")]
    items += [("Matches / minutes", f"{len(sel)} · {sel['minutes'].sum():.0f} min"),
              ("Passes", f"{completed}/{len(myPasses)} completed"),
              ("Shots", f"{(mine['end_type'] == 'shot').sum()}")]
    facts(items)
showChart(colA, angleDiagram(mine, viewHeat, rTop))
if hasBias:
    showChart(colBias, biasOverlay(b))
else:
    colBias.info(f"Not enough passes + shots for an own-bias score ({0 if b is None else b['n']}; needs {minBias}).")

# second row: the pass map (body pose analysis: with "where the ball is" beside it)
colMap, colSide = st.columns([1.7, 1]) if mode == HIPS else st.columns([0.2, 1.7, 0.2])[1:2] + [None]
with colMap:
    header = st.container(horizontal=True, horizontal_alignment="center", vertical_alignment="center", gap="medium")
    header.markdown("**Pass map** (attacking →)", width="content")
    clustered = header.toggle("Pass clusters", value=True)
    fig = passMap(myPasses, clustered)
    st.pyplot(fig)
    plt.close(fig)

if mode == HIPS:
    with colSide:
        chartTitle(st, "Where the ball is while they have it")
        frames = ballFrames(version)
        frames = frames[(frames["player_id"] == pid) & frames["match_id"].isin(matchIds)]
        if frames.empty:
            st.info("No body pose frames in possession.")
        else:
            fig = go.Figure()
            polarHeat(fig, frames["ball_vs_facing"], frames["ball_dist"], an.MAX_BALL_DIST_M, CORAL)
            upLine(fig, an.MAX_BALL_DIST_M)
            ringLabel(fig, an.MAX_BALL_DIST_M, f"{an.MAX_BALL_DIST_M:.0f} m")
            showChart(st, polarLayout(fig, an.MAX_BALL_DIST_M))
