# -*- coding: utf-8 -*-
"""
Angle bias: the methods.

Everything that measures or tests something lives here, so the data builder (data.py), the app (app.py) and the
figures (figures.py) all use exactly the same code. Nothing in this file downloads anything or draws anything.

Angles are in degrees, wrapped to -180..180: 0 = straight along the reference direction, + = to the LEFT of it,
- = to the right. Pitch coordinates are SkillCorner's (metres, centre spot = 0, pitch 105 x 68).
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors

# ---------------------------------------------------------------- files written by data.py
DATA_DIR = Path(__file__).resolve().parent / "data"
EVENTS_FILE = DATA_DIR / "events.parquet"                    # every pass and shot, with its angles (20 matches)
PLAYERS_FILE = DATA_DIR / "players.parquet"                  # one row per player per match
POSE_KICKS_FILE = DATA_DIR / "pose_kicks.parquet"            # hip facing at the kick (2 body pose matches)
POSE_POSSESSION_FILE = DATA_DIR / "pose_possession.parquet"  # hip facing + ball position, every frame in possession

TABLE_FILES = [EVENTS_FILE, PLAYERS_FILE, POSE_KICKS_FILE, POSE_POSSESSION_FILE]
TABLES_ZIP = "angle_bias_tables.zip"   # the four tables zipped (python data.py --package), for the hosted app
TABLES_URL = "https://github.com/ian-create/Angle-Bias/releases/download/v1/" + TABLES_ZIP   # where that zip is published

POSE_MATCHES = [1925299, 1996435]   # the two matches with body pose data

# ---------------------------------------------------------------- settings
BALL_DIR_FRAMES = 5      # pass direction = where the ball goes over the next 0.5 s (tracking is 10 frames per second)
MIN_SPEED = 0.5          # m/s: below this the moving direction is unstable, so the pass is not measured
POSE_PER_TRACKING_FRAME = 2.5   # body pose is 25 frames per second, tracking 10
KICK_SEARCH = 5          # the kick is looked for within ±5 pose frames (±0.2 s) of SkillCorner's pass frame

# The two analyses. Each pass is compared with the most similar passes by OTHER players (n_neighbours).
VELOCITY, HIPS = "velocity", "hips"
SETTINGS = {
    VELOCITY: {"n_neighbours": 50, "min_bias": 50},   # all 20 matches, angle vs moving direction
    HIPS: {"n_neighbours": 30, "min_bias": 25},       # 2 body pose matches (far fewer passes), angle vs hip facing
}
DIRECTION_WEIGHT_M = 20  # "similar pass": 1 radian (57°) of pass direction counts like 20 m of distance
DENSITY_SIGMA_DEG = 10   # smoothing of the angle distributions
N_SIMULATIONS = 300      # simulated players for the chance level
ANGLE_GRID = np.arange(-180, 180) + 0.5   # 1° bins (centres)

MAX_BALL_DIST_M = 2.0    # "where the ball is": frames with the ball further than this from the feet are left out
CAMERA_GRID = (4, 4)     # pitch areas (along x, along y) for the camera fix

CLUSTER_SPREAD_M, MAX_CLUSTERS, MIN_PASSES_PER_CLUSTER, MIN_CLUSTER_PASSES = 8, 40, 6, 4


def wrap(a):
    """Angle difference into -180..180."""
    return (a + 180) % 360 - 180


def direction(v):
    """Direction of a 2-D vector (or an array of them, shape (2, n)) in degrees (0 = +x, anticlockwise positive)."""
    return np.degrees(np.arctan2(v[1], v[0]))


# ================================================================ 1. MEASURING EACH PASS
def attackDirections(meta, ids, xs, periods):
    """Which way each team attacks in each half: away from its own goalkeeper. Returns {(team_id, period): True if
    the team attacks towards +x}. Works whichever way the tracking has oriented each half."""
    attacksRight = {}
    for teamId in (meta["home_team"]["id"], meta["away_team"]["id"]):
        gkIds = [str(p["id"]) for p in meta["players"] if p["team_id"] == teamId and p["player_role"]["acronym"] == "GK"]
        isGk = np.isin(ids, gkIds)
        for period in np.unique(periods):
            gkX = xs[isGk & (periods == period)]
            attacksRight[(teamId, period)] = gkX.mean() < 0 if len(gkX) else True
    return attacksRight


def measurePasses(meta, events, tracking):
    """Every pass and shot of one match, with:
        move_ball_angle  pass direction vs the passer's moving direction (velocity) at the kick
        player_speed     passer's speed at the kick (m/s)
        ball_speed       ball speed over the first 0.5 s (m/s)
        pitch_angle      pass direction on the pitch (0 = towards the opponent goal, + = towards the left touchline)
    events: SkillCorner dynamic events; tracking: unravel's smoothed tracking (columns frame_id, id, x, y, vx, vy,
    period_id). Passes and shots are the player_possession events that end in a pass or a shot."""
    tracking = tracking.sort_values("frame_id", kind="stable").reset_index(drop=True)
    frameIds = tracking["frame_id"].to_numpy()
    frames = np.unique(frameIds)
    blockStart = np.searchsorted(frameIds, frames)          # each frame's rows are one block
    blockEnd = np.append(blockStart[1:], len(frameIds))
    xs, ys = tracking["x"].to_numpy(), tracking["y"].to_numpy()
    vxs, vys = tracking["vx"].to_numpy(), tracking["vy"].to_numpy()
    ids, periods = tracking["id"].to_numpy(), tracking["period_id"].to_numpy()
    ballX, ballY = np.full(len(frames), np.nan), np.full(len(frames), np.nan)
    ballRows = np.flatnonzero(ids == "ball")
    ballX[np.searchsorted(frames, frameIds[ballRows])] = xs[ballRows]
    ballY[np.searchsorted(frames, frameIds[ballRows])] = ys[ballRows]
    attacksRight = attackDirections(meta, ids, xs, periods)

    kicks = events[(events["event_type"] == "player_possession") & events["end_type"].isin(["pass", "shot"])]
    kicks = kicks[["match_id", "event_id", "end_type", "period", "frame_end", "player_id", "player_name", "team_id",
                   "pass_outcome", "x_end", "y_end", "player_targeted_x_reception", "player_targeted_y_reception",
                   "player_targeted_x_pass", "player_targeted_y_pass"]].copy()
    out = []
    for ev in kicks.to_dict("records"):
        row = (np.nan,) * 4
        k = np.searchsorted(frames, ev["frame_end"])
        j = k + BALL_DIR_FRAMES
        if j < len(frames) and frames[k] == ev["frame_end"] and frames[j] - frames[k] == BALL_DIR_FRAMES:
            block = slice(blockStart[k], blockEnd[k])
            hit = np.flatnonzero(ids[block] == str(int(ev["player_id"])))
            if len(hit):
                vx, vy = vxs[block][hit[0]], vys[block][hit[0]]
                bx, by = ballX[j] - ballX[k], ballY[j] - ballY[k]
                moveAngle = np.degrees(np.arctan2(vx * by - vy * bx, vx * bx + vy * by))   # signed angle velocity -> ball
                sign = 1 if attacksRight[(ev["team_id"], periods[block][0])] else -1
                row = (moveAngle, np.hypot(vx, vy), np.hypot(bx, by) / (BALL_DIR_FRAMES / 10),
                       np.degrees(np.arctan2(sign * by, sign * bx)))
        out.append(row)
    kicks[["move_ball_angle", "player_speed", "ball_speed", "pitch_angle"]] = np.array(out, dtype=float)
    return kicks


def matchPlayers(meta):
    """One row per player who played in the match."""
    rows = []
    for p in meta["players"]:
        total = p["playing_time"]["total"]
        if not total or not total.get("minutes_played"):
            continue
        team = meta["home_team"] if p["team_id"] == meta["home_team"]["id"] else meta["away_team"]
        rows.append({"match_id": meta["id"], "match_date": meta["date_time"], "player_id": p["id"],
                     "player_name": p["short_name"], "number": p["number"], "team_id": p["team_id"],
                     "team_name": team["short_name"], "position_acronym": p["player_role"]["acronym"],
                     "minutes": total["minutes_played"]})
    return pd.DataFrame(rows)


# ================================================================ 2. BODY POSE: HIP FACING
def hipFacing(joints):
    """Body facing from the HIPS, as a 2-D vector seen from above (None if the hips are missing).
    The right hip -> left hip line points to the player's left; forward is 90° clockwise from that.
    Hips were chosen over shoulders, head or hips + shoulders because they gave the most consistent angle bias
    on both pose matches: the shoulders turn early and twist with the kick, the head turns to scan."""
    if "lHip" not in joints or "rHip" not in joints:
        return None
    left = np.array(joints["lHip"]["xyz"][:2]) - np.array(joints["rHip"]["xyz"][:2])
    if np.linalg.norm(left) == 0:
        return None
    return np.array([left[1], -left[0]])


def facingAtKick(window):
    """window: {i: (ball, player)} for 24 pose frames, starting 8 frames (0.32 s) before SkillCorner's pass frame.
    The kick is the frame within ±0.2 s of the pass frame where the ball is closest to one of the passer's feet.
    Returns pass_vs_facing (pass direction vs hip facing), pass_vs_run, run_speed; or None if the pose is missing."""
    if len(window) < 24:
        return None
    ball = np.array([[window[i][0]["x"], window[i][0]["y"]] for i in range(24)], dtype=float)
    if np.isnan(ball).any() or any(window[i][1] is None for i in range(24)):
        return None
    best = None
    for k in range(8 - KICK_SEARCH, 8 + KICK_SEARCH + 1):
        J = window[k][1].get("joints")
        if not J or not all(n in J for n in ["lAnkle", "rAnkle", "lHip", "rHip"]):
            continue
        footDist = min(np.hypot(*(np.array(J[a]["xyz"][:2]) - ball[k])) for a in ["lAnkle", "rAnkle"])
        if best is None or footDist < best[1]:
            best = (k, footDist)
    if best is None:
        return None
    k = best[0]
    facing = hipFacing(window[k][1]["joints"])
    if facing is None:
        return None
    pos = lambda i: np.array([window[i][1]["x"], window[i][1]["y"]])
    run = pos(k + 3) - pos(k - 3)          # movement over 0.24 s around the kick
    passDir = ball[k + 10] - ball[k]       # ball over the next 0.4 s
    return {"pass_vs_facing": wrap(direction(passDir) - direction(facing)),
            "pass_vs_run": wrap(direction(passDir) - direction(run)),
            "run_speed": np.linalg.norm(run) / (6 / 25)}


def correctCamera(frames, nIterations=20):
    """'Where the ball is' relative to hip facing, with a camera fix.
    Body pose and ball are tracked separately, and in the pose data the ball sits about 0.3 m towards one touchline
    of the player (more on the far side of the pitch). Uncorrected, 'ball on the left' mostly showed which end the
    player was facing. Model: observed ball position = true position (turns with the body) + a camera offset per
    match and pitch area (4 x 4). Solved by alternating two averages: the true position in body coordinates, then
    the leftover per pitch area. Adds ball_vs_facing (+ = ball on the left) and ball_dist (m)."""
    area = (frames["match_id"].astype(str) + "_"
            + pd.cut(frames["x"], np.linspace(-53, 53, CAMERA_GRID[0] + 1)).astype(str) + "_"
            + pd.cut(frames["y"], np.linspace(-35, 35, CAMERA_GRID[1] + 1)).astype(str))
    rad = np.radians(frames["facing"].to_numpy())
    cos, sin = np.cos(rad), np.sin(rad)
    observed = frames[["ball_dx", "ball_dy"]].to_numpy()
    offset = np.zeros_like(observed)
    for _ in range(nIterations):
        r = observed - offset
        forward, leftward = (cos * r[:, 0] + sin * r[:, 1]).mean(), (-sin * r[:, 0] + cos * r[:, 1]).mean()
        expected = np.column_stack([cos * forward - sin * leftward, sin * forward + cos * leftward])
        offset = pd.DataFrame(observed - expected).groupby(area.to_numpy()).transform("mean").to_numpy()
    corrected = observed - offset
    return frames.assign(ball_vs_facing=wrap(direction(corrected.T) - frames["facing"]),
                         ball_dist=np.hypot(corrected[:, 0], corrected[:, 1]))


# ================================================================ 3. LOADING THE BUILT TABLES
def tablesExist():
    return all(f.exists() for f in TABLE_FILES)


def downloadTables(url=TABLES_URL):
    """Download the zipped tables (made by data.py --package) and unzip them into ./data.
    Used by the hosted app, where running data.py (about 3 GB of downloads) is not practical."""
    import io, zipfile, requests
    r = requests.get(url, timeout=120)
    r.raise_for_status()
    DATA_DIR.mkdir(exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        z.extractall(DATA_DIR)


def loadEvents():
    return pd.read_parquet(EVENTS_FILE)


def loadPlayers():
    return pd.read_parquet(PLAYERS_FILE)


def loadKicks(mode, events=None):
    """Passes + shots used for the angle analysis, with `angle` = the angle being studied:
    VELOCITY: pass vs moving direction (all 20 matches, passer moving at >= MIN_SPEED)
    HIPS:     pass vs hip facing (the 2 body pose matches)."""
    events = loadEvents() if events is None else events
    if mode == VELOCITY:
        k = events[events["player_speed"] >= MIN_SPEED].assign(angle=lambda d: d["move_ball_angle"])
    else:
        pose = pd.read_parquet(POSE_KICKS_FILE)
        k = events.merge(pose, on=["match_id", "event_id"]).assign(angle=lambda d: d["pass_vs_facing"])
    return k.dropna(subset=["angle", "pitch_angle", "x_end", "y_end", "ball_speed"]).reset_index(drop=True)


def loadBallFrames():
    """Every pose frame in possession with the ball within MAX_BALL_DIST_M of the feet, after the camera fix.
    (The fix uses frames with the ball up to 3 m away before the fix.)"""
    f = pd.read_parquet(POSE_POSSESSION_FILE)
    f = correctCamera(f[np.hypot(f["ball_dx"], f["ball_dy"]) <= 3].reset_index(drop=True))
    return f[f["ball_dist"] <= MAX_BALL_DIST_M]


# ================================================================ 4. OWN ANGLE BIAS
def angleDensity(angles):
    """Share of angles per 1° bin, smoothed around the circle (-180° and +180° are neighbours).
    2-D input = one row per simulated player."""
    angles = np.atleast_2d(angles)
    bins = np.floor(angles + 180).astype(int) % 360
    counts = np.zeros((angles.shape[0], 360))
    np.add.at(counts, (np.arange(angles.shape[0])[:, None], bins), 1)   # add.at: counts repeated indices too
    dens = gaussian_filter1d(counts, DENSITY_SIGMA_DEG, axis=1, mode="wrap")
    return dens / dens.sum(axis=1, keepdims=True)


def similarPasses(kicks, mode, rows):
    """For each pass in `rows`, the row numbers of the most similar passes by OTHER players.
    Similar = the same pass: played from about the same spot, in about the same direction on the pitch.
    The passer's moving direction / hip facing is NOT used, so what is left to compare is how each player was
    oriented for the same pass. (Tested against matching on spot + moving direction: players' bias repeats more
    between random halves of their passes this way, r 0.21 -> 0.32 for velocity.)"""
    rad = np.radians(kicks["pitch_angle"].to_numpy())
    features = np.column_stack([kicks["x_end"], kicks["y_end"], DIRECTION_WEIGHT_M * np.cos(rad), DIRECTION_WEIGHT_M * np.sin(rad)])
    owner = kicks["player_id"].to_numpy()
    nNb = SETTINGS[mode]["n_neighbours"]
    out = np.zeros((len(rows), nNb), dtype=int)
    for pid in np.unique(owner[rows]):
        mine = np.flatnonzero(owner[rows] == pid)
        others = np.flatnonzero(owner != pid)
        nn = NearestNeighbors(n_neighbors=nNb).fit(features[others])
        out[mine] = others[nn.kneighbors(features[rows[mine]], return_distance=False)]
    return out


def computeBias(kicks, mode, pid, matchIds=None, seed=0):
    """A player's own angle bias.
    actual   = the player's angles (smoothed distribution)
    expected = the angles of the most similar passes by other players, pooled
    bias     = share of the player's passes that would have to change angle to match the expected distribution
               (total variation distance), minus what chance alone gives for that many passes
    p_value  = how often a simulated player (each pass's angle drawn from its own similar passes) is as far from
               the expected as the real player
    Returns None if the player has no passes (in matchIds)."""
    isMine = kicks["player_id"].to_numpy() == pid
    if matchIds is not None:
        isMine &= kicks["match_id"].isin(list(matchIds)).to_numpy()
    mine = np.flatnonzero(isMine)
    if len(mine) == 0:
        return None
    angles = kicks["angle"].to_numpy()
    nb = similarPasses(kicks, mode, mine)
    actual, expected = angleDensity(angles[mine])[0], angleDensity(angles[nb].ravel())[0]
    tvd = 0.5 * np.abs(actual - expected).sum()
    pick = np.random.default_rng(seed).integers(0, nb.shape[1], size=(N_SIMULATIONS, len(mine)))
    nullTvd = 0.5 * np.abs(angleDensity(angles[nb[np.arange(len(mine)), pick]]) - expected).sum(axis=1)
    return {"n": len(mine), "actual": actual, "expected": expected,
            "bias": tvd - nullTvd.mean(), "p_value": (1 + (nullTvd >= tvd).sum()) / (1 + N_SIMULATIONS),
            "left_excess": (angles[mine] > 0).mean() - (angles[nb] > 0).mean()}


def biasTable(kicks, mode):
    """Bias for every player with at least SETTINGS[mode]['min_bias'] passes + shots, strongest first."""
    counts = kicks["player_id"].value_counts()
    rows = []
    for pid in counts[counts >= SETTINGS[mode]["min_bias"]].index:
        b = computeBias(kicks, mode, pid)
        rows.append({"player_id": pid, "n": b["n"], "bias": b["bias"], "p_value": b["p_value"], "left_excess": b["left_excess"]})
    return pd.DataFrame(rows).sort_values("bias", ascending=False).reset_index(drop=True)


def splitHalfConsistency(kicks, mode, nSplits=30, nSim=60, nPerm=2000, seed=0):
    """Is a player's bias a stable trait? Each player's passes are split into two random halves, and the
    correlation between the halves (across players) is measured, repeated nSplits times.
    Returns the mean correlation for left_excess (share left vs expected) and for the bias score, each with a
    permutation p-value: the second halves are shuffled between players (breaking any real link between a player's
    two halves) and the mean correlation recomputed nPerm times; p = share of shuffles at least as high."""
    rng = np.random.default_rng(seed)
    angles, owner = kicks["angle"].to_numpy(), kicks["player_id"].to_numpy()
    nb = similarPasses(kicks, mode, np.arange(len(kicks)))
    leftExcess = (angles > 0) - (angles[nb] > 0).mean(axis=1)
    minHalf = SETTINGS[mode]["min_bias"] // 2
    counts = pd.Series(owner).value_counts()
    players = counts.index[counts >= 2 * minHalf]

    def score(idx):
        expected = angleDensity(angles[nb[idx]].ravel())[0]
        tvd = 0.5 * np.abs(angleDensity(angles[idx])[0] - expected).sum()
        pick = rng.integers(0, nb.shape[1], size=(nSim, len(idx)))
        return tvd - (0.5 * np.abs(angleDensity(angles[nb[idx][np.arange(len(idx)), pick]]) - expected).sum(axis=1)).mean()

    rLeft, rBias, splits = [], [], []
    for _ in range(nSplits):
        half = rng.random(len(kicks)) < 0.5
        rows = []
        for p in players:
            m = np.flatnonzero(owner == p)
            a, b = m[half[m]], m[~half[m]]
            if len(a) >= minHalf and len(b) >= minHalf:
                rows.append((leftExcess[a].mean(), leftExcess[b].mean(), score(a), score(b)))
        r = np.array(rows)
        splits.append(r)
        rLeft.append(np.corrcoef(r[:, 0], r[:, 1])[0, 1])
        rBias.append(np.corrcoef(r[:, 2], r[:, 3])[0, 1])
    permLeft, permBias = np.zeros(nPerm), np.zeros(nPerm)
    for i in range(nPerm):
        for r in splits:
            order = rng.permutation(len(r))       # pair each first half with another player's second half
            permLeft[i] += np.corrcoef(r[:, 0], r[order, 1])[0, 1] / len(splits)
            permBias[i] += np.corrcoef(r[:, 2], r[order, 3])[0, 1] / len(splits)
    pValue = lambda real, perm: (1 + (perm >= real).sum()) / (1 + nPerm)
    return {"players": len(players), "left_excess_r": float(np.mean(rLeft)), "bias_r": float(np.mean(rBias)),
            "left_excess_p": pValue(np.mean(rLeft), permLeft), "bias_p": pValue(np.mean(rBias), permBias)}


# ================================================================ 5. SHOTS: PREFERRED ANGLES
def shotPeakTest(angles, window=10, bandwidth=20, nSim=2000, seed=1):
    """Are some shot angles (vs moving direction) preferred beyond a smooth curve?
    Smooth curve = the shots smoothed with a wide (bandwidth°) kernel. Every window° slice of the circle (in 1° steps)
    gets a z-score against that curve. The biggest one is compared with the biggest one in nSim simulated data sets
    drawn from the smooth curve (each refitted the same way), so testing every position is accounted for.
    Returns the centre of the biggest bump, its count, the smooth expectation and the chance of a bump that big."""
    angles = np.asarray(angles)
    n, rng = len(angles), np.random.default_rng(seed)

    def smooth(x):
        d = wrap(ANGLE_GRID[:, None] - x[None, :])
        k = np.exp(-0.5 * (d / bandwidth) ** 2).sum(axis=1)
        return k / k.sum()

    def biggestBump(x, p):
        c = np.bincount(np.floor(x + 180).astype(int) % 360, minlength=360)
        cw = np.convolve(np.r_[c, c[:window - 1]], np.ones(window), "valid")[:360]
        ew = np.convolve(np.r_[p, p[:window - 1]], np.ones(window), "valid")[:360] * len(x)
        z = (cw - ew) / np.sqrt(ew)
        return z.max(), z.argmax(), cw[z.argmax()], ew[z.argmax()]

    p = smooth(angles)
    zObs, at, count, expected = biggestBump(angles, p)
    simZ = []
    for _ in range(nSim):
        x = rng.choice(ANGLE_GRID, size=n, p=p) + rng.uniform(-0.5, 0.5, n)
        simZ.append(biggestBump(x, smooth(x))[0])
    return {"centre": ANGLE_GRID[at] + window / 2 - 0.5, "count": int(count), "expected": float(expected),
            "p_value": float(np.mean(np.array(simZ) >= zObs)), "n": n}


# ================================================================ 6. PASS MAP CLUSTERS
def passClusters(coords):
    """Common pass routes: k-means on (start x, start y, end x, end y), using the smallest k whose clusters are
    tight enough (typical distance to the cluster centre <= CLUSTER_SPREAD_M). Small clusters are dropped."""
    X = coords[["x0", "y0", "x1", "y1"]].to_numpy()
    kMax = int(min(MAX_CLUSTERS, len(X) // MIN_PASSES_PER_CLUSTER))
    if kMax < 2:
        return pd.DataFrame(columns=["x0", "y0", "x1", "y1", "n"])
    for k in range(2, kMax + 1):
        km = KMeans(n_clusters=k, n_init=4, random_state=0).fit(X)
        if np.sqrt(km.inertia_ / len(X) / 2) <= CLUSTER_SPREAD_M:
            break
    clusters = (coords.assign(cluster=km.labels_).groupby("cluster")
                .agg(x0=("x0", "mean"), y0=("y0", "mean"), x1=("x1", "mean"), y1=("y1", "mean"), n=("x0", "size")))
    return clusters[clusters["n"] >= MIN_CLUSTER_PASSES].sort_values("n", ascending=False)


def passCoords(passes):
    """Start and end of each pass (end = where the target received it, or was when it was played)."""
    return pd.DataFrame({"x0": passes["x_end"], "y0": passes["y_end"],
                         "x1": passes["player_targeted_x_reception"].fillna(passes["player_targeted_x_pass"]),
                         "y1": passes["player_targeted_y_reception"].fillna(passes["player_targeted_y_pass"]),
                         "ok": passes["pass_outcome"] == "successful"}).dropna(subset=["x0", "y0", "x1", "y1"])
