# -*- coding: utf-8 -*-
"""
Downloads the SkillCorner open data and builds the tables the app and the figures use (in ./data).

    python data.py

- 20 A-League 2024/25 matches (metadata, dynamic events, tracking) from github.com/SkillCorner/opendata
- body pose for 2 of them (about 620 MB each, zipped) from huggingface.co/datasets/SkillCorner/opendata-bodypose

Run it once; it takes a while (tracking is ~90 MB per match, then smoothed with unravelsports; the body pose files
are streamed line by line). Finished matches are kept, so if it stops, running it again carries on where it was.
If you already have the data locally, point to it instead of downloading:
    python data.py --opendata path/to/opendata/data --bodypose path/to/folder/with/the/jsonl.zip/files
To zip the built tables (about 4 MB) for the hosted app (attach the zip to a GitHub release, see README):
    python data.py --package
"""

import argparse
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from kloppy import skillcorner
from unravel.soccer import KloppyPolarsDataset

import analysis as an

GITHUB = "https://raw.githubusercontent.com/SkillCorner/opendata/master/data"
GITHUB_LFS = "https://media.githubusercontent.com/media/SkillCorner/opendata/master/data"   # big files (Git LFS)
HUGGINGFACE = "https://huggingface.co/datasets/SkillCorner/opendata-bodypose/resolve/main/raw"
RAW_DIR = an.DATA_DIR / "raw"
FRAME_RE = re.compile(rb'^\{"frame":\s*(\d+)')   # reads a pose line's frame number without parsing the whole line


def download(url, path, chunkMb=8):
    """Download url to path (skipped if path exists). Writes to a .part file first, so a broken download is not
    mistaken for a finished one."""
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + ".part")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total, done = int(r.headers.get("content-length", 0)), 0
        with open(part, "wb") as fh:
            for chunk in r.iter_content(chunkMb * 2 ** 20):
                fh.write(chunk)
                done += len(chunk)
                if total > 50 * 2 ** 20:
                    print(f"\r    {path.name}: {done / 2 ** 20:.0f} / {total / 2 ** 20:.0f} MB", end="", flush=True)
    if total > 50 * 2 ** 20:
        print()
    part.replace(path)
    return path


def matchFile(matchId, suffix, opendata, lfs=False):
    """A match file: from the local opendata folder if given, otherwise downloaded (tracking: URL, read directly)."""
    if opendata:
        return str(Path(opendata) / "matches" / str(matchId) / f"{matchId}_{suffix}")
    if lfs:
        return f"{GITHUB_LFS}/matches/{matchId}/{matchId}_{suffix}"
    return str(download(f"{GITHUB}/matches/{matchId}/{matchId}_{suffix}", RAW_DIR / str(matchId) / f"{matchId}_{suffix}"))


# ---------------------------------------------------------------- 1. passes and shots in all 20 matches
def buildMatch(matchId, opendata):
    """Measure every pass and shot of one match (kept in data/raw/<match>/ so a rerun skips it)."""
    done = RAW_DIR / str(matchId) / "kicks.parquet", RAW_DIR / str(matchId) / "players.parquet"
    if all(p.exists() for p in done):
        return pd.read_parquet(done[0]), pd.read_parquet(done[1])
    metaPath = matchFile(matchId, "match.json", opendata)
    with open(metaPath, encoding="utf-8") as fh:
        meta = json.load(fh)
    events = pd.read_csv(matchFile(matchId, "dynamic_events.csv", opendata), low_memory=False)
    raw = skillcorner.load(meta_data=metaPath, raw_data=matchFile(matchId, "tracking_extrapolated.jsonl", opendata, lfs=True))
    # unravelsports adds smoothed velocities (vx, vy) to kloppy's tracking
    tracking = KloppyPolarsDataset(kloppy_dataset=raw, add_smoothing=True, orient_ball_owning=False).data.to_pandas()
    kicks, players = an.measurePasses(meta, events, tracking), an.matchPlayers(meta)
    done[0].parent.mkdir(parents=True, exist_ok=True)
    kicks.to_parquet(done[0])
    players.to_parquet(done[1])
    return kicks, players


# ---------------------------------------------------------------- 2. body pose (one pass over each file)
def readPose(matchId, zipPath, kicks, possessions):
    """Streams one body pose file (~3.3 GB of JSON lines inside the zip) once, and collects:
    - for each pass/shot: the 24 pose frames around the kick (-> hip facing at the kick, see analysis.facingAtKick)
    - for every frame of every player possession: hip facing and where the ball is relative to the feet."""
    start = {e: int(np.floor(an.POSE_PER_TRACKING_FRAME * f)) - 8 for e, f in zip(kicks["event_id"], kicks["frame_end"])}
    passer = dict(zip(kicks["event_id"], kicks["player_id"].astype(int)))
    wantKick, wantPossession = {}, {}
    for e, s in start.items():
        for f in range(s, s + 24):
            wantKick.setdefault(f, []).append(e)
    for p in possessions.itertuples():
        for f in range(int(np.floor(an.POSE_PER_TRACKING_FRAME * p.frame_start)), int(np.ceil(an.POSE_PER_TRACKING_FRAME * p.frame_end)) + 1):
            wantPossession.setdefault(f, []).append(int(p.player_id))
    windows, frames = {e: {} for e in start}, []
    with zipfile.ZipFile(zipPath) as z, z.open(z.namelist()[0]) as fh:
        for line in fh:
            m = FRAME_RE.match(line)
            if not m:
                continue
            f = int(m.group(1))
            if f not in wantKick and f not in wantPossession:
                continue
            rec = json.loads(line)
            players = {p["player_id"]: p for p in rec["player_data"]}
            for e in wantKick.get(f, []):
                windows[e][f - start[e]] = (rec["ball_data"], players.get(passer[e]))
            ball = rec["ball_data"]
            if ball["x"] is None:
                continue
            for pid in wantPossession.get(f, []):
                J = (players.get(pid) or {}).get("joints")
                if not J or "lAnkle" not in J or "rAnkle" not in J:
                    continue
                facing = an.hipFacing(J)
                if facing is None:
                    continue
                feet = (np.array(J["lAnkle"]["xyz"][:2]) + np.array(J["rAnkle"]["xyz"][:2])) / 2
                frames.append({"match_id": matchId, "player_id": pid, "pose_frame": f, "facing": an.direction(facing),
                               "x": feet[0], "y": feet[1], "ball_dx": ball["x"] - feet[0], "ball_dy": ball["y"] - feet[1]})
    kickRows = []
    for e, w in windows.items():
        angles = an.facingAtKick(w)
        if angles:
            kickRows.append({"match_id": matchId, "event_id": e, **angles})
    return pd.DataFrame(kickRows), pd.DataFrame(frames)


def package():
    """Zip the four built tables, for the hosted app (it downloads this zip when ./data is missing)."""
    out = an.DATA_DIR.parent / an.TABLES_ZIP
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in an.TABLE_FILES:
            z.write(f, f.name)
    print(f"{out.name}: {out.stat().st_size / 2 ** 20:.1f} MB -> attach it to a GitHub release (see README)")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--opendata", help="local copy of the opendata repository's data folder (skips downloading)")
    parser.add_argument("--bodypose", help="local folder with 1925299.jsonl.zip and 1996435.jsonl.zip (skips downloading)")
    parser.add_argument("--package", action="store_true", help="only zip the built tables into angle_bias_tables.zip")
    args = parser.parse_args()
    if args.package:
        package()
        return
    an.DATA_DIR.mkdir(exist_ok=True)

    matchesList = Path(args.opendata) / "matches.json" if args.opendata else download(f"{GITHUB}/matches.json", RAW_DIR / "matches.json")
    matchIds = pd.read_json(matchesList)["id"].tolist()
    kickParts, playerParts = [], []
    for n, matchId in enumerate(matchIds, start=1):
        print(f"[{n}/{len(matchIds)}] match {matchId}", flush=True)
        kicks, players = buildMatch(matchId, args.opendata)
        kickParts.append(kicks)
        playerParts.append(players)
    events = pd.concat(kickParts, ignore_index=True)
    pd.concat(playerParts, ignore_index=True).to_parquet(an.PLAYERS_FILE)
    events.to_parquet(an.EVENTS_FILE)
    print(f"{len(events)} passes + shots in {len(matchIds)} matches -> {an.EVENTS_FILE.name}")

    kickParts, frameParts = [], []
    for matchId in an.POSE_MATCHES:
        zipPath = (Path(args.bodypose) / f"{matchId}.jsonl.zip" if args.bodypose
                   else download(f"{HUGGINGFACE}/{matchId}.jsonl.zip", RAW_DIR / "bodypose" / f"{matchId}.jsonl.zip"))
        print(f"reading body pose for match {matchId} (a few minutes)...", flush=True)
        allEvents = pd.read_csv(matchFile(matchId, "dynamic_events.csv", args.opendata), low_memory=False)
        possessions = allEvents[allEvents["event_type"] == "player_possession"]
        kicks, frames = readPose(matchId, zipPath, events[events["match_id"] == matchId], possessions)
        kickParts.append(kicks)
        frameParts.append(frames)
    poseKicks = pd.concat(kickParts, ignore_index=True)
    poseKicks.to_parquet(an.POSE_KICKS_FILE)
    pd.concat(frameParts, ignore_index=True).to_parquet(an.POSE_POSSESSION_FILE)
    nPose = events["match_id"].isin(an.POSE_MATCHES).sum()
    print(f"hip facing at the kick for {len(poseKicks)} of {nPose} passes + shots -> {an.POSE_KICKS_FILE.name}")
    print("done: run  streamlit run app.py")


if __name__ == "__main__":
    main()
