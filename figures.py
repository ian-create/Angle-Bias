# -*- coding: utf-8 -*-
"""
The figures and numbers used in the README and the video. Run after data.py:

    python figures.py                      # figures into ./figures + the headline numbers
    python figures.py --player "N. Pijnaker"   # the player example figure for another player
    python figures.py --consistency        # also the split-half consistency check (a few minutes)

Every number quoted in the README comes from this script (or from the app, which uses the same analysis.py).
"""

import argparse
import unicodedata
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from scipy.ndimage import gaussian_filter
from scipy.stats import binomtest

import analysis as an

OUT_DIR = Path(__file__).resolve().parent / "figures"
BG, TEXT, MUTED, LINE = "#14161C", "#E6EDF3", "#8B93A1", "#2C3442"
LAVENDER, GOLD = "#C59BFF", "#FFC46B"


def polarAxes(ax):
    """Same orientation as the app: 0° (the reference direction) up, + = left."""
    ax.set_facecolor(BG)
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(1)
    ax.grid(False)
    ax.set_yticks([])
    ax.spines["polar"].set_color(LINE)
    ax.set_xticks(np.radians([90, 270]))
    ax.set_xticklabels(["L", "R"], color=MUTED)


def caption(ax, text):
    ax.text(0.5, -0.07, text, transform=ax.transAxes, ha="center", color=MUTED, fontsize=10)


def shotsFigure(events):
    """All shots taken while moving: shots per 5° slice of shot direction vs moving direction, with the smooth
    curve (dashed) the peak test compares against."""
    angles = events[(events["end_type"] == "shot") & (events["player_speed"] >= an.MIN_SPEED)]["move_ball_angle"].dropna().to_numpy()
    binDeg = 5
    fig, ax = plt.subplots(figsize=(6.5, 6.8), subplot_kw={"projection": "polar"}, facecolor=BG)
    polarAxes(ax)
    edges = np.arange(-180, 181, binDeg)
    counts, _ = np.histogram(angles, bins=edges)
    ax.bar(np.radians(edges[:-1] + binDeg / 2), counts, width=np.radians(binDeg) * 0.9, color=LAVENDER, alpha=0.85)
    d = an.wrap(an.ANGLE_GRID[:, None] - angles[None, :])
    smooth = np.exp(-0.5 * (d / 20) ** 2).sum(axis=1)
    smooth = smooth / smooth.sum() * len(angles) * binDeg   # expected shots per slice
    ax.plot(np.radians(np.r_[an.ANGLE_GRID, an.ANGLE_GRID[0]]), np.r_[smooth, smooth[0]], color=TEXT, lw=1.2, ls="--", alpha=0.7)
    ax.set_ylim(0, counts.max() * 1.1)
    caption(ax, f"{len(angles)} shots · per {binDeg}° slice · ↑ = moving direction · dashed = smooth curve")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "shots_vs_moving_direction.png", dpi=150, facecolor=BG)
    plt.close(fig)
    return angles


def shotSpeedFigures(events):
    """All shots taken while moving, drawn like the app's pass diagram: direction vs moving direction (↑),
    distance from the centre = shot speed. Two versions: one line per shot, and a heat map."""
    shots = events[(events["end_type"] == "shot") & (events["player_speed"] >= an.MIN_SPEED)]
    shots = shots.dropna(subset=["move_ball_angle", "ball_speed"])
    angles, speeds = shots["move_ball_angle"].to_numpy(), shots["ball_speed"].to_numpy()
    rTop = float(np.percentile(speeds, 99.5))   # outer ring; the few faster shots are drawn at the ring
    speeds = np.minimum(speeds, rTop * 0.999)
    note = f"{len(shots)} shots · ↑ = moving direction · distance from centre = shot speed"
    paths = []

    # Line version: one line per shot, centre -> (angle, speed)
    fig, ax = plt.subplots(figsize=(6.5, 6.8), subplot_kw={"projection": "polar"}, facecolor=BG)
    polarAxes(ax)
    for ang, r in zip(np.radians(angles), speeds):
        ax.plot([ang, ang], [0, r], color=LAVENDER, lw=1, alpha=0.5)
    paths.append("shots_speed_lines.png")

    # Heat map version: same bins and smoothing as the app (15° slices x 8 speed bands)
    fig2, ax2 = plt.subplots(figsize=(6.5, 6.8), subplot_kw={"projection": "polar"}, facecolor=BG)
    polarAxes(ax2)
    thetaEdges = np.arange(-180, 181, 15)
    rEdges = np.linspace(0, rTop, 9)
    counts, _, _ = np.histogram2d(angles, speeds, bins=[thetaEdges, rEdges])
    # gaussian_filter blurs the grid slightly; mode "wrap" joins -180° to +180° so the circle has no seam
    smooth = gaussian_filter(counts / counts.sum(), sigma=(0.7, 0.5), mode=("wrap", "nearest"))
    cmap = LinearSegmentedColormap.from_list("heat", [BG, LAVENDER])
    # pcolormesh fills each (angle, speed) cell; on polar axes the cells become wedges
    ax2.pcolormesh(np.radians(thetaEdges), rEdges, smooth.T, cmap=cmap, shading="flat")
    paths.append("shots_speed_heatmap.png")

    for f, a, name in [(fig, ax, paths[0]), (fig2, ax2, paths[1])]:
        a.plot([0, 0], [0, rTop], color=MUTED, lw=1)
        a.set_ylim(0, rTop)
        a.text(np.radians(-35), rTop * 1.04, f"{rTop:.0f} m/s shot speed", color=MUTED, fontsize=9)
        caption(a, note)
        f.tight_layout()
        f.savefig(OUT_DIR / name, dpi=150, facecolor=BG)
        plt.close(f)
    return paths


def playerFigure(kicks, players, pid, mode):
    """One player: every pass/shot vs moving direction (line length = ball speed), and actual vs expected."""
    name = players[players["player_id"] == pid].sort_values("match_date")["player_name"].iloc[-1]
    mine = kicks[kicks["player_id"] == pid]
    b = an.computeBias(kicks, mode, pid)
    rTop = float(np.percentile(kicks["ball_speed"], 99.5))
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.8), subplot_kw={"projection": "polar"}, facecolor=BG)
    for ax in axes:
        polarAxes(ax)
    ax = axes[0]
    for ang, r in zip(np.radians(mine["angle"]), np.minimum(mine["ball_speed"], rTop)):
        ax.plot([ang, ang], [0, r], color=LAVENDER, lw=1, alpha=float(np.clip(12 / np.sqrt(len(mine)), 0.2, 0.8)))
    ax.plot([0, 0], [0, rTop], color=MUTED, lw=1)
    ax.set_ylim(0, rTop)
    ax.text(np.radians(-35), rTop * 1.04, f"{rTop:.0f} m/s ball speed", color=MUTED, fontsize=9)
    caption(ax, f"{name}: {len(mine)} passes + shots · ↑ = {'moving direction' if mode == an.VELOCITY else 'hip facing'}")
    ax = axes[1]
    th = np.radians(np.r_[an.ANGLE_GRID, an.ANGLE_GRID[0]])
    ax.fill(th, np.r_[b["expected"], b["expected"][0]], color=MUTED, alpha=0.35, lw=0)
    ax.plot(th, np.r_[b["actual"], b["actual"][0]], color=GOLD, lw=2)
    ax.set_ylim(0, max(b["actual"].max(), b["expected"].max()) * 1.1)
    caption(ax, f"actual (gold) vs expected (grey) · bias {100 * b['bias']:.1f} · p = {b['p_value']:.3f}")
    fig.tight_layout()
    ascii_name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()   # "Mrčela" -> "Mrcela"
    path = OUT_DIR / f"player_{ascii_name.replace(' ', '_').replace('.', '')}_{mode}.png"
    fig.savefig(path, dpi=150, facecolor=BG)
    plt.close(fig)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--player", help="player name (as in the app) for the player example figure; default: the strongest bias")
    parser.add_argument("--hips-player", default="T. Mrčela",
                        help="player for the body pose example figure (default T. Mrčela: avoids passing straight where his hips face)")
    parser.add_argument("--consistency", action="store_true", help="also run the split-half consistency check")
    args = parser.parse_args()
    OUT_DIR.mkdir(exist_ok=True)
    if not an.tablesExist():   # no ./data yet: use the prepared tables instead of running data.py
        print("Downloading the prepared tables...")
        an.downloadTables()
    events, players = an.loadEvents(), an.loadPlayers()
    names = players.sort_values("match_date").groupby("player_id")["player_name"].last()

    print("== Own angle bias")
    for mode in (an.VELOCITY, an.HIPS):
        kicks = an.loadKicks(mode, events)
        table = an.biasTable(kicks, mode)
        sig = table[table["p_value"] < 0.05]
        print(f"{mode}: {len(kicks)} passes + shots, {len(table)} players with {an.SETTINGS[mode]['min_bias']}+, "
              f"{len(sig)} clearly above chance (p < 0.05; about {0.05 * len(table):.0f} expected by luck alone)")
        # Overall test: if no player had a real bias, each would still pass p < 0.05 with probability 0.05.
        # binomtest gives the chance of at least this many passing by luck alone.
        overall = binomtest(len(sig), len(table), 0.05, alternative="greater").pvalue
        print(f"   overall p (that many players above chance by luck alone) = {overall:.1e}")
        print("   strongest: " + ", ".join(f"{names[p]} {100 * b:.1f}" for p, b in zip(table["player_id"][:5], table["bias"][:5])))
        if args.consistency:
            c = an.splitHalfConsistency(kicks, mode)
            print(f"   split-half consistency ({c['players']} players, 30 random splits): "
                  f"left vs expected r = {c['left_excess_r']:.2f} (p = {c['left_excess_p']:.4f}), "
                  f"bias score r = {c['bias_r']:.2f} (p = {c['bias_p']:.4f})")
        if mode == an.VELOCITY:
            pid = table["player_id"].iloc[0] if not args.player else names[names == args.player].index[0]
            print(f"   figure: {playerFigure(kicks, players, pid, mode).name}")
        else:
            pid = names[names == args.hips_player].index[0]
            print(f"   figure: {playerFigure(kicks, players, pid, mode).name}")

    print("\n== Shots vs moving direction")
    angles = shotsFigure(events)
    t = an.shotPeakTest(angles)
    print(f"{t['n']} shots; biggest 10° bump centred {t['centre']:+.0f}° ({t['count']} shots vs {t['expected']:.1f} on the "
          f"smooth curve); chance of a bump that big anywhere = {t['p_value']:.3f}")
    print("   figure: shots_vs_moving_direction.png")
    print("   figures: " + ", ".join(shotSpeedFigures(events)))


if __name__ == "__main__":
    main()
