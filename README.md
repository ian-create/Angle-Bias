# Angle bias: the directions players pass relative to how they move and face

> **DRAFT.** The rules require the README to be in your own words and to match your video. The sections below
> marked ✏️ are notes (facts and numbers) to rewrite in your own words, then delete these notes.
> Limit: 1,000 words and at most 2 figures/tables in total.

Video: <YouTube link, max 3 minutes>

Live app: https://angle-bias-az7t7igacehwt4x6yki6xa.streamlit.app/

## ✏️ Why angle bias
- Scouts and analysts look at where a player passes on the pitch, rarely at the angle relative to their own body or run.
- Idea: some players consistently play passes at particular angles relative to their moving direction / body
  (e.g. always opening up to one side), more than other players making the same passes.
- Who it is for: scouts (profiling a player's habits), analysts and coaches (opponent analysis, pressing traps
  that close the preferred side), players (awareness of their own habits).

## ✏️ Data
- SkillCorner open data, A-League 2024/25: 20 matches of tracking + dynamic events; body pose for 2 of them.
- Only the provided data is used; everything is downloaded by `data.py`.

## ✏️ Method
- Each pass and shot: the angle between the ball's direction (first 0.5 s) and
  (a) the passer's moving direction (velocity from tracking, all 20 matches), and
  (b) the direction the hips face at the kick (body pose, 2 matches). Hips were more consistent than shoulders,
  head or both combined (the shoulders twist with the kick, the head turns to scan).
- Expected: for every pass, the 50 most similar passes by *other* players (30 for body pose): same start spot and
  same direction on the pitch. So the comparison is "same pass, different player": only the body / run differs.
- Own angle bias = share of a player's passes at angles the expected distribution doesn't account for (total
  variation distance), minus what luck gives for that many passes (300 simulated players). p-value from the same
  simulations.
- Check that it is a trait: split each player's passes into random halves; the halves agree (r = <from figures.py --consistency>).
- Camera fix for "where the ball is" (body pose and ball are tracked separately: a per-area offset is removed).

## ✏️ Results
- <n> of <m> players clearly above chance (p < 0.05) for velocity, <n> of <m> for hips (about 5% expected by luck).
- Example player(s): <figure from figures.py>.
- Shots: all <n> shots vs moving direction: one sharp preferred angle about 55° to the right (51–61°: 38 shots vs ~21
  on a smooth curve; chance of a bump that big anywhere ≈ 1%), no mirror peak on the left.

## ✏️ Limitations
- 20 matches; body pose only 2 matches (~1,800 passes).
- No foot information in the data; moving direction is unstable below 0.5 m/s (those passes are left out).

## ✏️ Open-source potential
- `analysis.py` is self-contained: the angle measures, the "same pass" expected and the bias test can be applied to
  any tracking data with velocities (and body pose where available).

## Run it

Python 3.11 or newer.

```
pip install -r requirements.txt
python data.py          # once: downloads the open data (about 3 GB in total) and builds ./data. Takes a while.
streamlit run app.py    # the explorer, opens in the browser
python figures.py       # the README figures (./figures) and the numbers quoted above
```

The hosted app does not run `data.py`: when `./data` is missing it downloads the same tables, zipped with
`python data.py --package`, from this repository's GitHub release.

`python figures.py --consistency` also runs the split-half consistency check (a few minutes).
If you already have the data locally: `python data.py --opendata <opendata>/data --bodypose <folder with the .jsonl.zip files>`.

| File | What it does |
|---|---|
| `data.py` | downloads the SkillCorner open data (GitHub, Hugging Face) and builds the tables in `./data` |
| `analysis.py` | every method: angle measurement, hip facing, camera fix, expected angles, bias test, shot peak test |
| `app.py` | Streamlit app: player table, player pages |
| `figures.py` | the figures and numbers used in this README and the video |

Built with kloppy, unravelsports, mplsoccer, scikit-learn, Streamlit and Plotly. Licence: MIT (`LICENSE.md`).
