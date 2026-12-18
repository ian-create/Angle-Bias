# Angle bias: the directions players pass relative to how they move and face

> **DRAFT.** The rules require the README to be in your own words and to match your video. The sections below
> marked ✏️ are notes (facts and numbers) to rewrite in your own words, then delete these notes.
> Limit: 1,000 words and at most 2 figures/tables in total.

Video: <YouTube link, max 3 minutes>

Live app: https://angle-bias-az7t7igacehwt4x6yki6xa.streamlit.app/

## Introduction
Angle bias is a term often used in video scouting. However, it's almost always used as either a general descriptor or just to describe ambipedalness. In this project I hope to use data to quantify and further explore angle bias.

In this project, I look at the angle bias of players when releasing the ball(passes and shots). This angle I'm exploring is the angle between the direction the player is facing the moment of the release and the direction ball goes. I then visualize and look for patterns to find insight on these angles.

## ✏️ Method
### Finding Angles Using Body Pose Data
I use the body pose data to find the direction the hips are facing at the moment of release, taken as the frame (within ±0.2 s of SkillCorner's pass frame) where the ball is closest to one of the passer's feet.
- The direction of the hips is preferred over the shoulders because they gave the most consistent angle bias across both pose matches; the shoulders often turn towards the target early and twist with the kick.
I then take the ball's direction over the 0.4 s after release. The angle is the ball's direction relative to the hips. Plotting all of a player's angles gives a basic idea of which angles they use more or less. However, a player's personal angle bias is confounded with the location and direction of the pass.
- For example, a fullback on the touchline can only pass inside, so whether those passes go to his left or right mostly depends on whether he is facing up or down the pitch
- For example, a fullback that mostly plays the ball from the edge of the field has half of the horizontal angles cut off and so angles horizontally solely depend on if the pass is played facing forward or backwards.
To combat this issue, I used nearest-neighbor matching so each pass is compared to the 30 most similar passes by other players(based on start location and direction) to created a expected distribution of angles which is then compared to the actual angle distribution of the player.
- Note that because players are likely to place themselves in locations and situations that match their preferred angles, the confounder is also partly a mediator so this adjustment is likely conservative.

![T. Mrčela: pass angles relative to hip facing, actual vs expected](figures/player_T_Mrcela_hips.png)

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
