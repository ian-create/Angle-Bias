# Angle Bias
Video: <YouTube link, max 3 minutes>

Live app: https://angle-bias-az7t7igacehwt4x6yki6xa.streamlit.app/

## Introduction
Angle bias is a term often used in video scouting. However, it's almost always used as either a general descriptor or just to describe ambipedalness. In this project I hope to use data to quantify and further explore angle bias.

In this project, I look at the angle bias of players when releasing the ball(passes and shots). This angle I'm exploring is the angle between the direction the player is facing the moment of the release and the direction ball goes. I then visualize and look for patterns to find insight on these angles.

## Method
### Finding Angles Using Body Pose Data
I use the body pose data to find the direction the hips are facing at the moment of release, taken as the frame (within ±0.2 s of SkillCorner's pass frame) where the ball is closest to one of the passer's feet.
- The direction of the hips is preferred over the shoulders because they gave the most consistent angle bias across both pose matches; the shoulders often turn towards the target early and twist with the kick.

I then take the ball's direction over the 0.4 s after release. The angle is the ball's direction relative to the hips. Plotting all of a player's angles gives a basic idea of which angles they use more or less. However, a player's personal angle bias is confounded with the location and direction of the pass.
- For example, a fullback on the touchline can only pass inside, so whether those passes go to his left or right mostly depends on whether he is facing up or down the pitch

To combat this issue, I used nearest-neighbor matching so each pass is compared to the 30 most similar passes by other players (based on start location and direction) to create an expected distribution of angles which is then compared to the actual angle distribution of the player.
- Note that because players are likely to place themselves in locations and situations that match their preferred angles, the confounder is also partly a mediator so this adjustment is likely conservative.

### Using player velocity to expand dataset
Because there's only two matches of body pose data available, I used the tracking data to track the direction the player was moving at the moment of release. A few other small changes were made as well to better accommodate for the different data. Since a player is usually moving in the direction they're facing, this allowed me to expand my dataset to all 20 games. Although this data was less accurate, I was still able to find patterns and draw conclusions from this data.

## Results
| | Velocity (20 games) | Body pose (2 games) |
|---|---|---|
| Passes + shots measured | 15,362 | 1,795 |
| Players scored (min. passes) | 105 (50+) | 34 (25+) |
| Players with bias above chance (p < 0.05) | **31 (30%)** | **16 (47%)** |
| Split-half consistency, bias score (r) | 0.16 (p < 0.001) | 0.39 (p < 0.001) |

<sub>A player's p is how often 300 simulated players, passing at random angles drawn from the similar passes, look as biased as the real one. r is the correlation between bias scores measured on two random halves of each player's passes; its p comes from shuffling the halves between players.</sub>

- <n> of <m> players clearly above chance (p < 0.05) for velocity, <n> of <m> for hips (about 5% expected by luck).
- Example player(s): <figure from figures.py>.
- Shots: all <n> shots vs moving direction: one sharp preferred angle about 55° to the right (51–61°: 38 shots vs ~21
  on a smooth curve; chance of a bump that big anywhere ≈ 1%), no mirror peak on the left.

![T. Mrčela: pass angles relative to hip facing, actual vs expected](figures/player_T_Mrcela_hips.png)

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
