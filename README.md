# Angle Bias
Video: https://youtu.be/l0s9K-cp15M

Live app: https://angle-bias-az7t7igacehwt4x6yki6xa.streamlit.app/

## Introduction
Angle bias is a term often used in video scouting. However, it's almost always used as either a general descriptor or just to describe ambipedalness. In this project I hope to use data to quantify and further explore angle bias. This could help scouts and analysts better profile players.

Here, I look at the angle bias of players when releasing the ball (passes and shots). This angle I'm exploring is the angle between the direction the player is facing at the moment of the release and the direction the ball goes. I then visualize and look for patterns to find insight on these angles. I recognize there is a lot more to angle bias, but for convenience I use "angle bias" to refer to this release angle.

## Method
### Finding Angles Using Body Pose Data
I use the body pose data to find the direction the hips are facing at the moment of release, taken as the frame (within ±0.2 s of SkillCorner's pass frame) where the ball is closest to one of the passer's feet.
- The hips are preferred over the shoulders because they gave the most consistent angle bias across both pose matches; the shoulders often turn toward the target early and twist with the kick.

I then take the ball's direction over the 0.4 s after release. The angle is the ball's direction relative to the hips. Plotting all of a player's angles gives a basic idea of which angles they use more or less. However, a player's personal angle bias is confounded with the location and direction of the pass.
- For example, a fullback on the touchline can only pass inside, so whether those passes go to his left or right mostly depends on whether he is facing up or down the pitch.

To combat this issue, I used nearest-neighbor matching so each pass is compared to the 30 most similar passes by other players (based on start location and direction) to create an expected distribution of angles which is then compared to the actual angle distribution of the player.
- Note that because players are likely to place themselves in locations and situations that match their preferred angles, the confounder is also partly a mediator, so this adjustment is likely conservative.

### Using player velocity to expand the dataset
Because there are only two matches of body pose data available, I used the tracking data to find the direction the player was moving at the moment of release. A few other small changes were made as well to better accommodate the different data. Since a player usually moves roughly in the direction they're facing, this allowed me to expand my dataset to all 20 games. Although this data was less accurate, I was still able to find patterns and draw conclusions from it.

## Results
| | Velocity (20 games) | Body pose (2 games) |
|---|---|---|
| Passes + shots measured | 15,362 | 1,795 |
| Players scored (min. passes) | 105 (50+) | 34 (25+) |
| Players with bias above chance (p < 0.05) | **31 (30%)** | **16 (47%)** |
| Split-half consistency, bias score r-value | 0.16 (p < 0.001) | 0.39 (p < 0.001) |

*__Table 1.__ A player's p-value is how often 300 simulated players, passing at random angles drawn from the similar passes, look as biased as the real one. r-value is the correlation between bias scores measured on two random halves of each player's passes; its p-value comes from shuffling the halves between players.*

Even with conservative adjustments and limited data, we can see from the table that angle bias is a real, consistent, individual trait that differs between players.

![T. Mrčela: pass angles relative to hip facing, actual vs expected](figures/player_T_Mrcela_hips.png)

*__Figure 1.__ Taken from the Streamlit*

This figure visualizes Mrčela's angle bias, and we can see that he prefers the diagonal angles to each side (around 30° on the left and 45° on the right) and avoids the straight-ahead angle. 

As an example of practical use: his coaches could see this and try to create more diagonally angled passing options for him; an opposition analyst could tell their players to focus on cutting off diagonal passing lanes based on his body orientation; a scout could better see how well Mrčela fits a team whose build-up shape gives the center-back a diagonal option to each side.

## Open-source potential
*analysis.py*, *data.py*, and *app.py* can be used by scouts and analysts to visualize and analyze angle bias on any kloppy-formatted tracking data or SkillCorner body pose data. This can also be built upon to further explore angle bias in future work.

## Limitations + Future work
- Limited amount of data. With more data, we could do more detailed analysis. 
  - e.g. analyzing only shots, types of passes, left vs right foot, different situations like under pressure.
- A full angle bias analysis shouldn't just be about the release but include every single touch. I think this is likely where the most value is.
  - In the Streamlit I have a visualization of where the ball is when the player has possession. However, I couldn't figure out how to accurately identify every touch of the ball.

## Run it
Python 3.11 or newer.

```
pip install -r requirements.txt
python data.py           # downloads the SkillCorner open data (about 3 GB) and builds the tables in ./data
streamlit run app.py     # the app
python figures.py        # the figures and numbers in this README (add --consistency for Table 1's r values)
```

Faster shortcut (skips the 3 GB download):

```
pip install -r requirements.txt
streamlit run app.py     # skips data.py: downloads the same tables, already built by data.py (3 MB, this repo's GitHub release)
python figures.py
```

- `data.py`: downloads the open data and builds the tables in `./data`
- `analysis.py`: all the methods (angles, hip facing, similar-pass matching, bias score, tests)
- `app.py`: the Streamlit app
- `figures.py`: the README figures and numbers

License: MIT (`LICENSE.md`).
