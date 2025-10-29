# Pacman MDP Planner

A decision making agent that uses a Markov Decision Process (MDP) solver to control Pacman.
The agent computes state utilities with value iteration and selects actions that maximize long term expected rewards, enabling successful gameplay in dynamic environments.

# Overview

This project applies planning based reinforcement techniques to autonomous navigation in Pacman.
The environment is modeled as an MDP consisting of:
- A finite state space defined by grid positions
- A set of legal actions (North, South, East, West)
- Stochastic transitions based on intended and side movements
- A reward function that reflects food, capsules, ghost proximity and danger zones
- A discounted future reward value updated by value iteration

For every move:
1. Rewards are updated from the current game state
2. Utilities are recomputed until convergence
3. The action that leads to the highest utility successor state is chosen

The agent does not learn from data. All decisions come from real time utility calculation instead of Q learning.

Key features:
- Value iteration control logic
- Dynamic reward shaping for both small and larger grids
- Support for stochastic transitions

# Tech Stack

Python 2.7


# How To Run It

1. Clone the repository:
```bash
git clone https://github.com/lynyi07/pacman-mdp-planner.git
cd pacman-mdp-planner
```

2. Execute the agent on a small grid:
```bash
python pacman.py -p MDPAgent -l smallGrid
```

3. Execute the agent on a medium grid:
```bash
python pacman.py -p MDPAgent -l mediumClassic
```

4. Evaluate multiple episodes:
```bash
python pacman.py -p MDPAgent -q -n 25 -l smallGrid
python pacman.py -p MDPAgent -q -n 25 -l mediumClassic
```

# Visual Output
### Small or Medium Grid Demonstration

Example results from a single evaluation episode:
```
Pacman emerges victorious! Score: 504
Wins so far: 1
-----------------------
Average Score: 504.0
Scores:        504.0
Win Rate:      1/1 (1.00)
Record:        Win
```
<p align="center">
  <img src="assets\pacman-small-grid-demo.gif" alt="Pacman Gameplay Demo on Small Grid" width="350"><br>
</p>

<p align="center">
  <img src="assets\pacman-medium-grid-demo.gif" alt="Pacman Gameplay Demo on Medium Classic Grid" width="600"><br>
</p>

### Evaluation Over Multiple Episodes
Example results over 25 evaluation episodes:
```
Pacman died! Score: -508
Wins so far: 0
-----------------------
Pacman emerges victorious! Score: 504
Wins so far: 1
-----------------------
Pacman emerges victorious! Score: 499
Wins so far: 2
...
```

Summary:
```
Average Score: 255.08
Scores:        -508.0, 504.0, 499.0, 487.0, -507.0, 506.0, 494.0, 504.0, 497.0, 500.0, 498.0, 493.0, 495.0, -505.0, 506.0, 485.0, -505.0, 501.0, 505.0, -532.0, 489.0, 500.0, 491.0, -521.0, 501.0
Win Rate:      19/25 (0.76)
Record:        Loss, Win, Win, Win, Loss, Win, Win, Win, Win, Win, Win, Win, Win, Loss, Win, Win, Loss, Win, Win, Loss, Win, Win, Win, Loss, Win
```

# License
This project extends the Pacman AI framework originally developed at the University of California, Berkeley:
http://ai.berkeley.edu/