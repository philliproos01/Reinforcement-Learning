# Racetrack with one-step Sarsa

## How P1 works

P1 loads two digitized racetracks from `tracks.json`. A state records position and velocity. At each step the driver chooses a legal acceleration, with a 10% chance that the acceleration is ignored. The simulator checks the entire movement segment for crashes and finish crossings. Crashes reset the car to a randomly chosen start cell at zero velocity within the same episode. Every move costs one step, and crossing the finish ends the race.

P1 initializes action values from short, crash-free routes calculated with acceleration noise disabled. It then drives with an epsilon-greedy policy and applies an every-visit Monte Carlo update after each completed race, using the remaining step cost from each visit. Its workflow runs an exploration sweep and a separate longer run, measures greedy policies with acceleration noise enabled, and shows sample trajectories with the noise disabled.

## What P2 changes

P2 keeps the two tracks, simulator, starting values, training schedule, and evaluation seeds. One-step Sarsa updates the value of the current state and action immediately. Its target is `-1 + Q(next_state, next_action)`, where `next_action` is the action selected by the same epsilon-greedy policy for the following move. The target is `-1` at the finish. Crashes and the 500-step time cap retain the successor value because the finish has not been crossed.

The main sweep uses 20,000 episodes per run, five seeds, exploration rates of 0.05 and 0.20, and a learning rate of 0.02. The longer run starts again from the same planned routes and uses 300,000 episodes, seed 11, exploration of 0.02, and a learning rate of 0.005. Both runs use a discount factor of 1. The episode-zero policies already have routes, so later checkpoints can be slower than the starting policy.

## Run in PowerShell

```powershell
Set-Location 'C:\Users\PhillipRoos\Documents\RL\Project 3\P2'
& '..\..\venv\Scripts\python.exe' .\experiments.py all
```

The full run writes artifacts to `results`. `all --quick` runs a smaller check and writes to `results_quick`. Use `main` or `refine` to train just one phase, `analyze` to print the model benchmarks, or `plot` to regenerate the figures from saved results. Add `--show` to open interactive graph windows for a plotting command. `--output PATH` selects a different output directory.

```powershell
& '..\..\venv\Scripts\python.exe' .\experiments.py plot --show
& '..\..\venv\Scripts\python.exe' -m unittest -v
```

## Outputs

| Phase | Left track GIF | Right track GIF | Graph |
| --- | --- | --- | --- |
| Main | [Learning](results/learning_left.gif) | [Learning](results/learning_right.gif) | [Learning curves](results/main_learning_curves.png) |
| Longer run | [Learning](results/refined_learning_left.gif) | [Learning](results/refined_learning_right.gif) | [Learning curves and model optimum](results/refined_learning_curves.png) |

The workflow also writes [sample trajectories](results/policy_trajectories.png), [measurements](results/measurements.csv), and the saved action-value tables in [policies.npz](results/policies.npz). As in P1, the main GIFs and saved main policies represent seed 11 at exploration 0.05. Each GIF shows a fixed-start greedy drive without acceleration noise at each checkpoint. The inset reports the mean across separate evaluation races with random starts and 10% acceleration failure.

## Full run results

The final evaluation used 1,000 greedy races per longer run, with acceleration noise enabled. Both longer Sarsa runs finished all 1,000 races within the 500-step cap. P1 Monte Carlo was faster on both tracks with the settings used here.

| Track | Sarsa mean steps | P1 Monte Carlo mean steps | Uncapped model optimum |
| --- | ---: | ---: | ---: |
| Left | 16.294 | 12.758 | 12.110 |
| Right | 9.448 | 8.964 | 8.951 |

The saved right-track main policy finished 95.6% of its final evaluation races within 500 steps. The transition model found that some starts can reach a state from which that policy never finishes, so the uncapped expected race length is infinite. The main curves still include the capped trials.
