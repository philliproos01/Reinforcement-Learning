# Does a speed penalty produce gentler drone landings?

## Run in PowerShell

```powershell
Set-Location 'C:\Users\PhillipRoos\Documents\RL\Project 3\P3'
& '..\..\venv\Scripts\python.exe' .\experiment.py
```

The full command writes three plots and the CSV files into `results`. Use `--quick` for a short run with three training seeds and 500 episodes per seed. It writes to `results_quick`. The shared RL virtual environment supplies NumPy and Matplotlib. The simulator itself uses the Python standard library.

```powershell
& '..\..\venv\Scripts\python.exe' .\experiment.py --quick
& '..\..\venv\Scripts\python.exe' -m unittest -v
```

`--help` lists options for the training budget, reward weights, and output folder.

## Watch the training replay

```powershell
& '..\..\venv\Scripts\python.exe' .\experiment.py --animate
```

The [training GIF](results/landing_training.gif) shows both learned policies from a fixed start of 5 m and zero vertical velocity at six training checkpoints. On each replay, exploration is off and the weights stay fixed. The drone panels show one training seed. The lower graph shows mean gentle landing rates from the separate checkpoint evaluations across all training seeds. The command also saves the [final frame](results/landing_replay_final.png) as a PNG. Rendering uses Pillow, which is installed in the shared RL virtual environment. If a preview only shows a still frame, open the GIF in a browser.

## Design

The simulator models height and vertical velocity. Each command holds one of three net accelerations (−2, 0, or +2 m/s²) for up to 0.25 seconds. The simulator solves for ground contact inside a step and measures downward speed at that instant. Each start samples a height uniformly from 4–6 m and a velocity uniformly from −0.5 to +0.5 m/s. A trip stops at touchdown, at the 10 m ceiling, or after 20 seconds.

Both agents use tabular one-step Sarsa with height and velocity bins, the same initialization and schedules, and a discount factor of 1. Every step costs 0.15 reward units. Landing adds a cost of `weight × touchdown_speed²`, with weights 0.02 and 1.0. Hitting the ceiling adds a cost of 8 in both conditions. A timeout counts as a nonlanding and is treated as truncation when training.

Each condition used 20 training seeds and 10,000 episodes per seed. Within a seed the two conditions had the same sequence of starting states and the same settings. Checkpoints were evaluated on 96 fixed starts. Final greedy evaluation used a separate set of 240 held-out starts shared by every trained policy. A landing is classified as gentle at 1 m/s or below. Gentle landing rate uses all attempts as its denominator.

## Results

| Touchdown penalty weight | Gentle landings | Touchdown rate | Mean touchdown speed | Mean time to touchdown |
| ---: | ---: | ---: | ---: | ---: |
| 0.02 | 0 / 4,800 (0.0%) | 100% | 2.69 m/s | 2.38 s |
| 1.00 | 4,760 / 4,800 (99.2%) | 100% | 0.52 m/s | 3.85 s |

The stronger penalty led to slower touchdowns and added about 1.47 seconds to the average descent. A paired bootstrap over training seeds gave a 95% interval of 98.2–99.9 percentage points for the improvement in gentle landing rate on the fixed test starts. The result applies to this vertical simulator and reward design.

The [comparison plot](results/landing_comparison.png) shows the checkpoint learning curves and the cumulative distribution of final touchdown speeds. The [checkpoint metrics](results/checkpoint_metrics.csv), [final metrics by seed](results/final_metrics.csv), and [individual landing trials](results/landing_trials.csv) contain the underlying measurements.

The [landing outcomes plot](results/landing_outcomes.png) splits each checkpoint's greedy evaluation into gentle landings, hard landings, ceiling hits, and timeouts. Rates are averaged across seeds. The [learned action map](results/learned_actions.png) compares the two final greedy policies for the first training seed (42 by default). Each colored cell shows the selected thrust for that altitude and vertical velocity. States visited fewer than 20 times during training are gray. The line on each map shows the same 5 m flight used in the animation.
