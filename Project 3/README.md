# Project 3 — Temporal difference learning

This project contains three Python experiments and a [report](Project%203%20Report.docx). Each experiment has its own README with more detail.

| Part | Experiment | Main comparison |
| --- | --- | --- |
| [P1](P1/README.md) | Cliff walking | Sarsa vs. Q-learning with cliff penalties of −100 and −10 |
| [P2](P2/README.md) | Racetrack | One-step Sarsa vs. the Monte Carlo baseline from Project 2 |
| [P3](P3/README.md) | Vertical drone landing | Sarsa with small and large touchdown speed penalties |

## Install dependencies

[requirements.txt](requirements.txt) lists the NumPy, Matplotlib, and Pillow versions used for the results. The shared `RL\venv` already has them installed. To install the listed versions into that environment, run this from `Project 3`.

```powershell
& '..\venv\Scripts\python.exe' -m pip install -r .\requirements.txt
```

## Run all three experiments

Open PowerShell and run the following from the `Project 3` folder. The commands use the shared `RL\venv` environment, which has NumPy, Matplotlib, and Pillow installed. You can also run each command individually after setting `$python`.

```powershell
Set-Location 'C:\Users\PhillipRoos\Documents\RL\Project 3'
$python = (Resolve-Path -LiteralPath '..\venv\Scripts\python.exe').Path

# P1: textbook cliff penalty, then reduced cliff penalty
& $python .\P1\cliff_walking.py
& $python .\P1\cliff_walking.py --cliff-reward -10 --plot '.\P1\learning_curves_penalty_10.png'

# P2: both racetracks, both training phases, and the model benchmark
& $python .\P2\experiments.py all

# P3: both touchdown penalties, the plots, and the training replay
& $python .\P3\experiment.py --animate
```

These commands regenerate the files at the standard output paths. P2 includes a 300,000-episode training phase on each track. Both P2 and P3 print progress while training.

## P1 — Cliff walking outputs

The script writes three PNGs per penalty in `P1`. It also prints the mean return, steps, and cliff falls over the last 100 training episodes of each run.

| Figure | Textbook penalty (−100) | Reduced penalty (−10) |
| --- | --- | --- |
| Episode return and falls during training | [Learning curves](P1/learning_curves.png) | [Learning curves](P1/learning_curves_penalty_10.png) |
| Ordinary step cost and extra cost from falling | [Return breakdown](P1/learning_curves_return_breakdown.png) | [Return breakdown](P1/learning_curves_penalty_10_return_breakdown.png) |
| Side-by-side paths with exploration off | [Greedy paths](P1/learning_curves_greedy_paths.png) | [Greedy paths](P1/learning_curves_penalty_10_greedy_paths.png) |

With the textbook penalty, Sarsa averaged −27.35 reward per episode and Q-learning averaged −50.40. With the reduced penalty, the averages were −20.26 and −19.89, respectively. The path figures show one matched-seed replay per method. The learning curves and return breakdowns average 100 training runs per method.

## P2 — Racetrack outputs

The Sarsa experiment writes to `P2\results` and prints final evaluation and model benchmark summaries.

| Output | Contents |
| --- | --- |
| [Main learning curves](P2/results/main_learning_curves.png) | Training and greedy evaluation for both tracks and exploration rates |
| [Longer training curves](P2/results/refined_learning_curves.png) | Greedy evaluation during the 300,000-episode runs, with the model optimum as a reference |
| [Policy trajectories](P2/results/policy_trajectories.png) | Example routes on both tracks and in both training phases |
| Main training GIFs | [Left track](P2/results/learning_left.gif) and [right track](P2/results/learning_right.gif) |
| Longer training GIFs | [Left track](P2/results/refined_learning_left.gif) and [right track](P2/results/refined_learning_right.gif) |
| [Measurements](P2/results/measurements.csv) and [policies](P2/results/policies.npz) | Checkpoint and final evaluation metrics and the saved action values |

Run `& $python .\P2\experiments.py plot --show` from `Project 3` to open the existing graphs without training again. The GIFs replay checkpoint policies with acceleration noise off. The numerical evaluation keeps the 10% acceleration failure rate.

### Original Project 2 Monte Carlo baseline

The report compares P2 against the measurements already saved at `C:\Users\PhillipRoos\Downloads\Project 2\Submitting\P1\results\measurements.csv`. The longer runs averaged 12.758 and 8.964 steps for Monte Carlo on the left and right tracks, compared with 16.294 and 9.448 steps for Sarsa. The dashed lines in the longer Sarsa learning curves show the separate model benchmark.

To rerun the original Monte Carlo code, use the following in the same PowerShell session. It writes a separate results folder and closes the original graph windows after five seconds.

```powershell
Push-Location 'C:\Users\PhillipRoos\Downloads\Project 2\Submitting\P1'
try {
    & $python .\experiments.py all --output '.\results_reproduced' --display-seconds 5
} finally {
    Pop-Location
}
```

## P3 — Drone landing outputs

The experiment writes to `P3\results`. It prints a final comparison of touchdown rate, gentle landing rate, mean touchdown speed and time, ceiling hits, and timeouts.

| Output | Contents |
| --- | --- |
| [Landing comparison](P3/results/landing_comparison.png) | Gentle landing rate during training and the final touchdown speed distribution |
| [Landing outcomes](P3/results/landing_outcomes.png) | Gentle landings, hard landings, ceiling hits, and timeouts across training checkpoints |
| [Learned actions](P3/results/learned_actions.png) | Final thrust choices by altitude and velocity, with a sample landing path |
| [Training GIF](P3/results/landing_training.gif) and [final frame](P3/results/landing_replay_final.png) | Side-by-side landings at six checkpoints, generated with `--animate` |
| [Checkpoint metrics](P3/results/checkpoint_metrics.csv), [final metrics](P3/results/final_metrics.csv), and [landing trials](P3/results/landing_trials.csv) | Training evaluations, final averages by seed, and individual held-out trials |

The full run produced 0.0% gentle landings with weight 0.02 and 99.2% with weight 1.0. Mean touchdown speed was 2.69 m/s and 0.52 m/s, respectively. A gentle landing means a touchdown at 1 m/s or less. If a GIF preview stays still, open the saved file in a browser.

## Short runs

Use these commands from `Project 3` to check the workflow with smaller training budgets. These runs write to separate folders, so the full results stay available. Their measurements will differ from the report.

```powershell
& $python .\P1\cliff_walking.py --runs 5 --episodes 50 --plot '.\P1\quick_results\learning_curves.png'
& $python .\P2\experiments.py all --quick
& $python .\P3\experiment.py --quick --animate
```

P1 writes to `P1\quick_results`. P2 and P3 write to `P2\results_quick` and `P3\results_quick`. Use `--help` with any script to see its other options.
