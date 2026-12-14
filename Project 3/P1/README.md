# Cliff Walking

`cliff_walking.py` implements tabular Sarsa and Q-learning for Example 6.6 of Sutton and Barto's *Reinforcement Learning: An Introduction* (printed page 132, PDF page 154). The textbook grid has 4 rows and 12 columns. The start and goal are at opposite ends of the bottom row, with the cliff between them. Ordinary moves cost 1, including moves against a boundary and the move into the goal. Entering the cliff costs 100 and sends the agent back to the start within the same episode. Only reaching the goal ends the episode.

## Run in PowerShell

From `Project 3\P1`, run the textbook configuration with the shared RL virtual environment. The script uses NumPy and Matplotlib, both of which are installed in that environment.

```powershell
& '..\..\venv\Scripts\python.exe' '.\cliff_walking.py'
```

The command writes the [learning curves](learning_curves.png), [return breakdown](learning_curves_return_breakdown.png), and [greedy path maps](learning_curves_greedy_paths.png) beside the script and prints a summary to the terminal. To reproduce the reduced cliff penalty experiment or see all configuration options, run the commands below.

```powershell
& '..\..\venv\Scripts\python.exe' '.\cliff_walking.py' --cliff-reward -10 --plot '.\learning_curves_penalty_10.png'
& '..\..\venv\Scripts\python.exe' '.\cliff_walking.py' --help
```

Use `--rows` and `--columns` to change the grid size. The two added plots share the directory and stem of the `--plot` path. Supply a different `--plot` path when testing other settings to keep all three baseline plots.

## Results

Both experiments used 100 runs per method, 500 episodes per run, learning rate 0.5, exploration probability 0.1, discount factor 1, and base seed 42. Both methods used epsilon-greedy behavior throughout training and started each run with zero action values. Sarsa uses the next action it will actually take to compute its update. Q-learning uses the highest value available at the next state.

The table shows averages over episodes 401–500 across all runs. The plots show the trailing 10-episode averages for episode return and cliff falls, with approximate pointwise 95% confidence intervals across runs.

| Cliff reward | Method | Return per episode | Steps per episode | Falls per 100 episodes |
| ---: | --- | ---: | ---: | ---: |
| −100 | Sarsa | −27.35 | 22.63 | 4.77 |
| −100 | Q-learning | −50.40 | 16.93 | 33.81 |
| −10 | Sarsa | −20.26 | 19.72 | 5.98 |
| −10 | Q-learning | −19.89 | 16.90 | 33.32 |

With the textbook penalty, Sarsa took more steps but fell about one seventh as often, earning about 23 more reward per episode. With the [reduced cliff penalty](learning_curves_penalty_10.png), Sarsa still fell less often, while the two methods earned nearly the same average return.

The return breakdown counts the ordinary step cost once on every move. Because a fall replaces the usual −1 reward with −100, it adds 99 units of cost on the textbook grid. Q-learning averaged 33.47 extra units of fall cost per episode, compared with 4.72 for Sarsa. The [reduced penalty breakdown](learning_curves_penalty_10_return_breakdown.png) uses 9 extra units per fall instead.

The path maps replay two policies trained with the same seed and settings as each other. This additional pair illustrates route choices. The aggregate results use the independent runs described above. The replay turns exploration off and uses a fixed tie order. On the textbook grid, Q-learning took 13 moves adjacent to the cliff, while Sarsa took 17 moves with more clearance. Both reached the goal without falling in the replay. The [reduced penalty path maps](learning_curves_penalty_10_greedy_paths.png) show the same comparison for that condition.
