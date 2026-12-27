# Final Development Report

## Autonomous Delivery Vehicle Using A* Path Planning and Deep Reinforcement Learning

**Status:** Software implementation and verification complete across Phases 1–12. The rule-based baseline completes deliveries on the tested map. TD3 integration, gradient updates and model persistence are verified. The subsequent demonstration-assisted training achieved 20/20 deliveries on the fixed evaluation map.

## Delivery scope

An original 20 x 14 map, one delivery destination, static obstacles, seeded starts, a forward-only vehicle, A* global planning, continuous local control, TD3 training, rule-based baseline, Pygame visualization and seeded performance evaluation. The system is an educational simulator.

## Implementation and files

| Phase | Main deliverables | Verification |
|---|---|---|
| 1 | Project structure, requirements, `.gitignore`, `configs/default.yaml` | Python 3.12.6, pip, virtual environment, imports and dependency check passed |
| 2 | `src/map.py`, `src/astar.py` | Valid, optimal, blocked and unreachable path checks; default route 20 grid moves |
| 3 | `src/config.py`, `src/vehicle.py` | Acceleration, braking, steering, bounds, numerical stability |
| 4 | `src/environment.py` | Gymnasium reset/step, observations, actions, termination and seeded reset |
| 5 | `src/rewards.py` | Individual rewards, penalties, and standing-still behavior |
| 6 | `src/baseline.py` | 20/20 successful seeded episodes and seed 42 success in 205 steps |
| 7 | `src/td3_agent.py` | TD3 initialization, interaction, save/load and headless operation |
| 8 | `src/train.py` | 220-step smoke run, checkpoint creation, final/best saves and logs |
| 9 | `src/evaluate.py` | Paired 20-episode evaluations saved in JSON and CSV |
| 10 | `src/rendering.py`, `src/watch.py` | Windows Pygame display, manual control tests, baseline and TD3 replays |
| 11 | All test modules and corrected final checkpoint/evaluation handling | 40 passing tests, Gymnasium checker, 1,200-step training smoke run, model reload and evaluation |
| 12 | `README.md`, `DEVELOPMENT_REPORT.md` | Complete usage guide, architecture, measured metrics and limitations |

## Main components

| Class or function | Responsibility |
|---|---|
| `DeliveryMap` | Validated grid, obstacle and boundary geometry, coordinate conversion |
| `find_path`, `path_to_waypoints` | A* search and world-coordinate waypoints |
| `PhysicsConfig`, `VehicleConfig` | Validated vehicle parameters and time step |
| `Vehicle` | Fixed-step steering, acceleration, braking and position |
| `DeliveryEnv` | Gymnasium interface, seeded scenarios, sensors, rewards and terminal reasons |
| `RewardWeights`, `RewardInputs`, `calculate_reward` | Configurable reward components and total |
| `baseline_action` | Conventional waypoint following and speed control |
| `create_td3` | Builds Stable-Baselines3 TD3 with continuous action noise |
| `TrainingLogger`, `train` | Headless learning, checkpoints, periodic evaluation and run metadata |
| `evaluate_controller`, `compare`, `summarize` | Paired episode evaluation and performance statistics |
| `DeliveryRenderer`, `WatchSession` | Pygame display and interactive controls |

## Architecture overview

A* operates on the road grid to provide global waypoints. The rule-based policy, TD3 actor or manual keyboard input supplies steering and throttle to `DeliveryEnv`. The environment updates `Vehicle`, checks collision and delivery conditions against `DeliveryMap`, calculates rewards and returns local observations. The renderer and logging modules consume these results. See the Mermaid architecture diagram in the README.

## Verification results

The final full test run in Phase 11 recorded 40 passes, zero failures. The eight test modules cover map/A*, baseline, environment, evaluation, rewards, TD3 integration, vehicle, and visualization controls. Gymnasium's checker passed. Its warning concerned alternative render modes on an environment without a registered spec; Pygame rendering was verified separately using the Windows driver, and keyboard controls were tested with the automated display driver.

The initial Phase 11 run discovered that the last periodic checkpoint and evaluation preceded the final gradient update. This was corrected so final checkpoint and final evaluation occur after `learn()` completes. The rerun verified equal update counts and deterministic actions for the final model and final checkpoint.

## Training and model persistence

| Item | Measured result |
|---|---|
| Smoke run | 1,200 environment steps |
| TD3 gradient updates | 200 |
| Completed training episodes | 4 |
| Checkpoints | 600 and 1,200 steps |
| Final, best and checkpoint files | All loaded and produced valid actions |
| Final periodic evaluation | 0/4 deliveries; 4 stagnation outcomes |
| Best model | 600-step checkpoint, selected earlier on tied success and mean reward |

The run was headless. The 600-step selected best model has zero gradient updates because learning begins after step 1,000. This makes the final 1,200-step model the appropriate smoke-trained policy for the reported comparison.

## Historical smoke-test performance comparison

The comparison used the final saved model and identical seeded initial conditions for both controllers (seeds 10000–10019).

| Metric | Baseline | TD3 final smoke model |
|---|---:|---:|
| Episodes | 20 | 20 |
| Delivery success | 100% | 0% |
| Collision | 0% | 0% |
| Off-road | 0% | 0% |
| Stagnation | 0% | 100% |
| Timeout | 0% | 0% |
| Average steps | 198.05 | 180.00 |
| Average reward | 148.77 | -34.90 |

The baseline reliably navigates the tested map. The TD3 smoke-trained policy did not complete a delivery during these trials. The smoke test verified the software and actual gradient updates, while successful learned autonomous delivery remains unverified. Only three possible start cells and a single fixed map were used, so these figures do not establish performance on unseen maps.

## Reproduction and evidence

Primary local artifacts:

- `results/phase11_verified/logs/summary.json`
- `results/phase11_verified/logs/training/episodes.csv`
- `results/phase11_verified/logs/evaluation/evaluations.jsonl`
- `results/phase11_verified/models/final_model.zip`
- `results/phase11_verified/models/best_model/model.zip`
- `results/phase11_verified/comparison.json`
- `results/phase10_baseline_preview.png`

Run these from the Windows project folder after installing dependencies:

```powershell
cd D:\autonomous_delivery_vehicle
.venv\Scripts\python.exe -m pytest tests/ -v
.venv\Scripts\python.exe -m src.watch --mode manual
.venv\Scripts\python.exe -m src.watch --mode baseline
.venv\Scripts\python.exe -m src.train --timesteps 100000 --seed 42 --output results\experiment1
.venv\Scripts\python.exe -m src.watch --mode td3 --model results\experiment1\models\best_model\model.zip
.venv\Scripts\python.exe -m src.evaluate --model results\experiment1\models\best_model\model.zip --episodes 20 --seed 10000 --output results\experiment1\comparison.json
```

The README provides installation steps, a shorter reproducible smoke test, a checker command, training logs, and keyboard controls. Generated outputs are local and excluded by `.gitignore`.

## Remaining research and extensions

A sustained TD3 training experiment with reward diagnostics, multiple training seeds and fixed validation scenarios is needed to measure learning. Further improvements include multiple deliveries, randomized maps, imitation learning, SAC comparison, moving obstacles, pedestrian simulation, speed zones, and more advanced vehicle physics. The current simulator does not validate real-world driving safety.


## Post-development training and publication

The original smoke test was followed by two demonstration-assisted TD3 experiments. Each used 35 successful baseline demonstration drives (7,013 transitions), 100 supervised imitation epochs and 6,000 reinforcement-learning environment steps. The first fine-tuning experiment lost previously acquired behavior and scored 0% on periodic validation. The successful experiment used a lower actor update frequency and continued supervised imitation during TD3 fine-tuning. It achieved 100% validation success at all six checkpoints and completed 6,000 gradient updates.

The selected checkpoint at 1,000 steps had completed 999 gradient updates when evaluated. It was chosen by success rate and then mean reward on the 12 fixed validation seeds. Both it and the final 6,000-step checkpoint achieved 100% on the separate 20 evaluation seeds, with no collisions, off-road events, stagnation or timeouts. Selected-checkpoint mean episode length was 187.75 steps, compared with 198.05 for the baseline and 203.90 for the final checkpoint. The selected checkpoint's mean reward was 149.00 versus 148.77 for the baseline. This comparison only covers the original map with three possible starts. Independent generalization and a pure TD3-only training success are still unverified.

Both trained models and full evaluation evidence are included in `artifacts/`. The selected model was also replayed using Pygame on seed 42 and delivered successfully in 193 steps. All 40 existing project tests passed after the training script was added. The complete reproduction command is in the README.
