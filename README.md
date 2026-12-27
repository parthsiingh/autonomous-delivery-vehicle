# Autonomous Delivery Vehicle Using A* Path Planning and Deep Reinforcement Learning

A student-oriented Python project that simulates a ground delivery vehicle driving through an original 2D city map. A* determines the route, while a rule-based controller or a TD3 neural network controls steering and acceleration. Pygame provides an interactive demonstration, and Gymnasium provides the common training and evaluation environment.

## Problem and objectives

Last-mile delivery involves reaching a destination while navigating roads and avoiding obstacles. This project isolates local vehicle control in a controlled simulation. The objectives are to calculate a shortest grid route, simulate forward-only motion, learn continuous local actions with TD3, and compare the learned policy against a conventional controller using identical scenarios. Delivery requires stopping in the destination zone.

The software has been implemented and verified. The demonstration-assisted TD3 checkpoint completed 20/20 evaluation deliveries with no collisions, off-road events, stagnation, or timeouts. It averaged 187.75 steps versus 198.05 for the baseline on the same seeded map scenarios.

## Technology stack

Python 3.11+, Pygame, Gymnasium, Stable-Baselines3 (TD3), PyTorch, NumPy, PyYAML, pytest, TensorBoard, and Matplotlib (available for optional analysis). CPU training is supported and the project requires no assets, API keys, or external services.

## Architecture

```mermaid
flowchart TD
    C[Configuration YAML] --> M[Delivery map]
    C --> V[Vehicle physics]
    C --> R[Reward function]
    M --> A[A* global planner]
    A --> E[Gymnasium DeliveryEnv]
    V <--> E
    E --> R
    R --> E
    E --> O[13-value local observation]
    O --> B[Rule-based controller]
    O --> T[TD3 policy]
    K[Manual keyboard controls] --> U[Steering and throttle]
    B --> U
    T --> U
    U --> E
    E --> P[Pygame dashboard]
    E --> L[Training and evaluation logs]
    T --> S[Saved models and checkpoints]
```

A* calculates the global path at reset. The active controller chooses local actions, the environment updates vehicle state and reward, and the process repeats until the episode ends. The same environment and success criteria apply to every controller.

## Project structure

```text
autonomous_delivery_vehicle/
  README.md
  DEVELOPMENT_REPORT.md
  requirements.txt
  .gitignore
  configs/default.yaml
  src/
    __init__.py       Python package
    init.py           Setup compatibility file
    config.py         Physics configuration
    map.py            Road grid and collision checks
    astar.py          Shortest path and waypoints
    vehicle.py        Vehicle movement
    environment.py    Gymnasium environment
    rewards.py        Reward calculation
    baseline.py       Rule-based controller
    td3_agent.py      TD3 factory
    train.py          Headless training
    evaluate.py       Fair comparison and export
    rendering.py     Pygame drawing
    watch.py          Interactive playback
  tests/              Eight test modules
  models/             Default model output
  logs/               Default training output
  results/            Local evaluation reports and experiment runs
  artifacts/          Published model checkpoints and measured results
```

## Installation

Set up Python 3.11 or newer, then open a shell inside the repository. On Windows PowerShell:

```powershell
cd D:\autonomous_delivery_vehicle
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip check
.venv\Scripts\python.exe -c "import pygame, gymnasium, stable_baselines3, torch, numpy, yaml; print('Imports OK')"
```

On Linux or macOS, from the project directory:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
```

For the remaining commands, use `.venv\Scripts\python.exe` on Windows and `.venv/bin/python` on Linux/macOS in place of `python`, or activate the environment with `.venv\Scripts\Activate.ps1` (PowerShell) or `source .venv/bin/activate` (Linux/macOS). The following commands assume an activated environment and project directory.

## Play and watch

```bash
python -m src.watch --mode manual --seed 42
python -m src.watch --mode baseline --seed 42
python -m src.baseline --seed 42
python -m src.watch --mode td3 --model artifacts/td3_best.zip --seed 42
```

The last command uses the included demonstration-assisted TD3 checkpoint. The dashboard shows the road grid, obstacles, route, next waypoint, destination, vehicle, heading, speed, step count, reward and episode result.

| Key | Control |
|---|---|
| W / Up | Accelerate |
| S / Down | Brake |
| A / Left | Steer left |
| D / Right | Steer right |
| Space | Apply maximum braking |
| P | Pause/resume |
| R | Restart same seeded episode |
| Esc | Quit |

## Map and A* path planning

The map is an original 20 x 14 grid. `.` denotes road, `#` denotes boundary and `X` denotes obstacle. Grid coordinates use `(column, row)` and world waypoints use `(column + 0.5, row + 0.5)`. Three reachable starts are sampled from `(3, 3)`, `(3, 4)` and `(4, 3)`. The destination is `(16, 10)`.

A* uses a priority queue, accumulated unit movement cost `g`, Manhattan heuristic `h = |dx| + |dy|`, closed set and parent links. It expands the lowest `g+h` and reconstructs the route when it reaches the goal. With four-directional unit-cost moves, Manhattan distance never overestimates the shortest path and changes by at most one each move. Therefore the heuristic is admissible and consistent. Blocked or unreachable targets return an empty route. The start and goal of the default map are 20 grid steps apart.

```bash
python -c "from src.map import DEFAULT_MAP; from src.astar import find_path; print(DEFAULT_MAP.render_ascii(find_path(DEFAULT_MAP)))"
```

## Physics and Gymnasium environment

The vehicle stores position, heading and speed. Every step lasts 0.1 simulation seconds. The simplified bicycle model uses `yaw_rate = speed / wheelbase * tan(steering_angle)`. Throttle changes speed according to acceleration or braking, damping reduces speed during coasting, and the speed is bounded from 0 to 3 world units/second. Reverse driving is disabled. Circular collision geometry is checked against obstacle and boundary cells.

Gymnasium `reset(seed=...)` selects a reachable start and computes its route. `step(action)` returns an observation, reward, termination flag, truncation flag and information dictionary. The `ansi` render mode supports a terminal map. Pygame watch mode renders the environment separately and headless training uses no graphical window.

### Observation space

13 float32 inputs in `[-1, 1]`:

| Indices | Feature | Scaling |
|---|---|---|
| 0 | Speed | / maximum speed |
| 1–2 | Heading error to waypoint | sine and cosine |
| 3 | Distance to waypoint | / 5, capped at 1 |
| 4 | Distance to destination | / map diagonal |
| 5–6 | Destination x/y offsets | / map width and height |
| 7–9 | Left-forward, forward, right-forward obstacle rays | / 3 |
| 10–12 | Matching road-boundary rays | / 3 |

A ray of 1 represents no detection within three world units. TD3 receives current waypoint information and does not receive the full planned route.

### Action space

Continuous `Box(-1, 1, shape=(2,), dtype=float32)` with steering and throttle. Steering -1 turns left and +1 right. Throttle -1 brakes, 0 coasts and +1 accelerates. Inputs are clipped to the action range.

### Episode ends

Success requires the vehicle within 0.5 world units of the destination and speed at most 0.2. Collision, off-road movement, success and stagnation produce `terminated=True`. The 1,000-step limit produces `truncated=True`. Stagnation occurs after 180 steps without sufficient new route progress. `info` exposes the terminal reason, waypoint index and reward components.

## Reward engineering

| Component | Initial weight | Meaning |
|---|---:|---|
| Route progress | +3.0 | Signed decrease in estimated route distance, clipped before weighting |
| Successful delivery | +100.0 | Stop within delivery zone |
| Collision | -100.0 | Contact with static obstacle |
| Off-road | -100.0 | Contact with road boundary |
| Time | -0.01 | Applied every step |
| Stagnation | -30.0 | Failure to make sufficient progress |
| Obstacle proximity | -0.04 | Scaled by sensor clearance |
| Excess speed near destination | -0.2 | Scaled by excess speed |

The route progress signal uses remaining distance through the current waypoint and remaining route cells. Standing still gives no positive progress reward. Configure weights and simulator parameters in `configs/default.yaml`. Reward components can be inspected independently in each step's `info`.

## Controllers

The rule-based controller steers toward the A* waypoint and uses a short lookahead near turns. It targets lower speed when heading error is large, forward clearance is short or the delivery zone is close. It brakes near the goal and uses the same physics, reward and termination rules as TD3.

TD3 (Twin Delayed Deep Deterministic Policy Gradient) learns continuous actions through experience. The actor network proposes steering and throttle. Two critic networks estimate action values, reducing overestimation by using the lower target value. Target networks change slowly using soft updates. A replay buffer stores past transitions for reuse, Gaussian exploration noise varies actions during training, the actor updates less frequently than critics, and clipped target action noise helps smooth value estimates. The implementation uses Stable-Baselines3 MLP policy and CPU.

| TD3 setting | Default |
|---|---:|
| Shared learning rate | 0.001 |
| Replay buffer | 100,000 |
| Batch size | 128 |
| Learning starts | 1,000 steps |
| Discount gamma | 0.99 |
| Soft update tau | 0.005 |
| Policy delay | 2 |
| Target policy noise / clip | 0.2 / 0.5 |
| Exploration noise standard deviation | 0.1 |

## Headless training and evaluation

Run a software smoke test that crosses the learning-start threshold:

```bash
python -m src.train --timesteps 1200 --seed 42 --output results/my_smoke --checkpoint-frequency 600 --evaluation-frequency 600 --evaluation-episodes 4
```

For a longer experiment:

```bash
python -m src.train --timesteps 100000 --seed 42 --output results/experiment1 --checkpoint-frequency 10000 --evaluation-frequency 10000 --evaluation-episodes 20
python -m src.watch --mode td3 --model results/experiment1/models/best_model/model.zip
python -m src.evaluate --model results/experiment1/models/best_model/model.zip --episodes 20 --seed 10000 --output results/experiment1/comparison.json
python -m tensorboard.main --logdir results/experiment1/logs/training/tensorboard
```

Use a different output folder for each experiment. Default periodic evaluation seeds begin at 20,000. Final comparison seeds begin at 10,000. The best model is selected by delivery success rate, then mean reward. A final evaluation occurs after the final update. Training can take time depending on hardware; a successful learned policy is not guaranteed.

Each run saves final and best model archives, periodic checkpoints, `logs/training/episodes.csv`, TensorBoard logs, `logs/evaluation/evaluations.jsonl`, `logs/run_config.json`, `logs/config_snapshot.yaml` and `logs/summary.json`. The final comparison command validates identical seeded scenarios and stores rates and individual episode records in JSON. Use `.csv` for per-episode CSV output. Omit `--model` for baseline-only evaluation.

## Historical smoke-test performance

Phase 11 final TD3 model trained for 1,200 timesteps (200 gradient updates). Both controllers ran on the same 20 seeds (10,000–10,019).

| Metric | Rule-based baseline | TD3 smoke model |
|---|---:|---:|
| Episodes | 20 | 20 |
| Delivery success | 100% | 0% |
| Collision | 0% | 0% |
| Off-road | 0% | 0% |
| Stagnation | 0% | 100% |
| Timeout | 0% | 0% |
| Mean steps | 198.05 | 180.00 |
| Mean reward | 148.77 | -34.90 |

The TD3 model remained stagnant during evaluation. These measurements demonstrate the training and evaluation pipeline and highlight the need for a sustained training experiment. Local results are in `results/phase11_verified/comparison.json` and `results/phase11_verified/logs/summary.json`. Generated models, logs and results are ignored by Git and must be generated after a fresh checkout.

## Verification

```bash
python -m pytest tests/ -v
python -c "from gymnasium.utils.env_checker import check_env; from src.environment import DeliveryEnv; check_env(DeliveryEnv()); print('Gymnasium checker passed')"
```

All 40 unit and integration tests passed on Windows with Python 3.12.6. The Gymnasium checker passed with a warning about alternative render modes for an environment without a registered spec. Pygame's Windows display and the three watch modes were checked separately. The final, best and two checkpoint models were loaded successfully, and the final model's deterministic action matched its final checkpoint. See [DEVELOPMENT_REPORT.md](DEVELOPMENT_REPORT.md) for the full delivery report.

## Troubleshooting

- If imports fail, use the Python executable from `.venv` and run `python -m pip check`.
- If a model is missing, run training and supply the generated model path.
- If Pygame cannot open a window, run watch mode on a desktop session. Training and evaluation can run headlessly.
- If TD3 repeatedly stagnates, inspect the reward and episode logs, compare against the working baseline, and diagnose one change at a time before extending training.

## Limitations and future work

The simulator uses one static map, three possible starts, one destination per episode, simple vehicle dynamics and idealized sensors. It cannot establish safety or generalization to real roads. The final comparison used one training seed and three possible starts. The successful demonstration-assisted policy has been validated on this fixed map only.

Future work includes multiple delivery destinations, randomly generated maps, demonstration replay-buffer seeding (imitation learning), SAC comparison, moving obstacles, pedestrian simulation, speed zones and more advanced vehicle physics. Experiments with multiple training seeds and held-out maps would provide stronger evidence of generalization.

## Demonstration-assisted TD3 training and final performance

The initial 1,200-step smoke model had 0% delivery success. To improve it, `src/train_demonstrations.py` generates successful, slightly perturbed trajectories from the rule-based controller, seeds the TD3 replay buffer, and trains the actor against the controller's actions. This is behavior cloning plus replay seeding. During reinforcement learning, the actor receives ordinary TD3 updates and interleaved supervised imitation updates every 10 environment steps. The TD3 actor is updated every 10 critic updates in this experiment.

The run collected 7,013 transitions from 35 successful demonstrations, used 100 imitation epochs, then ran 6,000 environment steps with 6,000 TD3 gradient updates. The warm-start policy succeeded in 12/12 validation episodes. An initial experiment without continued imitation lost that skill (0% success during subsequent validation). The revised experiment retained 100% delivery success at each of the six validation checkpoints. This is a hybrid demonstration-assisted learning result; the baseline generated the training examples and contributes to the result.

Reproduce the training and evaluate a saved checkpoint:

```bash
python -m src.train_demonstrations --output results/trained_td3 --seed 42 --demonstrations 35 --epochs 100 --timesteps 6000
python -m src.evaluate --model results/trained_td3/best_model.zip --episodes 20 --seed 10000 --output results/trained_td3/comparison.json
```

The selected checkpoint was chosen on validation seeds 20,000–20,011 at 1,000 environment steps (999 completed TD3 gradient updates at that evaluation). Final comparison uses separate seeds 10,000–10,019. The final 6,000-step model also completed 20/20 evaluation deliveries.

| Metric | Baseline | TD3 + demonstrations (selected) | TD3 + demonstrations (final) |
|---|---:|---:|---:|
| Delivery success | 100% | 100% | 100% |
| Collision | 0% | 0% | 0% |
| Off-road | 0% | 0% | 0% |
| Stagnation | 0% | 0% | 0% |
| Timeout | 0% | 0% | 0% |
| Average steps | 198.05 | 187.75 | 203.90 |
| Average reward | 148.77 | 149.00 | 148.25 |

The selected model used 5.2% fewer steps on average than the baseline, on these fixed-map scenarios. The published artifacts include the [selected model](artifacts/td3_best.zip), [final model](artifacts/td3_final.zip), [comparison JSON](artifacts/comparison.json), [episode CSV](artifacts/comparison.csv), [final-model comparison](artifacts/final_comparison.json), and [training history](artifacts/training_summary.json). The [unanchored trial](artifacts/unanchored_training_summary.json) records the unsuccessful first fine-tuning experiment.

![Successful TD3 delivery replay](artifacts/td3_replay.png)

Replay the included model without retraining:

```bash
python -m src.watch --mode td3 --model artifacts/td3_best.zip --seed 42
python -m src.evaluate --model artifacts/td3_best.zip --episodes 20 --seed 10000 --output results/reproduced_comparison.json
```
