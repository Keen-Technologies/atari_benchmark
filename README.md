# Atari Benchmark

The Atari Benchmark is a standardized framework for evaluating reinforcement learning agents on Atari games, with an emphasis on comparability,
reproducibility, and reliability.

**Paper:** [GMAtari: An Atari Benchmark With Standardized Interface and Evaluation](https://arxiv.org/abs/2612.29626)

---

## Motivation

Atari results are often produced using training and analysis code that varies between implementations. Differences in environment handling, timing,
logging, and scoring can make results difficult to compare.

This benchmark defines those experiment-level behaviors in one shared harness. The benchmark owns the environment, training loop, logging, and scoring,
while agents are treated as interchangeable components. The benchmark protocol is intended to remain stable across agents, researchers, and experiments.

---

## Quick Start

Build and start the default benchmark container:

```bash
./docker_build.sh
./docker_run.sh
```

Inside the container, run a short smoke test with the bundled scratch agent:

```bash
python atari_run.py agent_scratch \
    --instances 1 \
    --cycle_frames 10000 \
    --experiment scratch_test
```

Analyze the result and generate learning-curve data:

```bash
python atari_analyze.py atari_results/scratch_test --save_rolling
```

Plot the learning curve:

```bash
python atari_plot.py atari_results/scratch_test/rolling_400k.npy
```

This runs a single game for 10,000 emulator frames and is intended only to verify that the agent, benchmark harness, analysis, and plotting pipeline are working.

To run the standard benchmark configuration, omit `--instances` and `--cycle_frames`:

```bash
python atari_run.py agent_scratch
```

The standard configuration runs all 32 benchmark games for 400k frames each.

Agents with additional dependencies may provide their own Dockerfile. For example, see [`dopamine_wrapper/README.md`](dopamine_wrapper/README.md) for running the bundled Dopamine agents.

---

## Benchmark Purpose

The benchmark supports two purposes.
The primary purpose is to evaluate the performance of reinforcement learning algorithms in an experience-limited regime, for example what can be learned within hours (or a working day) from a single stream of real-world experience.
This purpose is similar to previous Atari benchmarks.
The secondary purpose is to evaluate reinforcement learning algorithms when the stream of experience has a changing distribution, which is operationalized here by switching between Atari games.
This purpose is aligned with research topics in continual reinforcement learning, including forgetting, network plasticity, generalization, and knowledge transfer.


---

## Benchmark Interfaces to the Environment and the Agent


In this benchmark:
- The **benchmark owns the environment and the interaction loop betweeen the environment and the agent**
- Agents are **called by the benchmark**
- Agents do not control the benchmark, only respond to it

This separation is intentional. It ensures that changes in agent implementation do not silently change
evaluation protocols.

---

### Minimal Dependencies
The benchmark harness itself depends only on:
- **Arcade Learning Environment (ALE)**
- **NumPy**

The harness keeps its dependency surface small so that benchmark behavior does not depend on a particular machine-learning framework.
Agents are free to depend on any frameworks they require.

---

### Single Stream of Experience
Agents interact with a **single stream of experience**.
- No parallel environments
- No vectorized rollouts

The benchmark requires a single, sequential stream of interaction. Agents evaluated under the benchmark protocol must not use parallel environments 
or vectorized rollouts to collect additional environment experience. This keeps experience comparable across agents, so performance gains reflect 
learning from the same sequential stream rather than increased experience throughput.

---

### Always Learning
Canonical benchmark scoring uses learning interaction only, so **no separate policy evaluation phase** contributes to the benchmark metrics.
- The agent is always learning
- Performance is measured during learning

Benchmark scores are computed from learning interaction only. Optional evaluation episodes are compatibility features and do not contribute to the
benchmark score.

For compatibility with external work that reports results using dedicated evaluation runs, the harness may optionally invoke the agent with eval_mode=True. In this mode the agent should perform inference only (no learning). These episodes are not used by the benchmark metrics and are provided solely to reproduce evaluation procedures used in other implementations.

---

### Reward Metric
The primary metric is the **reward per minute over the final 400k training frames** for that game.

The benchmark defines the per-game score as reward per minute over the final 400k training frames. This ensures that fixed frame budgets and partial episodes are
included consistently rather than discarded because an episode did not complete before the budget ended.

---

### Aggregation Across Games
The canonical benchmark emphasizes coverage across the full game set and aggregates per-game reward-per-minute scores using a geometric mean. 
When multiple seeds are present, the benchmark score is the geometric mean of the per-seed geometric means.
Per-game reward-per-minute scores below 1 are floored at 1 before geometric-mean aggregation.

For benchmark scores to be comparable:
- The **exact same game set** must be used
- The same scoring and aggregation rules must be used
- Differences in training budget, action handling, or other protocol settings must be reported

---

### Episode End Conditions
Some Atari games can run indefinitely. The benchmark therefore supports forced truncation and reset.

Episode termination is ignored by the benchmark metric of reward per minute. The benchmark still makes this signal available for the learning agent. A learning agent can ignore this boundary.

The benchmark reports interaction boundaries due to:
- Loss of Life
- Game Over
- Scheduled game switch or max-frames-without-reward reset
Loss of life does not call the ALE's reset method. Game over and forced-reset boundaries do.

Forced resets can produce partial episodes. Reward-per-minute scoring includes those frames under the same rule as all other training interaction.

Termination information should not be used to introduce benchmark-specific behavior that is not part of the agent being evaluated.

---

### Frame Budget Awareness
The harness provides the total training-frame budget for compatibility with agents that require it. Agents should not introduce benchmark-specific
frame schedules solely because the budget is available; frame-dependent schedules should reflect the agent or source implementation being evaluated.

---

### Environment Settings
- The full ALE legal action set for the game is used by default
- Sticky actions are enabled by default
- Observations are 160×210 RGB at 60 FPS
- Frame skipping is not imposed by the benchmark
  - Agents may implement frame skipping internally if desired

---

### Sticky Action Semantics

The benchmark does **not** use ALE's internal sticky-action implementation. ALE's `repeat_action_probability` is set to `0`, and sticky actions are applied
explicitly by the benchmark at the 60 Hz emulator-frame level.

On each frame:
- The agent provides its requested action.
- With probability `--sticky`, the benchmark repeats the previously executed action.
- Otherwise, the requested action is executed.
- The executed action is recorded in `atari_frames.i32`.

Sticky-action randomness is owned by the benchmark rather than the agent. This keeps action execution visible to the benchmark and replay logs and separates
environment stochasticity from agent-owned random number generators.

The default sticky probability is `0.25`. Because this implementation differs from using ALE's internal sticky-action setting, comparisons with results that
use a different sticky-action implementation should report that protocol difference explicitly.

---

### Game Cycles

The secondary purpose of the benchmark is to evaluate reinforcement learning algorithms under changing distributions, which is achieved by switching between games.

Agents can be trained across **cycles of games**, playing different games sequentially with:
- No explicit signal that the game has changed
- No reset of learned agent state between games

By default, instances cycle through the full benchmark game list. Named game cycles may define a smaller or specialized ordered set of games for targeted experiments.

This allows study of:
- Continued plasticity
- Transfer learning
- Cross-game generalization
- Interference and catastrophic forgetting

---

## Game Set

The benchmark uses a fixed set of 32 Atari games derived from commonly used Atari evaluation sets:

- Start with the 26 Atari-100k games
- Remove:
  - **Boxing**, **Pong**, **Private Eye** (negative scores incompatible with geometric-mean aggregation)
  - **Freeway** (often no reward within 100k steps for random agents)
  - **Frostbite** (high variance)
- Add:
  - **Name This Game**, **Phoenix**, **Bowling**, **Yars Revenge**
  - **Berzerk**, **Centipede**, **Defender**
  - **Space Invaders**, **Beam Rider**
  - **Time Pilot**, **Robotank**

This fixed game set defines the benchmark aggregation set. Benchmark scores are only comparable when the same game set is used.

---

### Why 32 Games

The 32-game set is intended to provide:
- Coverage across a diverse set of Atari dynamics
- Enough games for aggregation to reflect performance across the benchmark rather than a small number of titles
- A bounded compute requirement for a complete benchmark run

The 32-game set is chosen for the benchmark's fast-learning objective. Games are selected to provide useful reward feedback within a 400k-frame horizon, support positive-score geometric aggregation, and avoid dynamics dominated by hard exploration or effectively indefinite play. The resulting set provides broad coverage while keeping a complete benchmark run computationally practical. Thirty-two is also a practical choice because it divides evenly across common 4- and 8-GPU nodes, enabling efficient balanced runs.

---

## Benchmark Protocol

The Atari Benchmark uses a fixed protocol in which **many games contribute to a single score**.

At a high level:
- The benchmark harness is run **N times**, where each run is an **instance**
- Each instance plays **one game at a time**
- Aggregate results are computed **across all instances**
- The final benchmark score is the **geometric mean** of per-game scores

A benchmark run therefore consists of **many instances contributing to one experiment directory**, which is analyzed as a whole.

---

### Instances and Game Assignment

An **instance** is one execution of the benchmark harness (`atari_bench.py`) with a fixed seed and output directory.

Each instance:
- Is assigned an `instance_id` (a non-negative integer)
- Writes results to:
  atari_results/<experiment_name>/<instance_id>/
- In the default configuration, selects its game index as:
  game_index = instance_id % len(game_list)

This ensures that:
- Each game appears at least once when the number of instances ≥ number of games
- Increasing the number of instances adds coverage rather than repeatedly sampling a single game

---

### Recommended Number of Instances

The benchmark does not enforce a minimum number of instances, but interpretability improves once enough games contribute.

Guidelines:
- **< 32 instances:** partial coverage (debugging, early experiments)
- **32 instances:** canonical minimal benchmark run
- **Multiples of 32:** additional seeds per game, in the default configuration, while preserving balance

Running a number of instances that is a **multiple of 8** is recommended for practical reasons:
- Many GPU nodes expose 8 GPUs
- One instance per GPU maps cleanly to hardware
- Avoids uneven scheduling and idle resources

This is an efficiency guideline, not a conceptual requirement.

---

### Single-Game Runs vs Benchmark Runs

Running a single game is supported, but it is **not the benchmark**.

Single-game runs are intended for:

- Agent debugging
- Ablation studies
- Sanity checks

They should not be compared directly to benchmark scores, because:

- Only one game contributes
- Geometric aggregation across the benchmark game set is no longer meaningful

Benchmark scores are only meaningful when **many games contribute to the same experiment**.

---

### Multi-Cycle Training

In multi-cycle mode:

- Each instance plays a sequence of games
- Games switch after `cycle_frames`
- No explicit game-change signal is given
- No reset of learned agent state between games
- By default, games are selected from the full benchmark game list
- `--cycle_games` may select an ordered list of games to cycle through instead

In the default multi-cycle configuration, selects its game index as:

    game_index = (cycle + instance_id) % len(active_games)

where `active_games` is either the full benchmark game list or the ordered list of games.

Across multiple instances, `instance_id` offsets the starting position so instances are distributed across the active game cycle.


---

## Agent Interface

The agent interface is intentionally minimal and stable.

Agents must implement the following interface and should not depend on ALE directly.
(Agents with large dependencies are typically wrapped to conform to this interface.)

Use `atari_bench.BenchmarkAgent` as the canonical interface:

```python
from atari_bench import BenchmarkAgent

class Agent(BenchmarkAgent):
    def __init__(self, directory: str, seed: int, num_actions: int, total_frames: int, **kwargs):
        ...

    def frame(self, observation_rgb8, reward: float, end_of_episode: int,  *, eval_mode: bool = False, **kwargs) -> int:
        ...

    def save_model(self, filename: str) -> None:
        ...
```

The constructor receives:
- `directory`: working directory for this benchmark instance.
- `seed`: benchmark-provided seed for this agent instance. Agents should use it to seed all agent-owned random number generators.
- `num_actions`: size of the benchmark-provided action set. The action space is established from the first loaded game and remains fixed for the lifetime of a multi-game instance, so reduced action sets require compatible action spaces across the games being cycled.
- `total_frames`: complete training budget in 60 Hz ALE emulator frames across all game cycles. Agents that operate at a lower decision rate should derive their own decision/update counts from the source agent's cadence.

`frame()` receives:
- `observation_rgb8`: `uint8` RGB image with shape `[210, 160, 3]`
- `reward`: reward from the ALE step that just completed. In sparse mode, rewards are accumulated by the benchmark and delivered only at a life-loss or episode boundary, otherwise the raw per-frame ALE reward.
- `end_of_episode`:
  - `0`: ongoing
  - `1`: loss of life
  - `2`: game over
  - `3`: forced termination/reset caused by a scheduled game switch or max-frames-without-reward reset
- `eval_mode`: when true, the agent should run inference-only behavior appropriate to the source implementation, with no learning, parameter updates, or replay updates.
- `kwargs`: optional auxiliary information from the harness (agents intended for benchmark comparison should not depend on values supplied through kwargs)

`frame()` returns an action **index** in `[0, num_actions)`.

---

## Programs

The benchmark consists of three core programs:

### atari_bench.py
The benchmark harness.

- Runs a single instance
- Owns the environment and training loop
- Produces raw results for analysis

### atari_run.py
A convenience launcher.

- Launches multiple instances locally
- Assigns instance IDs
- Creates experiment directory structure

### atari_analyze.py
The analysis tool.

- Consumes an experiment directory
- Aggregates results across instances
- Reports per-game metrics and a geometric mean score

The typical workflow is:

1. Run `atari_run.py`
2. Analyze results with `atari_analyze.py`
3. Use the reported geometric mean as the benchmark score

---

## Running the Benchmark

This section describes how to set up a development environment, run benchmark experiments, and use common execution modes. The same benchmark harness and output format are used in all cases.

### Runtime Environment Setup

The benchmark may be run either:
- Inside Docker (recommended for reproducibility), or
- In a local Python environment with the required dependencies installed.

The benchmark itself has minimal dependencies (ALE and NumPy). Agents may depend on additional frameworks.

Two common agent layouts are supported.

#### Single-File Agents (Simple / Lightweight)

Intended for small agents or reference implementations.

Example layout:
```
benchmark/
  Dockerfile
  requirements.txt
  single_file_agent.py
```

The benchmark harness itself depends only on ALE and NumPy. The provided top-level Dockerfile additionally includes the dependencies required by the bundled example agents.

Build and start the container:
```bash
./docker_build.sh
./docker_run.sh
```

---

#### Directory-Based Agents (Larger Codebases)

Intended for agents with substantial dependencies (e.g., PyTorch-based agents, large research codebases).

Example layout:
```
benchmark/
  dir_based_agent/
    agent.py
    Dockerfile
    requirements.txt
```

These agents provide their own Dockerfile and dependency set. In practice, they are often implemented as thin wrappers around an existing agent or training loop.

Build and start the container:
```bash
./docker_build.sh dir_based_agent/Dockerfile my_agent_image
./docker_run.sh my_agent_image
```

In all cases, the agent must be importable in the runtime environment.

All commands below assume the benchmark is being run from within a prepared runtime environment: either a Docker container built as described above, or a local Python environment with the benchmark and agent dependencies installed. `atari_run.py` launches benchmark instances within the current environment, it does not build or enter a container itself.

---

### Running an Experiment

The normal way to run a benchmark experiment is with `atari_run.py`.

#### Standard Benchmark Run

```bash
python atari_run.py my_agent
```

This runs the canonical benchmark configuration:
- full benchmark game list
- 400k frames per game

All games contribute to a single experiment directory and a single benchmark score computed via geometric mean.

#### `atari_run.py` Options

- `agent_module`
  Agent source file. The `.py` extension is optional.

- `--experiment`
  Experiment directory name under `atari_results/`. If omitted, a name of the form `<agent>_<next_index>` is generated.

- `--instances`
  Number of benchmark instances.
  Default: `32`

- `--seeds`
  Number of independent runs per game.

  The total number of benchmark processes is:
  ```text
  instances * seeds
  ```

  `--seeds` does not assign the same numeric RNG seed to each game. Each launched benchmark instance receives a distinct instance ID, and the agent seed is derived as:

  ```text
  agent seed = seed_base + instance_id
  ```

  Under the default 32-game configuration, `--instances 32 --seeds 4` launches 128 instances. Each game is run four times, with a distinct agent seed for every instance.
  Default: `1`

- `--gpus`
  Comma-separated GPU IDs. If omitted, `CUDA_VISIBLE_DEVICES` is used when set, otherwise available GPUs are detected with `nvidia-smi`.

- `--gpu_cooldown`
  Minimum number of seconds to wait after an instance finishes before starting the next instance on the same GPU.
  Default: `5`

- `--copy_code`
  Copy the benchmark harness and agent source into the experiment directory before running.

- `--analyze`
  Run `atari_analyze.py` after all benchmark instances complete successfully.

Arguments not recognized by `atari_run.py` are forwarded to `atari_bench.py`.

#### Agent-Specific Arguments

Arguments not recognized by `atari_bench.py` are forwarded to the agent constructor as scalar `--key value` pairs through `Agent(**kwargs)`.

For example:

```bash
python atari_run.py my_agent --lr 3e-4 --epsilon 0.01
```

This allows agent-specific parameters without modifying the benchmark harness.

---

### Common Experiment Configurations

#### Extended Training Budget

```bash
python atari_run.py my_agent --cycle_frames 2000000
```

Increases the per-game training budget while preserving the same game set and protocol settings other than training duration.

---

#### Transfer Across Games

```bash
python atari_run.py my_agent --cycles 8
```

Runs multiple cycles through the game list, allowing analysis of transfer and continued learning as the agent encounters new games over time.

---

#### Forgetting

An ordered list of games to cycle through can be used to repeatedly train across a targeted set of games:

```bash
python atari_run.py my_agent --cycles 12 --cycle_games space_invaders demon_attack air_raid beam_rider name_this_game phoenix
```

The selected games are played sequentially and repeat when the end of the cycle is reached, making interference and forgetting effects easier to observe.

---

#### Sparse Rewards

```bash
python atari_run.py my_agent --sparse 1 --cycle_frames 10000000
```

Defers all reward delivery until loss of life or end of episode, increasing the difficulty of credit assignment.

---

### Running a Single Instance

For debugging or development, `atari_bench.py` can run one benchmark instance directly. Its positional argument is the importable Python module containing the `Agent` class.

#### Debug Example

```bash
python atari_bench.py my_agent --game ms_pacman
```

Results are written to:

```text
atari_results/debug/0/
```

#### `atari_bench.py` Options

- `module_name`
  Python module containing the `Agent` class to evaluate.

- `--instance_id`
  Benchmark instance index (non-negative integer). Determines the default starting game 
  unless `--game` or `--start_game` is set.
  Default = `0`

- `--instance_dir`
  Working directory for this benchmark instance.
  Must include the instance id as the final path component.
  Default: `atari_results/debug/0`

- `--seed_base`
  Base offset added to the instance seed.
  Default = `0`

- `--game`
  Run a single fixed game. Games outside the benchmark list are allowed, 
  but are not part of the official benchmark.

- `--reduce_action_set {0,1,2}`
  Action-space restriction level:
    - `0`: legal action set (default)
    - `1`: ALE minimal action set
    - `2`: minimal action set with additional game-specific restrictions
  The agent action space is fixed from the first loaded game and is not recomputed when cycling ROMs, 
  so multi-game runs require compatible action sets.

- `--sticky`
  Probability that the benchmark repeats the previously executed action instead of executing the agent's newly requested action.
  Sticky actions are implemented by the benchmark at the 60 Hz frame level rather than through ALE's internal sticky-action setting.
  Default: `0.25`

- `--cycles`
  Number of sequential game cycles to run.
  Default: `1`

- `--cycle_frames`
  Number of 60 FPS frames per game cycle.
  Default: `400_000`

- `--cycle_games`
  Ordered game pool to cycle through instead of the full benchmark game list.

- `--start_game`
  Start every instance at this game instead of rotating the starting game by instance_id.

- `--shuffle_games`
  If set to 1, deterministically shuffle the game pool independently for each instance.
  Default = `0`

- `--sparse`
  If set to 1, defer rewards until loss of life or end of episode.
  Default = `0`

- `--max_frames_without_reward`
  Terminate an episode after this many consecutive frames without reward.
  Default: `18_000`

- `--save_model`
  If set to `1`, call `agent.save_model()` after training.
  Default = `0`

- `--eval_episodes`
  Number of evaluation episodes to run per game after training.
  Default = `0`

Arguments not recognized by `atari_bench.py` must be scalar `--key value` pairs and are forwarded to `Agent(**kwargs)`.

---

## Analyzing Results

After a benchmark completes, results can be analyzed with:

```bash
python atari_analyze.py atari_results/<experiment_name>
```

The analysis reports:
- Average reward per minute per game
- Geometric-mean benchmark score across games, with multiple seeds combined by geometric mean
- Optional comparisons across experiments

By default, scores are computed over the final 400k frames of each game run. This can be changed with:

```bash
--tail_frames N
```

Use `--tail_frames -1` to analyze the full run instead.

Scores are only comparable when the same game set and scoring configuration are used.

### Learning Curves

`atari_analyze.py` can also save rolling geometric-mean results for generating learning curves:

```bash
python atari_analyze.py atari_results/<experiment_name> --save_rolling
```

The default rolling window is 50k frames. It can be changed with:

```bash
--rolling_window N
```

The rolling window is the trailing frame interval used to compute each point in the learning curve. For example, with the default 50k-frame window:

- the first point is reported at frame 50k and covers frames 0–50k;
- the point at frame 100k covers frames 50k–100k;
- the point at frame 400k covers frames 350k–400k.

The curve therefore begins at the rolling-window size and continues through the full experiment.

The rolling results are written to the experiment directory as:

```text
rolling_<window>.npy
```

For example:

```text
rolling_50k.npy
```

The file contains one rolling geometric-mean column per seed, followed by the geometric mean across seeds.

### Plotting Learning Curves

Rolling-result files can be plotted with:

```bash
python atari_plot.py atari_results/<experiment_name>/rolling_50k.npy
```

To compare multiple experiments:

```bash
python atari_plot.py \
    atari_results/experiment_a/rolling_50k.npy \
    atari_results/experiment_b/rolling_50k.npy
```

By default, the plot shows the aggregate geometric mean across seeds for each experiment.

To also show the individual seed curves:

```bash
python atari_plot.py atari_results/<experiment_name>/rolling_50k.npy --show_seeds
```

The plotting utility does not recompute benchmark results, it visualizes the rolling data produced by `atari_analyze.py`.

---

## Results and Artifacts

Each instance produces:
- `atari_states.bin`: serialized ALE full-state snapshots (saved periodically and at episode boundaries)
- `atari_frames.i32`: per-frame data (game index, action, reward, termination flags, next action, CRC)
- `atari_episodes.i32`: per-episode summaries (frame index, score, game index)

These artifacts are sufficient to deterministically replay agent behavior and reconstruct observations.

### Artifact Details

#### `atari_states.bin`

Binary stream of state checkpoints. Each entry consists of:
- `frame_idx`: frame the snapshot corresponds to (**state before action at that frame**)
- `game_index`: index into game list (`-1` if single-game debug run)
- `size`: byte size of the serialized state
- `state_bytes`: pickled ALE state

Snapshots are written:
- every N frames (e.g. 1000)
- at episode termination

These serve as anchor points for replay.

#### `atari_frames.i32`

Shape: Fixed-width records containing five `int32` fields and one `uint32` CRC field.

Fields per frame:
- `game_index`: index into game list (`-1` if single-game debug run)
- `taken_action`: action applied to ALE at that frame
- `reward`: reward returned at that frame
- `end_of_episode`:
  - `0`: normal
  - `1`: life lost
  - `2`: game over
  - `3`: scheduled-switch/max-no-reward
- `agent_action`: next action selected by policy
- `crc32`: checksum of RGB observation after action


#### `atari_episodes.i32`

Flat stream of per-episode records:
- `frame_idx`: frame where episode ended
- `score`: total episode reward
- `game_index`: index into game list (`-1` if single-game debug run)

---

### Artifact Inspection Utility

A utility is provided to convert binary artifacts into human-readable formats:

```bash
python atari_dump.py <artifact_file> [--format txt|csv] [--head N]
```

#### Supported Inputs

- `atari_episodes.i32` - per-episode summaries  
- `atari_frames.i32` - per-frame data  
- `atari_states.bin` - serialized ALE state checkpoints  

---

### Output Behavior

- Output is written to the same directory as the input file by default  
- Output format:
  - `--format txt` - whitespace-delimited text  
  - `--format csv` - CSV with headers  
- `--head N` limits output to the first N records (for quick inspection)  

---

### Examples

Inspect episode summaries:

```bash
python atari_dump.py atari_episodes.i32 --head 20  
```

Convert frames to CSV:

```bash
python atari_dump.py atari_frames.i32 --format csv  
```

Index state checkpoints:

```bash
python atari_dump.py atari_states.bin --format csv
```

This produces:

atari_states.csv  

with fields:
- `frame`  
- `game_index`  
- `blob_size`  
- `file_offset`  

---

### State Extraction

To extract raw ALE states:

```bash
python atari_dump.py atari_states.bin --dump_states  
```

This writes:

state_<frame>.pkl  

alongside the index file.

As state can be large (GB-scale), indexing is recommended over full extraction.
The index file enables efficient random access and debugging of replay alignment.

---

## Video Reconstruction

Replay and video generation are supported via:

```bash
python atari_video.py <instance_dir> [--start_frame N] [--end_frame M]
```

This utility reconstructs observations directly from stored artifacts and encodes them to video (H.264 via ffmpeg).

Supports:
- full runs or arbitrary frame ranges
- deterministic reconstruction from checkpoints
- CRC validation for correctness

Output:
- MP4 video at 60 FPS

---

## Citation

If you use GMAtari in your research, please cite:

```bibtex
@misc{gmatari,
      title={GMAtari: An Atari Benchmark With Standardized Interface and Evaluation},
      author={Shibhansh Dohare and Gloria Kennickell and Rex Asabor and Joseph Modayil and John Carmack},
      year={2026},
      eprint={2612.29626},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2612.29626},
}
```
