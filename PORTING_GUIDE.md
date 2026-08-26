# Porting an Existing Atari Agent to the Benchmark

This guide describes how to adapt an existing Atari agent or agent framework to the benchmark `BenchmarkAgent` interface.

The benchmark provides a common ALE runner so that agents are evaluated under the same environment stepping, action-space, sticky-action, termination, and logging protocol. The porting task is therefore not to recreate the source framework's entire runner. It is to preserve the source agent's learning and action-selection semantics while translating between that framework and the benchmark's interface.

For an existing codebase, the usual approach is a thin wrapper around the source agent.

## BenchmarkAgent interface

The benchmark loads an agent module and expects an `Agent` implementation with the following interface:

```python
from atari_bench import BenchmarkAgent


class Agent(BenchmarkAgent):
    def __init__(
        self,
        directory: str,
        seed: int,
        num_actions: int,
        total_frames: int,
        **kwargs,
    ):
        ...

    def frame(
        self,
        observation_rgb8,
        reward: float,
        end_of_episode: int,
        *,
        eval_mode: bool = False,
        **kwargs,
    ) -> int:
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

## The main difference from a conventional Atari runner

Most Atari frameworks expose a loop at the agent's decision rate. For example, with `frame_skip=4`, one call to `env.step(action)` may internally execute four ALE frames, accumulate reward, pool frames, and return one observation to the agent.

Conceptually, a conventional runner may look like:

```python
obs = env.reset()
agent.reset(obs)

while training:
    action = agent.step()

    next_obs, reward, done, info = env.step(action)

    agent.log_transition(
        observation=next_obs,
        action=action,
        reward=reward,
        terminal=done,
    )

    if done:
        obs = env.reset()
        agent.reset(obs)
    else:
        obs = next_obs
```

Where the runner owns the environment step and normally interacts with the agent once per
agent decision. Atari preprocessing may make a single env.step(action) correspond to
multiple underlying ALE emulator frames.

The benchmark instead owns ALE directly and operates one emulator frame at a time:

```python
current_action = initial_action

for emulator_frame in range(total_frames):
    reward = ale.act(current_action)

    boundary = inspect_boundary_after_step()
    if boundary in (2, 3):
        log_episode()
        ale.reset_game()

    observation = ale.getScreenRGB()

    action_index = agent.frame(
        observation,
        reward,
        boundary,
    )

    current_action = action_set[action_index]
```

The important properties are:

- ALE is stepped by the benchmark once per emulator frame.
- `frame()` is called once per emulator frame.
- `reward` and `end_of_episode` describe the ALE step that just completed.
- For `0` and `1`, `observation_rgb8` is the observation produced by that step.
- For `2` and `3`, `observation_rgb8` is the immediate post-reset observation from which the next action will be selected.
- `frame()` returns an **action index** into the benchmark-provided action set.
- The returned action is used for the next emulator frame.

This changes the cadence at which the agent is exposed to the environment. An agent that
normally acts once every four ALE frames, for example, should not be made to take four times
as many decisions. Its wrapper can return the previous action for the intervening emulator frames,
accumulate rewards and observations as required by the source implementation, and invoke the
agent only when its next decision or transition is due.

This is the central translation a wrapper has to make.

## Benchmark-owned behavior vs. wrapper-owned behavior

The benchmark owns the shared evaluation protocol:

- ALE creation and ROM loading
- emulator stepping
- the benchmark action set
- sticky actions
- game switching and benchmark termination limits
- ALE resets for game-over and forced-reset boundaries
- benchmark result/state logging.

The wrapper owns only the translation between that protocol and the source agent: 
- decision cadence
- reward accumulation
- observation preprocessing
- frame stacking where applicable
- transition/replay semantics
- agent-state reset behavior
- framework-specific calls into the source implementation

The goal is agent correctness under a common harness, rather than reproducing every detail of the source runner.

### Sticky actions

Sticky actions are owned by the benchmark, not by the agent.

The benchmark disables ALE's internal sticky-action handling (`repeat_action_probability = 0`) and applies sticky actions explicitly at the 60 Hz emulator-frame level. 
On each frame, the agent returns a requested action; with probability `--sticky`, the benchmark repeats the previously executed action instead.

Agents should therefore:
- return the action they want to request normally;
- not implement an additional sticky-action mechanism internally;
- not assume that the requested action is always the action executed by ALE.

The benchmark records the action actually executed in the per-frame log.

The default sticky probability is `0.25`.


## Reconstruct the source agent protocol

Before writing the wrapper, trace the source implementation far enough to answer the following:

- How many ALE frames correspond to one agent decision?
- Where is reward accumulated or clipped?
- What preprocessing is performed, and in what order?
- Where is frame stacking performed?
- What does life loss mean to the learner?
- What does game over mean to replay and value targets?
- What does a time-limit or forced reset mean?
- What state is cleared at each type of boundary?
- What observation is used for the next action after reset?
- In what order are transition insertion, training, and action selection performed?

Usually this requires looking at four places in the source code:

```text
environment / Atari preprocessing
runner interaction loop
agent reset / step methods
replay insertion code
```

You do not need to reproduce unrelated runner infrastructure if it does not affect the agent's inputs, replay, learning updates, or action selection.

## Frame repeat and decision cadence

This is the most common translation issue.

Suppose the source environment uses `frame_skip=4`. A conventional Atari preprocessor may implement one source step as:

```python
accumulated_reward = 0

for i in range(4):
    obs, reward, terminal, info = ale_step(action)
    accumulated_reward += reward

    if terminal:
        break

processed_obs = preprocess_last_frames(...)
return processed_obs, accumulated_reward, terminal, info
```

The benchmark exposes those ALE frames individually. The wrapper therefore keeps the current source action and returns it until the source decision is complete:

```python
self.frames_in_repeat += 1
self.accum_reward += reward
update_raw_frame_buffer(observation_rgb8)

force_boundary = source_repeat_should_end(end_of_episode)

if self.frames_in_repeat < self.frame_skip and not force_boundary:
    return self.last_action

processed_obs = preprocess_repeat(...)

# complete one source-agent transition / decision here
...

self.last_action = source_agent.step()
self.frames_in_repeat = 0
self.accum_reward = 0
return self.last_action
```

`frames_in_repeat` is a count of ALE frames already executed for the current source action. It is intentionally local to the repeat rather than derived from the benchmark's absolute frame number.

That distinction matters when a repeat ends early. If a life-loss or terminal condition ends the source environment step after two or three ALE frames, the next source action starts a new repeat window. A global `frame % frame_skip` test does not preserve that behavior.

For a source agent with `frame_skip=4`, the normal cadence is:

```text
ALE frames 0-3   -> source decision 0 completes
ALE frames 4-7   -> source decision 1 completes
ALE frames 8-11  -> source decision 2 completes
...
```

The benchmark still executes and logs every emulator frame. The wrapper determines when the source agent itself receives a completed decision transition.

Do not fold sticky-action handling into the agent’s frame-repeat logic as sticky actions are applied independently by the benchmark after the agent requests an action.

## Observation preprocessing

Match the source agent's actual preprocessing path rather than the framework's general convention.

For a Nature/Dopamine-style path, this is commonly:

```text
raw ALE RGB frames
    -> grayscale
    -> max-pool the final two frames of the action-repeat window
    -> resize to 84 x 84
    -> add channel/batch dimensions
    -> source agent performs frame stacking
```

The wrapper should preserve the details that affect the agent:

```text
shape
batch dimension
channel order
dtype
value range
resize interpolation
pool-before-resize vs. resize-before-pool
which layer owns frame stacking
```

If the source agent already maintains its own history stack, pass one processed frame to it rather than constructing a second stack in the wrapper.

## Transition and replay ordering

The wrapper should preserve the source agent's logical transition ordering.

For a source agent with an explicit transition API, a typical decision boundary is:

```python
# last_action was selected at the previous source decision.
# The benchmark has now executed all ALE frames for that action.

processed_obs = preprocess_repeat(...)
processed_reward = transform_reward(accum_reward)

source_agent.log_transition(
    observation=processed_obs,
    action=last_action,
    reward=processed_reward,
    terminal=source_terminal,
    episode_end=source_episode_end,
)

last_action = source_agent.step()
```

The important relationship is:

```text
stored action
    = action selected at the previous source decision

reward / terminal information
    = result of executing that action

observation
    = state supplied for the next decision
      (action-result observation normally; reset observation at 2/3)

new action
    = selected after the boundary has been processed
```

This is especially important for replay-based agents because a one-decision offset can affect replay contents, terminal masks, frame histories, and training timing while still producing superficially plausible scores.

## Boundary semantics

The benchmark reports one of four boundary values:

| Code | Meaning | ALE reset by benchmark? |
| ---: | --- | --- |
| `0` | ongoing | no |
| `1` | life loss | no |
| `2` | game over | yes |
| `3` | forced termination/reset | yes |

The wrapper maps these into the source framework's concepts. Those concepts are often distinct:

```text
terminal
    whether value targets bootstrap through the transition

episode_end
    whether replay / trajectory state ends here

agent-state reset
    whether frame stack, recurrent state, etc. is cleared

environment reset
    already handled by the benchmark for codes 2 and 3
```

For example, a framework may treat life loss as terminal for learning while continuing the same ALE game, or may treat a time-limit reset as an episode boundary without marking the transition as a natural terminal.

The wrapper should preserve those source-agent semantics rather than reducing every nonzero benchmark boundary to the same `done` flag.

## Reset-boundary observations

For `end_of_episode` values `2` and `3`, the benchmark calls ALE's reset method before
calling `frame()` and passes the immediate post-reset observation to the agent.

The callback therefore represents the continuing stream of interaction:

```text
previous action
    -> reward + boundary
    -> environment reset, if required
    -> observation for the next decision
```

For normal and life-loss frames (0/1), no environment reset occurs and
the observation is the result of the completed ALE step.

A wrapper should map the boundary into the source framework's terminal,
episode-end, replay, and agent-state-reset semantics while using the supplied
observation as the state from which the next action is selected.

Game over (2) and forced reset (3) both call ALE's reset method, but may have different
learning semantics. For example, a framework may disable bootstrapping for a
true game over while treating a forced reset as an episode boundary without
marking it as a natural terminal.

## Initialization

Many source runners begin with:

```python
obs = env.reset()
agent.reset(obs)
action = agent.step()
```

before the first environment step.

The benchmark cannot provide that exact sequence because the first call to `frame()` occurs after an ALE action has already executed. Until the agent has produced its first action, the harness uses its startup/default action.

For a wrapper, initialization therefore has two separate concerns:

1. initialize the source agent from the first usable source-format observation;
2. avoid recording the benchmark's startup action as though it had been selected by the source agent.

For a frame-repeat agent, it is usually cleanest to keep the repeat cadence intact and initialize at the first source decision boundary:

```python
if self.frames_in_repeat < self.frame_skip and not force_boundary:
    return self.last_action

processed_obs = preprocess_repeat(...)

if not self.initialized:
    source_agent.reset(processed_obs)
    self.initialized = True
else:
    source_agent.log_transition(...)

self.last_action = source_agent.step()
self.frames_in_repeat = 0
self.accum_reward = 0
return self.last_action
```

The first completed repeat initializes the source agent but does not create a replay transition for an action the source agent never selected.

This startup difference is part of the benchmark protocol. It generally does not justify recreating the source framework's entire reset runner inside the wrapper.

## Source-equivalence vs. benchmark-equivalence

A published agent may have been evaluated with environment behavior that differs from the benchmark protocol: a different action set, random reset NOOPs, FIRE reset actions, Gym time limits, or framework-owned sticky actions.

There are two useful validation targets:

### Source-equivalence

Useful while developing the port. Configure the benchmark as closely as practical to the source setup and verify that the wrapper preserves the agent's decision, preprocessing, replay, and training semantics.

### Benchmark-equivalence

The released benchmark run uses the benchmark's canonical environment protocol. Differences that belong to the benchmark protocol remain shared across agents rather than being hidden inside one wrapper.

This distinction keeps the comparison meaningful: the wrapper adapts the agent to the benchmark; it does not create a private environment protocol for that agent.

## Minimal wrapper structure

A typical wrapper only needs a small amount of state around the source agent:

```python
class Agent(BenchmarkAgent):
    def __init__(...):
        self.source_agent = build_source_agent(...)

        self.frame_skip = source_frame_skip
        self.frames_in_repeat = 0
        self.accum_reward = 0.0
        self.last_action = startup_action
        self.raw_frame_buffer = []
        self.initialized = False

    def frame(self, observation_rgb8, reward, end_of_episode, *, eval_mode=False, **kwargs):
        set_source_eval_mode(eval_mode)

        self.frames_in_repeat += 1
        self.accum_reward += reward
        update_frame_buffer(observation_rgb8, end_of_episode)

        force_boundary = source_repeat_should_end(end_of_episode)
        if self.frames_in_repeat < self.frame_skip and not force_boundary:
            return self.last_action

        processed_obs = preprocess_source_observation(...)

        if not self.initialized:
            initialize_source_agent(processed_obs)
            self.initialized = True
        else:
            terminal, episode_end = map_boundary(end_of_episode)
            reset_source_state_if_needed(end_of_episode)

            source_agent.log_transition(
                observation=processed_obs,
                action=self.last_action,
                reward=transform_reward(self.accum_reward),
                terminal=terminal,
                episode_end=episode_end,
            )

        self.last_action = int(source_agent.step())
        self.frames_in_repeat = 0
        self.accum_reward = 0.0
        return self.last_action
```

The exact method names and ordering depend on the source framework, but the wrapper's role is the same: convert benchmark emulator-frame callbacks into the transitions and decisions expected by the source agent.

## Validation

A short deterministic trace is more useful than a long score comparison while developing the wrapper.

Useful fields include:

```text
benchmark emulator frame
source decision index
action index returned by wrapper
actual ALE action executed by benchmark
frames in current repeat
accumulated reward
benchmark boundary code
source terminal flag
source episode_end flag
processed-observation hash
source replay insertion count
source training-step count
```

For a frame-repeat/replay agent, verify that:

- a normal repeat produces exactly one source decision;
- an early terminal boundary starts a fresh repeat window;
- accumulated reward covers exactly the ALE frames belonging to that source action;
- replay stores the action that produced the transition;
- transition insertion occurs before selection of the next source action when that is the source ordering;
- initialization does not create a synthetic transition;
- source frame/history state is reset at the same logical boundaries as the original agent;
- preprocessing matches the source implementation where the protocols are comparable.

Once those semantics line up, score comparisons become useful as a higher-level validation.
