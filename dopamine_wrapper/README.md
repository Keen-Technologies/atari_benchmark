# Dopamine Wrapper

Minimal setup to run Dopamine agents inside the benchmark harness.

This wrapper adapts Dopamine's training loop, including Atari 100k agents,
to the benchmark's frame-driven execution model. No changes to Dopamine
source are required.

For details on adapting existing Atari agents and frameworks to the benchmark
interface, see [PORTING_GUIDE.md](../PORTING_GUIDE.md).

---

## Setup

The included Dockerfile and requirements are version-pinned to provide a
known-compatible environment across:

- Dopamine (JAX agents)
- Atari100k agents (DER / DrQ / SPR)
- JAX / jaxlib
- CUDA
- Dopamine's Atari/environment dependencies

The dependency stack is sensitive to JAX, jaxlib, NumPy, and CUDA version
combinations. The supplied container pins the tested versions, upgrading
individual packages independently is not recommended.

---

## Supported Agents

Only JAX-based Dopamine agents are supported.

Agents are selected with:

```
--agent_name <name>
```

---

### Classic Atari (Dopamine JAX)

| Agent | Description | CLI |
|------|------------|-----|
| DQN | Deep Q-Network | `--agent_name dqn` |
| Rainbow | Rainbow DQN | `--agent_name rainbow` |
| Full Rainbow | Dopamine Full Rainbow | `--agent_name full_rainbow` |
| Quantile | Quantile Regression DQN | `--agent_name quantile` |
| Implicit Quantile | Implicit Quantile Network (IQN) | `--agent_name implicit_quantile` |
| PPO | Proximal Policy Optimization | `--agent_name ppo` |

---

### Atari 100k / Data-Efficient Agents

These use Dopamine's atari_100k configs and a dedicated wrapper path.

| Agent | Description | CLI |
|------|------------|-----|
| DER | Data-Efficient Rainbow | `--agent_name der` |
| OTR | Overtrained Rainbow | `--agent_name otr` |
| DrQ | Data-Regularized Q | `--agent_name drq` |
| DrQ_eps | DrQ epsilon variant | `--agent_name drq_eps` |
| SPR | Self-Predictive Representations | `--agent_name spr` |

---

## Development

Build and run the container:

cd atari_benchmark
./docker_build.sh dopamine_wrapper/Dockerfile dopamine_gpu
./docker_run.sh dopamine_gpu

Inside the container, run a single debug instance with:

```
python atari_bench.py dopamine_wrapper.dopamine_agent_wrapper --game ms_pacman --agent_name dqn --reduce_action_set 1
```

Replace `dqn` with any supported agent.

This runs the default debug game and is useful for single-instance iteration
and debugging.

To run the full benchmark, use atari_run.py:

```
python atari_run.py dopamine_wrapper/dopamine_agent_wrapper.py --agent_name dqn --reduce_action_set 1
```

atari_run.py launches the benchmark instances, assigns instance IDs, and
writes the combined experiment under atari_results/.

---

## Notes

- The benchmark owns ALE, ROM loading, emulator stepping, sticky actions,
episode limits, and environment resets.
- The wrapper maps the benchmark's 60 Hz emulator-frame interface to
Dopamine's agent decision cadence.
- Frame skipping, reward accumulation/clipping, Atari preprocessing,
frame-stack semantics, and transition logging are handled by the wrapper.
- On game-over or forced-reset boundaries, the benchmark supplies the
immediate post-reset observation to the agent.
- Atari 100k SPR uses a compatibility shim for its specialized subsequence
replay buffer under the pinned Dopamine dependency stack.
- PPO uses a dedicated preprocessing/episode-handling path and wrapper-level
compatibility shims for the discrete PPO implementation.
- No modifications to the Dopamine source tree are required.

## Upstream Software

This wrapper adapts the [Dopamine](https://github.com/google/dopamine) reinforcement learning framework to the GMAtari agent interface.
The supplied Dockerfile uses a pinned Dopamine revision for reproducibility. The Dopamine source tree is unchanged. The wrapper applies runtime compatibility shims where needed for the pinned dependency stack.

The container also includes a pinned subset of OpenAI Baselines used by the Dopamine dependency stack.

If you use Dopamine agents in research, please cite:

> Castro, P. S., Moitra, S., Gelada, C., Kumar, S., & Bellemare, M. G. (2018). *Dopamine: A Research Framework for Deep Reinforcement Learning*. arXiv:1812.06110.

Results using a specific agent should also cite the corresponding agent paper.
