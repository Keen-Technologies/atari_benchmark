#!/usr/bin/env python3
# Copyright 2026 Keen Technologies, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

#
# atari_run.py
#
# Convenience launcher for running the Atari Benchmark.
#
# This script launches one or more independent runs of the benchmark harness,
# (atari_bench.py), assigning instance IDs and managing output directories.
#
# Each instance:
#   - runs a single benchmark job
#   - writes results to its own directory
#   - contributes to a shared experiment
#
# The combined results are intended to be consumed by atari_analyze.py.

import argparse
import os
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime


def resolve_gpus(gpu_arg):
    if gpu_arg:
        return [g.strip() for g in gpu_arg.split(",")]

    env = os.environ.get("CUDA_VISIBLE_DEVICES")
    if env:
        return [g.strip() for g in env.split(",")]

    # use nvidia-smi
    try:
        out = subprocess.check_output(["nvidia-smi", "-L"], text=True)
        return [str(i) for i in range(len(out.strip().splitlines()))]
    except Exception:
        return []


def next_experiment_index(base_dir, agent_name):
    prefix = f"{agent_name}_"
    indices = []

    if not os.path.isdir(base_dir):
        return 0

    for name in os.listdir(base_dir):
        if name.startswith(prefix):
            suffix = name[len(prefix) :]
            if suffix.isdigit():
                indices.append(int(suffix))

    return max(indices, default=-1) + 1


def main():
    parser = argparse.ArgumentParser(description="Run Atari benchmark")

    parser.add_argument("agent_module", type=str, help="Agent source file (.py extension optional)")

    parser.add_argument(
        "--experiment",
        type=str,
        default=None,
        help="Experiment directory name under atari_results/ (default: <agent>_<next_index>)",
    )
    parser.add_argument("--instances", type=int, default=32, help="Number of benchmark instances")
    parser.add_argument("--seeds", type=int, default=1, help="Number of independent runs per game")

    parser.add_argument(
        "--gpus", type=str, default=None, help="Comma-separated GPU ids (default: CUDA_VISIBLE_DEVICES or all)"
    )
    parser.add_argument(
        "--gpu_cooldown",
        type=int,
        default=5,
        help="Minimum time (seconds) to wait after a job finishes on a GPU before scheduling the next job on that GPU.",
    )
    parser.add_argument("--copy_code", action="store_true", help="Copy agent and benchmark code into experiment dir")

    parser.add_argument("--analyze", action="store_true", help="Run atari_analyze.py after completion")

    args, bench_args = parser.parse_known_args()

    gpus = resolve_gpus(args.gpus)
    if not gpus:
        print("ERROR: no GPUs visible")
        sys.exit(1)

    agent_program = os.path.normpath(args.agent_module)

    # strip the .py extension if it was provided, as a convenience for tab-completion
    agent_module, ext = os.path.splitext(agent_program)
    # convert any path separators to dots to form a valid Python module name
    # suitable for importlib.import_module().
    agent_module = agent_module.replace("/", ".").replace("\\", ".")

    # to construct a valid filepath, add the .py ext if omitted
    if ext == "":
        agent_program += ".py"

    if not os.path.isfile(agent_program):
        print(f"Agent file not found: {agent_program}")
        sys.exit(1)

    results_dir = "atari_results"
    experiment_dir = args.experiment
    if experiment_dir is None:
        # agent_module may include package path (e.g., dir_based_agent.agent)
        # For experiment naming, we use only the leaf module name.
        agent_name = agent_module.split(".")[-1]
        idx = next_experiment_index(results_dir, agent_name)
        experiment_dir = f"{agent_name}_{idx}"

    base_dir = os.path.join(results_dir, experiment_dir)
    if os.path.isdir(base_dir) and os.listdir(base_dir):
        print(f"ERROR: experiment directory is not empty: {base_dir}")
        sys.exit(1)

    os.makedirs(base_dir, exist_ok=True)

    # copy the experiment code into the experiment_dir so it can be executed without worrying about
    # the file changing between runs. When --copy_code is not set, the code will be run in place without copying.
    if args.copy_code:
        # copy benchmark harness
        shutil.copy2("atari_bench.py", base_dir)

        agent_path = agent_program
        agent_dir = os.path.dirname(agent_path)

        if agent_dir and os.path.isdir(agent_dir) and os.path.abspath(agent_dir) != os.getcwd():
            # multi-file agent
            agent_dir_name = os.path.basename(agent_dir)
            dst_agent_dir = os.path.join(base_dir, agent_dir_name)
            shutil.copytree(agent_dir, dst_agent_dir)
            run_agent = f"{agent_dir_name}.{os.path.splitext(os.path.basename(agent_path))[0]}"
        else:
            # single-file agent
            shutil.copy2(agent_path, base_dir)
            run_agent = os.path.splitext(os.path.basename(agent_path))[0]

        bench_script = os.path.join(base_dir, "atari_bench.py")
    else:
        bench_script = "atari_bench.py"
        run_agent = agent_module

    with open(os.path.join(base_dir, "title.txt"), "w") as f:
        f.write(datetime.now().isoformat() + "\n")
        f.write(" ".join(sys.argv) + "\n")

    total_instances = args.instances * args.seeds

    gpu_queues = {gpu: [] for gpu in gpus}
    for i in range(total_instances):
        gpu = gpus[i % len(gpus)]
        gpu_queues[gpu].append(i)

    print(f"[atari_run] experiment       : {agent_module} -> {experiment_dir}")
    print(f"[atari_run] GPUs             : {gpus}")
    print(f"[atari_run] instances        : {args.instances}")
    print(f"[atari_run] seeds / instance : {args.seeds}")
    print(f"[atari_run] total instances  : {total_instances}")
    print(f"[atari_run] parallel capacity: {len(gpus)}")

    completed = 0
    failed_instances = []

    def worker(gpu, queue):
        nonlocal completed

        for inst_id in queue:
            instance_dir = os.path.join(base_dir, str(inst_id))
            os.makedirs(instance_dir, exist_ok=True)

            print(f"[atari_run] launch instance={inst_id} gpu={gpu} dir={instance_dir}")

            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = gpu

            cmd = [
                sys.executable,
                bench_script,
                run_agent,
                "--instance_id",
                str(inst_id),
                "--instance_dir",
                instance_dir,
            ] + bench_args

            stdout_path = os.path.join(instance_dir, "stdout.txt")

            with open(stdout_path, "w") as f:
                p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
                rc = p.wait()

            status = "SUCCESS" if rc == 0 else "FAIL"
            print(f"[atari_run] finish instance={inst_id} gpu={gpu} pid={p.pid} rc={rc} {status}")
            if rc != 0:
                failed_instances.append((inst_id, rc))

            # Avoid transient OOM and allocator/driver cleanup issues on back-to-back runs
            print(f"[atari_run] gpu={gpu} cooling down for {args.gpu_cooldown}s")
            time.sleep(args.gpu_cooldown)

            completed += 1
            print(f"[atari_run] progress {completed} / {total_instances} complete")

    threads = []
    for gpu in gpus:
        t = threading.Thread(target=worker, args=(gpu, gpu_queues[gpu]), daemon=True)
        threads.append(t)
        t.start()

    for t in threads:
        t.join()

    if failed_instances:
        print(f"[atari_run] experiment failed: {len(failed_instances)} instance(s) failed")
        for instance_id, rc in sorted(failed_instances):
            print(f"[atari_run]   instance={instance_id} rc={rc}")
        sys.exit(1)

    print(f"[atari_run] completed experiment '{experiment_dir}'")
    print(f"[atari_run] results in: {base_dir}")

    if args.analyze:
        print("[atari_run] running analysis...")
        analyze_out = os.path.join(base_dir, "analyze_results.txt")
        analyze_cmd = [
            sys.executable,
            "atari_analyze.py",
            experiment_dir,
        ]

        proc = subprocess.run(
            analyze_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )

        with open(analyze_out, "w") as f:
            f.write(proc.stdout)

        print()
        print("==================================================")
        print(proc.stdout)
        print("==================================================")

        if proc.returncode != 0:
            print(f"[atari_run] analysis failed rc={proc.returncode}")
        else:
            print(f"[atari_run] analysis complete: {analyze_out}")

        sys.exit(proc.returncode)


if __name__ == "__main__":
    main()
