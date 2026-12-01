"""
Runs multiple_runs_target.py for every system, swarm size and range, one after the other, and
writes a table that compares them: the success rate (a drone camera saw the threat before it
reached the base), the distance from the base when it was seen and the time it took.

    python3 Analytical/target_scenario/run_all_target_scenarios.py                       # 4 systems, 6 and 12 drones, 1000 runs
    python3 Analytical/target_scenario/run_all_target_scenarios.py --drones 6 --runs 200
    python3 Analytical/target_scenario/run_all_target_scenarios.py --system swarm naive --ranges 100 200
    python3 Analytical/target_scenario/run_all_target_scenarios.py --runs 2 --drones 3 \
        --entry-time 300 600 --results-root /tmp/smoke                                  # a smoke test

It can be started from any directory. The individuals are INDIVIDUAL of
target_scenario/<system>/individual.py, filled in by hand.

The sweep goes swarm size by swarm size, every system on one before the next, so the systems can
already be compared on the first size while the second one runs. Each (system, range, size) is
written by multiple_runs_target.py to <results-root>/<system>/results/<range>/<drones>, and run
k of every one of them is seeded with --seed + k: the same threat and the same wind on every
system. The runs already there are skipped, so an interrupted sweep is started again with the
same command. At the end the table is printed and written to
<results-root>/scenarios_summary.txt.
"""

import os
import sys
import time
import argparse
import subprocess

from multiple_runs_target import (TARGET_DIR, NUMBER_OF_RUNS, TRANSMISSION_RANGE, ENTRY_WINDOW, CONFIG_FILE,
                                  results_directory, load_runs, statistics, format_mean_std)
from scenario import SYSTEMS

MULTIPLE_RUNS_TARGET = os.path.join(TARGET_DIR, "multiple_runs_target.py")
DRONES = (6, 12)
SCENARIOS_SUMMARY_FILE = "scenarios_summary.txt"


def run_one(command: list) -> int:
    """One multiple_runs_target.py, its output straight to the terminal. Returns its exit status."""
    process = subprocess.Popen(command)
    try:
        return process.wait()
    except KeyboardInterrupt:
        ##### The Ctrl+C reached it too, it is left to stop by itself: a line of runs.csv may be on its way #####
        process.wait()
        raise


def table_row(directory: str) -> str:
    if not os.path.exists(os.path.join(directory, CONFIG_FILE)):
        return "no runs"
    _, runs = load_runs(directory)
    if not runs:
        return "no runs"
    stats = statistics(runs)
    return (f"{stats['runs']:>5}  {100 * stats['success_rate']:>6.1f} % [{100 * stats['success_low']:>4.1f}, "
            f"{100 * stats['success_high']:>5.1f}]  {format_mean_std(stats['distance'], 0, 'm'):>16}  "
            f"{format_mean_std(stats['time'], 1, 's'):>14}  {format_mean_std(stats['distance_all'], 0, 'm'):>16}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="multiple_runs_target.py for every system, swarm size and range, sequentially")
    parser.add_argument("--system", choices=SYSTEMS, nargs="+", default=list(SYSTEMS),
                        help="systems to run (default: all four)")
    parser.add_argument("--drones", type=int, nargs="+", default=list(DRONES),
                        help="swarm sizes, every system on each (default: %(default)s)")
    parser.add_argument("--ranges", type=float, nargs="+", default=[TRANSMISSION_RANGE],
                        help="communication ranges, in m (default: %(default)s)")

    ##### Passed on to every multiple_runs_target.py, see its help #####
    parser.add_argument("--runs", type=int, default=NUMBER_OF_RUNS,
                        help="runs of every system, size and range (default: %(default)s)")
    parser.add_argument("--entry-time", type=float, nargs=2, default=list(ENTRY_WINDOW), metavar=("MIN", "MAX"),
                        help="the threat enters at a time uniform in [MIN, MAX], in s (default: %(default)s)")
    parser.add_argument("--seed", type=int, default=0,
                        help="run k is seeded with SEED + k (default: %(default)s)")
    parser.add_argument("--results-root", default=TARGET_DIR,
                        help="the runs go to <results-root>/<system>/results/<range>/<drones> "
                             "(default: this directory)")
    parser.add_argument("--workers", type=int,
                        help="runs simulated at once (default: one per run, at most one per CPU)")
    parser.add_argument("--overwrite", action="store_true",
                        help="delete the runs already in every directory and run them all again")
    args = parser.parse_args()
    args.results_root = os.path.abspath(args.results_root)

    sweep = [(transmission_range, drones, system) for transmission_range in dict.fromkeys(args.ranges)
             for drones in dict.fromkeys(args.drones) for system in dict.fromkeys(args.system)]
    done = []
    sweep_start = time.time()
    for count, (transmission_range, drones, system) in enumerate(sweep, start=1):
        command = [sys.executable, "-u", MULTIPLE_RUNS_TARGET,
                   "--system", system,
                   "--drones", str(drones),
                   "--range", f"{transmission_range:g}",
                   "--runs", str(args.runs),
                   "--entry-time", f"{args.entry_time[0]:g}", f"{args.entry_time[1]:g}",
                   "--seed", str(args.seed),
                   "--results-root", args.results_root]
        if args.workers is not None:
            command += ["--workers", str(args.workers)]
        if args.overwrite:
            command.append("--overwrite")

        print(f"\n##### [{count}/{len(sweep)}] {system}: {drones} drones, {transmission_range:g} m, "
              f"{args.runs} runs #####", flush=True)
        start = time.time()
        try:
            status = run_one(command)
        except KeyboardInterrupt:
            print(f"##### Interrupted during {system}, {drones} drones, {transmission_range:g} m, "
                  f"the rest of the sweep was not run #####")
            done.append((transmission_range, drones, system, "interrupted", time.time() - start))
            break
        done.append((transmission_range, drones, system, "ok" if status == 0 else f"failed ({status})",
                     time.time() - start))

    lines = [
        f"===== Target scenario, runs in {args.results_root}/<system>/results/<range>/<drones> =====",
        f"Threat entering in [{args.entry_time[0]:g}, {args.entry_time[1]:g}] s, seeds from {args.seed}",
        "Success: seen by a drone camera before reaching the base, with its 95% Wilson interval. Distance from",
        "the base when seen and time from the entry: mean +- std over the successes. Last column: the distance",
        "over every run, a threat that reached the base at 0 m",
        "",
        f"{'range':>7} {'drones':>6} {'system':<12} {'result':<12} {'time':>9}  {'runs':>5}  {'success':>21}  "
        f"{'distance seen':>16}  {'time to see':>14}  {'distance, all':>16}",
    ]
    for transmission_range, drones, system, result, elapsed in done:
        directory = results_directory(args.results_root, system, transmission_range, drones)
        lines.append(f"{transmission_range:>5g} m {drones:>6} {system:<12} {result:<12} {elapsed / 60:>5.1f} min  "
                     + table_row(directory))
    lines.append("")
    lines.append(f"Total: {(time.time() - sweep_start) / 60:.1f} min")
    text = "\n".join(lines)

    print("\n" + text)
    os.makedirs(args.results_root, exist_ok=True)
    path = os.path.join(args.results_root, SCENARIOS_SUMMARY_FILE)
    with open(path, "w") as f:
        f.write(text + "\n")
    print(f"\nWritten to {path}")
    print("Plot them with: python3 Analytical/target_scenario/plot_target_scenario.py"
          + (f" --results-root {args.results_root}" if args.results_root != TARGET_DIR else ""))
    return 0 if all(result == "ok" for *_, result, _ in done) else 1


if __name__ == "__main__":
    sys.exit(main())
