"""
Runs the target scenario (scenario.py) many times on one or more of the four systems: the
persistent mapping with the base in the middle of the map, and on every run a threat that enters
through the border at a random time and drives to the base on the ground, at the speed of the
drones. A run is a success when a drone camera sees the threat before it reaches the base.

    python3 Analytical/target_scenario/multiple_runs_target.py --system swarm                 # 1000 runs, 6 drones
    python3 Analytical/target_scenario/multiple_runs_target.py --system swarm naive --drones 6 12
    python3 Analytical/target_scenario/multiple_runs_target.py --system egocentric --runs 4 --drones 3 \
        --entry-time 300 600 --results-root /tmp/smoke                                       # a smoke test

It can be started from any directory, with gradysim on the PYTHONPATH (it is in the container).

The individual is INDIVIDUAL of target_scenario/<system>/individual.py, filled in by hand.
--individual overrides it (one system only). Everything else is the scenario of
Analytical/<system>/main.py as it is: the constants, the protocol, the base node.

The runs of each system and swarm size go to <results-root>/<system>/results/<range>/<drones>:
    runs.csv      one line per run, written as soon as it finishes (see FIELDS)
    config.json   the scenario shared by every run of the directory
    summary.txt   the success rate, the distance from the base at the sighting and the time it
                  took, over the runs, also printed
The default <results-root> is this directory, so the runs sit next to the individual.

Run k is seeded with --seed + k. The seed fixes the wind and the first destinations of the
drones, as in multiple_runs.py, and the threat: when it enters (uniform in --entry-time) and
where (uniform along the border). So run k has the same threat and the same wind on every
system, the systems are compared on the same scenarios.

The runs go in parallel, a fresh process for each one. A run already in runs.csv is skipped, so
the same command after a crash or a power cut carries on, and --runs 2000 after --runs 1000
only runs the new ones. --overwrite runs them all again. A directory refuses runs of another
scenario (another individual, entry window, constants of main.py, ...), give another
--results-root or --overwrite.
"""

import os
import sys
import csv
import json
import math
import time
import argparse
import importlib
import traceback
import multiprocessing

import numpy as np

TARGET_DIR = os.path.dirname(os.path.abspath(__file__))
ANALYTICAL_DIR = os.path.dirname(TARGET_DIR)
SRC_DIR = os.path.dirname(ANALYTICAL_DIR)
##### The systems are imported as packages, Analytical.<system>.main, so src has to be on the path #####
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)
##### The customized gradysim of the repo ahead of any installed one, as in multiple_runs.py #####
GRADYSIM_DIR = os.path.join(SRC_DIR, "gradys-sim-nextgen")
if GRADYSIM_DIR not in sys.path:
    sys.path.insert(0, GRADYSIM_DIR)
if TARGET_DIR not in sys.path:
    sys.path.insert(0, TARGET_DIR)

from scenario import SYSTEMS, BASE_POSITION, system_main, map_half_sides, run_target_scenario
from threat import sample_threat

NUMBER_OF_RUNS = 1000
NUMBER_OF_DRONES = 6
TRANSMISSION_RANGE = 200
##### When the threat enters, uniform in this window, in s. With 12 drones the first wave of #####
##### returns (all take off full at t = 0) is over by 6000-7000 s. With 6 it never settles:     #####
##### the swarm keeps charging in waves ~2800-3000 s apart, and 10,000 s spans more than 3 of  #####
##### them, so the threat meets every phase of the wave (hand-tuned runs, 200 m, 2026-11-28).  #####
ENTRY_WINDOW = (6000.0, 16000.0)

RESULTS_DIRECTORY = "results"
CONFIG_FILE = "config.json"
RUNS_FILE = "runs.csv"
SUMMARY_FILE = "summary.txt"
##### 95% intervals #####
Z_95 = 1.959964

##### Columns of runs.csv and their types. The detector_* are empty when the threat reached the base #####
FIELDS = {
    "run": int, "seed": int,
    ##### The threat: when and where it entered, its distance from the base then #####
    "entry_time": float, "entry_x": float, "entry_y": float, "entry_distance": float,
    ##### seen or reached_base, success = 1 when seen #####
    "outcome": str, "success": int,
    ##### When it was decided, absolute and from the entry: how long it took #####
    "outcome_time": float, "time_to_outcome": float,
    ##### How far from the base it was seen (0 when it reached the base) and where it was #####
    "distance_to_base": float, "threat_x": float, "threat_y": float,
    ##### The drone that saw it, its status then (MAPPING or GOING_TO_BASE) and its position #####
    "detector": int, "detector_status": str, "detector_x": float, "detector_y": float, "detector_z": float,
    ##### The drones of each status when the threat entered #####
    "mapping_at_entry": int, "going_to_base_at_entry": int, "charging_at_entry": int,
    "waiting_at_entry": int, "dead_at_entry": int,
    ##### Global uncertainty of the swarm when it entered, as GlobalMapMonitor of main.py #####
    "global_uncertainty_at_entry": float,
    "dead_at_end": int,
    ##### Wall time of the run, s #####
    "elapsed": float,
}

##### Constants of main.py that change the scenario: a directory refuses runs made with others. #####
##### Each system has the ones it uses.                                                            #####
SCENARIO_CONSTANTS = ("MAP_WIDTH", "MAP_HEIGHT", "DRONE_SPEED", "DRONE_MAX_ACCELERATION", "UNCERTAINTY_RATE",
                      "INITIAL_UNCERTAINTY", "DISCHARGE_RATE", "RECHARGE_FIXED_TIME", "RECHARGE_TIME_PER_BATTERY",
                      "MIN_CHARGE_MARGIN", "RETURN_BATTERY_THRESHOLD", "ENCOUNTER_RADIUS", "BROADCAST_BASE",
                      "KERNEL_N_SIGMA")


def results_directory(results_root: str, system: str, transmission_range: float, drones: int) -> str:
    return os.path.join(results_root, system, RESULTS_DIRECTORY, f"{transmission_range:g}", str(drones))


def gene_names(system: str) -> list:
    return [name for name, _, _ in system_main(system).GENE_BOUNDS]


def hand_filled_individual(system: str) -> list:
    """INDIVIDUAL of target_scenario/<system>/individual.py."""
    module = importlib.import_module(f"Analytical.target_scenario.{system}.individual")
    return [float(value) for value in module.INDIVIDUAL]


def scenario_constants(main) -> dict:
    return {name: getattr(main, name) for name in SCENARIO_CONSTANTS if hasattr(main, name)}


def parse_row(row: dict):
    """A row of runs.csv with its types, None when it is not a whole row (cut by a crash)."""
    if None in row or any(value is None for value in row.values()):
        return None
    try:
        return {name: (cast(row[name]) if row[name] != "" else None) for name, cast in FIELDS.items()}
    except (KeyError, ValueError):
        return None


def load_runs(directory: str, repair: bool = False):
    """
    The config of the directory and its runs, sorted by run. A line a crash cut short is left out,
    and with repair the file is written again without it, so the next lines start on a line of
    their own.
    """
    config_path = os.path.join(directory, CONFIG_FILE)
    runs_path = os.path.join(directory, RUNS_FILE)
    config = None
    if os.path.exists(config_path):
        with open(config_path) as f:
            config = json.load(f)
    if not os.path.exists(runs_path):
        return config, []
    with open(runs_path, newline="") as f:
        reader = csv.DictReader(f)
        header_ok = reader.fieldnames == list(FIELDS)
        rows = [parse_row(row) for row in reader] if header_ok else []
    if not header_ok and os.path.getsize(runs_path) > 0:
        raise ValueError(f"{runs_path} does not have the columns of FIELDS, it was written by another version. "
                         f"Move it away, or run with --overwrite")
    runs, seen = [], set()
    for row in rows:
        if row is not None and row["run"] not in seen:
            seen.add(row["run"])
            runs.append(row)
    if repair and len(runs) != len(rows):
        write_rows(runs_path, runs)
    return config, sorted(runs, key=lambda row: row["run"])


def write_rows(path: str, rows: list) -> None:
    """The whole file, written aside and renamed."""
    with open(path + ".tmp", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(FIELDS), restval="")
        writer.writeheader()
        writer.writerows(rows)
        f.flush()
        os.fsync(f.fileno())
    os.replace(path + ".tmp", path)


def append_row(path: str, row: dict) -> None:
    new = not os.path.exists(path) or os.path.getsize(path) == 0
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(FIELDS), restval="")
        if new:
            writer.writeheader()
        writer.writerow({name: row.get(name) for name in FIELDS})
        f.flush()
        os.fsync(f.fileno())


def wilson_interval(successes: int, runs: int) -> tuple:
    """95% Wilson interval of a success rate, in [0, 1]. It stays inside [0, 1] near 0 % and 100 %."""
    if runs == 0:
        return float("nan"), float("nan")
    rate = successes / runs
    denominator = 1 + Z_95 ** 2 / runs
    centre = (rate + Z_95 ** 2 / (2 * runs)) / denominator
    half = Z_95 * math.sqrt(rate * (1 - rate) / runs + Z_95 ** 2 / (4 * runs ** 2)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def mean_std(values) -> tuple:
    """Mean and standard deviation over the runs, NaN without runs, a single run has no spread."""
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return float("nan"), float("nan")
    return float(values.mean()), float(values.std(ddof=1)) if len(values) > 1 else 0.0


def format_mean_std(pair: tuple, decimals: int = 0, unit: str = "") -> str:
    """mean +- std, or "-" when there is no run to take it over (no success, no failure)."""
    mean, std = pair
    if not np.isfinite(mean):
        return "-"
    return f"{mean:.{decimals}f} +- {std:.{decimals}f}" + (f" {unit}" if unit else "")


def statistics(runs: list) -> dict:
    """What summary.txt, run_all_target_scenarios.py and plot_target_scenario.py show."""
    seen = [row for row in runs if row["success"]]
    missed = [row for row in runs if not row["success"]]
    low, high = wilson_interval(len(seen), len(runs))
    in_air = lambda row: row["mapping_at_entry"] + row["going_to_base_at_entry"]
    return {
        "runs": len(runs),
        "successes": len(seen),
        "success_rate": len(seen) / len(runs) if runs else float("nan"),
        "success_low": low,
        "success_high": high,
        ##### Over the successes: where it was seen, and after how long #####
        "distance": mean_std([row["distance_to_base"] for row in seen]),
        "distance_median": float(np.median([row["distance_to_base"] for row in seen])) if seen else float("nan"),
        "time": mean_std([row["time_to_outcome"] for row in seen]),
        ##### Over every run, the threats that reached the base at 0 m #####
        "distance_all": mean_std([row["distance_to_base"] for row in runs]),
        ##### Over the failures: how long it drove to the base #####
        "time_to_base": mean_std([row["time_to_outcome"] for row in missed]),
        "seen_by": {status: sum(1 for row in seen if row["detector_status"] == status)
                    for status in ("MAPPING", "GOING_TO_BASE")},
        "in_air_seen": mean_std([in_air(row) for row in seen]),
        "in_air_missed": mean_std([in_air(row) for row in missed]),
        "runs_with_dead": sum(1 for row in runs if row["dead_at_end"] > 0),
    }


def summary(config: dict, runs: list) -> str:
    stats = statistics(runs)
    window = config["entry_window"]
    lines = [
        f"{config['system']}: {stats['runs']} runs, {config['drones']} drones, {config['transmission_range']:g} m, "
        f"Nc = {config['charging_capacity']}, base at ({BASE_POSITION[0]:g}, {BASE_POSITION[1]:g})",
        f"Threat: enters through the border at a time uniform in [{window[0]:g}, {window[1]:g}] s, drives to the "
        f"base on the ground at {config['threat_speed']:g} m/s",
        f"Individual: {config['individual']}",
        "",
    ]
    if not runs:
        return "\n".join(lines + ["No runs yet"])
    lines += [
        "Mean +- std deviation over the runs:",
        f"  success, seen by a drone camera: {stats['successes']}/{stats['runs']} = "
        f"{100 * stats['success_rate']:.1f} % (95% Wilson interval {100 * stats['success_low']:.1f} - "
        f"{100 * stats['success_high']:.1f} %)",
        f"  distance from the base when seen: {format_mean_std(stats['distance'], 0, 'm')}"
        + (f" (median {stats['distance_median']:.0f} m)" if stats["successes"] else "") + ", over the successes",
        f"  time from the entry to the sighting: {format_mean_std(stats['time'], 1, 's')}, over the successes",
        f"  distance from the base, the threats that reached it at 0 m: "
        f"{format_mean_std(stats['distance_all'], 0, 'm')}, over every run",
        f"  time to reach the base unseen: {format_mean_std(stats['time_to_base'], 1, 's')}, over the failures",
        f"  seen by a drone MAPPING: {stats['seen_by']['MAPPING']}, GOING_TO_BASE: {stats['seen_by']['GOING_TO_BASE']}",
        f"  drones in the air when it entered: {format_mean_std(stats['in_air_seen'], 2)} in the successes, "
        f"{format_mean_std(stats['in_air_missed'], 2)} in the failures",
        f"  runs with a dead drone at the end: {stats['runs_with_dead']}",
    ]
    return "\n".join(lines)


def run_job(job: dict) -> dict:
    """One run, in a process of its own. The traceback when it failed, so the other runs go on."""
    try:
        start = time.time()
        record = run_target_scenario(job["system"], job["individual"], job["drones"], job["seed"],
                                     job["threat"], job["transmission_range"])
        record.update(run=job["run"], seed=job["seed"], elapsed=time.time() - start)
        return record
    except Exception:
        return {"run": job["run"], "seed": job["seed"], "error": traceback.format_exc()}


def describe(record: dict) -> str:
    if record["success"]:
        return (f"seen {record['distance_to_base']:.0f} m from the base, {record['time_to_outcome']:.1f} s after "
                f"it entered, by drone {record['detector']} ({record['detector_status']})")
    return f"reached the base unseen after {record['time_to_outcome']:.1f} s"


def run_scenario(parser, args, system: str, drones: int, individual: list, origin: str) -> int:
    """Every run of one system and swarm size. Returns 1 when any run failed."""
    main = system_main(system)
    directory = results_directory(args.results_root, system, args.transmission_range, drones)
    config = {
        "system": system,
        "drones": drones,
        "transmission_range": args.transmission_range,
        "seed": args.seed,
        "entry_window": list(args.entry_time),
        "individual": individual,
        "base_position": list(BASE_POSITION),
        ##### The threat enters on the border of [-w, w] x [-h, h] #####
        "map_half_sides": list(map_half_sides(main)),
        "threat_speed": main.DRONE_SPEED,
        "charging_capacity": main.charging_base_capacity(drones),
        "constants": scenario_constants(main),
    }

    os.makedirs(directory, exist_ok=True)
    config_path = os.path.join(directory, CONFIG_FILE)
    runs_path = os.path.join(directory, RUNS_FILE)
    if args.overwrite:
        for name in (RUNS_FILE, CONFIG_FILE, SUMMARY_FILE):
            if os.path.exists(os.path.join(directory, name)):
                os.remove(os.path.join(directory, name))
    try:
        previous, done = load_runs(directory, repair=True)
    except ValueError as error:
        parser.error(str(error))
    ##### Compared as JSON, the way it is read back #####
    current = json.loads(json.dumps(config))
    if previous is not None and done:
        different = [key for key in current if previous.get(key) != current[key]]
        if different:
            parser.error(f"{directory} holds {len(done)} runs of another scenario (different "
                         f"{', '.join(different)}). Give another --results-root, or --overwrite to replace them")
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)

    half_width, half_height = map_half_sides(main)
    finished = {row["run"] for row in done}
    jobs = []
    for run in range(args.runs):
        if run in finished:
            continue
        seed = args.seed + run
        jobs.append({"system": system, "run": run, "seed": seed, "individual": individual, "drones": drones,
                     "transmission_range": args.transmission_range,
                     "threat": sample_threat(seed, half_width, half_height, tuple(args.entry_time))})

    print(f"\n{system}: {args.runs} runs of {drones} drones, {args.transmission_range:g} m, threat entering in "
          f"[{args.entry_time[0]:g}, {args.entry_time[1]:g}] s")
    print(f"Individual ({origin}): {individual}")
    print(f"Results: {directory}")
    if args.runs - len(jobs):
        print(f"{args.runs - len(jobs)} run(s) already in {RUNS_FILE}, skipped")

    failed = 0
    if jobs:
        workers = args.workers or min(len(jobs), os.cpu_count() or 1)
        print(f"Running {len(jobs)} run(s), {workers} at once ...", flush=True)
        ##### Forked, one process per run: the change scenario.watched makes to main.py never #####
        ##### reaches another run                                                              #####
        context = multiprocessing.get_context("fork")
        with context.Pool(processes=workers, maxtasksperchild=1) as pool:
            for count, record in enumerate(pool.imap_unordered(run_job, jobs), start=1):
                if "error" in record:
                    failed += 1
                    print(f"[{count}/{len(jobs)}] run {record['run']} (seed {record['seed']}) failed:\n"
                          f"{record['error']}", flush=True)
                    continue
                append_row(runs_path, record)
                print(f"[{count}/{len(jobs)}] run {record['run']} (seed {record['seed']}), entered at "
                      f"{record['entry_time']:.0f} s {record['entry_distance']:.0f} m from the base: "
                      f"{describe(record)}, {record['elapsed'] / 60:.1f} min", flush=True)

    config, runs = load_runs(directory)
    text = summary(config, runs)
    with open(os.path.join(directory, SUMMARY_FILE), "w") as f:
        f.write(text + "\n")
    print()
    print(text)
    return 1 if failed else 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Many runs of the target scenario: does the swarm see a threat driving to its base?")
    parser.add_argument("--system", choices=SYSTEMS, nargs="+", required=True,
                        help="which system(s) to run, several to run one after the other")
    parser.add_argument("--runs", type=int, default=NUMBER_OF_RUNS,
                        help="runs of every system and swarm size (default: %(default)s)")
    parser.add_argument("--drones", type=int, nargs="+", default=[NUMBER_OF_DRONES],
                        help="swarm sizes, each in its own directory (default: %(default)s)")
    parser.add_argument("--range", type=float, default=TRANSMISSION_RANGE, dest="transmission_range",
                        help="communication range of the drones, in m (default: %(default)s)")
    parser.add_argument("--entry-time", type=float, nargs=2, default=list(ENTRY_WINDOW), metavar=("MIN", "MAX"),
                        help="the threat enters at a time uniform in [MIN, MAX], in s (default: %(default)s)")
    parser.add_argument("--seed", type=int, default=0,
                        help="run k is seeded with SEED + k, the threat too (default: %(default)s)")
    parser.add_argument("--individual", type=float, nargs="+",
                        help="genes of the individual, in the GENE_BOUNDS order of the system's main.py "
                             "(default: INDIVIDUAL of target_scenario/<system>/individual.py)")
    parser.add_argument("--results-root", default=TARGET_DIR,
                        help="the runs go to <results-root>/<system>/results/<range>/<drones> "
                             "(default: this directory)")
    parser.add_argument("--workers", type=int,
                        help="runs simulated at once (default: one per run, at most one per CPU)")
    parser.add_argument("--overwrite", action="store_true",
                        help="delete the runs already in the directories and run them all again")
    args = parser.parse_args()

    if args.runs < 1:
        parser.error("--runs has to be at least 1")
    if args.entry_time[0] < 0 or args.entry_time[1] < args.entry_time[0]:
        parser.error("--entry-time needs 0 <= MIN <= MAX")
    systems = list(dict.fromkeys(args.system))
    if args.individual is not None and len(systems) > 1:
        parser.error("--individual has the genes of one system, it cannot be used with several --system")
    args.results_root = os.path.abspath(args.results_root)

    ##### Every individual is checked before the first run, not after hours of the others #####
    individuals = {}
    for system in systems:
        if args.individual is not None:
            individual, origin = list(args.individual), "--individual"
        else:
            individual, origin = hand_filled_individual(system), f"target_scenario/{system}/individual.py"
        genes = gene_names(system)
        if len(individual) != len(genes):
            parser.error(f"the individual of {system} ({origin}) has {len(individual)} genes, {system} takes "
                         f"{len(genes)}: {genes}")
        individuals[system] = individual, origin

    status = 0
    for system in systems:
        for drones in dict.fromkeys(args.drones):
            status |= run_scenario(parser, args, system, drones, *individuals[system])
    return status


if __name__ == "__main__":
    sys.exit(main())
