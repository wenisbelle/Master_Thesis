# target_scenario: does the swarm see a threat on its way to the base?

Each of the four systems (`naive`, `egocentric`, `swarm`, `centralized`) does its usual
persistent mapping, with the recharge base **in the middle of the map**. At a random time a
threat enters the map through its border and drives straight to the base, on the ground, at the
cruise speed of the drones. The run is a **success** when the camera of a drone sees the threat
before it reaches the base. The run stops at the outcome, and records how long it took and how far
from the base the threat was stopped. A threat that reaches the base unseen is a **failure**, and
it is recorded too.

Written on 2026-11-28.

## Files

| Path | What it is |
|---|---|
| `<system>/individual.py` | `INDIVIDUAL`, the genes the system runs with, **filled in by hand** (hand-tuned or copied from a GA logbook). Pre-filled with `HAND_TUNED_INDIVIDUAL` of `Analytical/<system>/main_test.py` as of 2026-11-28 |
| `<system>/results/<range>/<drones>/` | The runs: `runs.csv` (one line per run), `config.json`, `summary.txt` |
| `threat.py` | The threat node, where it enters (`sample_threat`), the camera test (`camera_sees`) and `ThreatTracker`, which decides the outcome |
| `scenario.py` | One run on one system (`run_target_scenario`) |
| `multiple_runs_target.py` | Many runs of one or more systems and swarm sizes, in parallel. It resumes after an interruption |
| `run_all_target_scenarios.py` | The whole sweep, every system on every size and range, and a table comparing them (`scenarios_summary.txt`) |
| `plot_target_scenario.py` | (a) the success rate with its 95% Wilson interval and (b) the distance from the base when seen, mean ± std, for every system against the number of drones |

## Running

From `src/`, with gradysim importable (it already is in the container; on the host:
`export PYTHONPATH=$PWD:$PWD/gradys-sim-nextgen`):

```
python3 Analytical/target_scenario/run_all_target_scenarios.py                 # 4 systems x 6, 12 drones x 1000 runs, 200 m
python3 Analytical/target_scenario/multiple_runs_target.py --system swarm --drones 12 --runs 1000
python3 Analytical/target_scenario/plot_target_scenario.py --save target_200.pdf
```

A smoke test (short warm-up, a few runs, written to a scratch directory):

```
python3 Analytical/target_scenario/run_all_target_scenarios.py --drones 3 6 --runs 3 \
    --entry-time 300 500 --results-root /tmp/target_smoke
python3 Analytical/target_scenario/plot_target_scenario.py --results-root /tmp/target_smoke
```

Every script takes `--help`. The defaults are 1000 runs, 200 m (the range of the latest
hand-tuned runs), 6 and 12 drones for the sweep, and an entry time uniform in [6000, 16000] s.

**After changing an individual, run with `--overwrite`.** A results directory refuses runs of
another scenario: another individual, entry window, seed, or constants of `main.py`
(`SCENARIO_CONSTANTS` in `multiple_runs_target.py`). Runs already in `runs.csv` are skipped, so
an interrupted sweep restarts with the same command, and `--runs 2000` after `--runs 1000` only
runs the new ones.

## How a run goes

1. **The swarm.** It is `Analytical/<system>/main.py`'s own `create_and_run_simulation`, with the
   constants, protocol and base node of that system **as they are now**. Nothing is copied, so a
   change to a system reaches this scenario at once (unlike `expanding_testing`). The base is at
   (0, 0), the centre of cell (50, 50). The drones take off from it at t = 0 and the run is
   seeded with `--seed + k`, as in `multiple_runs.py`.
2. **The threat** is one more gradysim node, added after the drones and the base, so their ids
   do not change. It waits on the border until its entry time and is invisible until then. Then it
   drives to the base in a straight line at `DRONE_SPEED` (15 m/s), at z = 0. The mobility
   handler takes 1.5 s to bring it to that speed, as it does for the drones. It ignores the radio
   and sends nothing. The drones do not know it exists and do not react to it.
3. **Seen.** On every camera tick of a drone (every 1 s, only while it is MAPPING or
   GOING_TO_BASE: a drone on the base or DEAD does not look), the threat is tested against the
   drone's own camera, the `CameraHardware(CameraConfiguration(100, 30, 180, 0))` every protocol
   builds. That is a cone looking down with a 30° half angle and 100 m of reach, from the drone's
   real 3D position. At the 50 m cruise altitude it is the 28.9 m disk the protocol marks as seen on
   the map. (gradysim's `take_picture` cannot be called: it reads `mobility.nodes`, which
   `DynamicVelocityMobilityHandler` does not have, so `camera_sees` repeats its geometry.)
4. **Outcome.** The run stops at the first sighting (`seen`) or when the threat reaches the base
   (`reached_base`, checked every 0.1 s, so it is at most 1.5 m past it). `finish()` of every node
   runs as at the end of a normal run.

How the threat gets into the run (`scenario.watched`): for the length of one run, in the worker's
own process, three names of the system's `main` module are swapped:
- `SimulationBuilder`: `build()` adds the threat and stops the simulation at the outcome;
- `drone_protocol_factory`: the drone class is subclassed, so its `camera_routine` also tests for
  the threat;
- the constants `TRANSMISSION_RANGE` and `SIMULATION_DURATION`, set per run. The duration is only
  a cap: entry + drive to the base + 120 s.

A run that ends without an outcome is an error, not a failure. So is a run in which no camera tick
reached the tracker, which would mean a system no longer builds its drones through
`drone_protocol_factory`. Either way the problem cannot quietly turn into a 0% success rate.

## Choices made without asking (change them if they do not fit)

- **Entry time uniform in [6000, 16000] s** (`ENTRY_WINDOW`, `--entry-time`). All drones take
  off full at t = 0, so the first return wave is a transient. In the hand-tuned 200 m runs
  (2026-11-28), the drones on the ground settle by 6000–7000 s with 12 drones (naive and
  egocentric by 6000 s, swarm by 7000 s, from 3.2 to 2.5 on the ground). With 6 drones the
  swarm keeps charging in waves 2800–3000 s apart, all the way through 40,000 s. The 10,000 s
  window spans more than 3 of them, so the threat meets every phase of the wave.
- **Entry point uniform along the perimeter** of the 2000 m square, so 1000 m (middle of a side)
  to 1414 m (a corner) from the base. The drive takes 67–95 s.
- **Run k has the same threat on every system**: entry time and point come from a stream seeded
  by (seed, 7777777), apart from the drones' (seed, drone id) streams. The systems are compared on
  the same scenarios, with the same wind seeds.
- **Distance for a failure is 0 m**: the threat was not stopped, it got to the base. The summary
  and the plot report the distance over the successes. `--failures-as-zero` in the plot, and the
  last column of the tables, use every run instead.
- **One individual per system, for every range and size.** The hand-tuned individuals do not
  depend on the range. The other constants (naive's `RETURN_BATTERY_THRESHOLD`, centralized's
  `MIN_CHARGE_MARGIN`, Nc = `CHARGING_BASE_CAPACITY` = 2, ...) are the ones in each `main.py`.
- **The results stay next to the individual**, in `<system>/results/`. `runs.csv` is ignored
  by git (`*.csv`), like the `run_*.pkl` of `multiple_runs.py`. `config.json` and `summary.txt`
  are not.

## runs.csv

One line per run (`FIELDS` in `multiple_runs_target.py`):

| Column | Meaning |
|---|---|
| `run`, `seed` | Run k, seeded with `--seed + k` |
| `entry_time`, `entry_x`, `entry_y`, `entry_distance` | When and where the threat entered, and how far that is from the base |
| `outcome`, `success` | `seen` (1) or `reached_base` (0) |
| `outcome_time`, `time_to_outcome` | When it was decided, and how long after the entry |
| `distance_to_base`, `threat_x`, `threat_y` | Where the threat was stopped (0 m when it reached the base) |
| `detector`, `detector_status`, `detector_x/y/z` | The drone that saw it, MAPPING or GOING_TO_BASE, and where it was (empty for a failure) |
| `mapping_at_entry` ... `dead_at_entry` | The drones in each status when the threat entered |
| `global_uncertainty_at_entry` | Global uncertainty then, the quantity of `GlobalMapMonitor` |
| `dead_at_end`, `elapsed` | Dead drones when the run stopped, and the wall time of the run |

## Cost

A run costs its warm-up: the swarm maps for 11,000 s on average before the threat enters, and
the threat itself lasts at most 95 s. Measured on 2026-11-28 on the laptop (i7-10870H):
- With 12 drones, a run costs about 0.05–0.06 s of CPU per simulated second once the swarm has
  spread out, and 0.12 s in the first 100 s. That is about 10 min per run, and roughly 160
  CPU-hours for 1000 runs.
- 6 drones cost about half of that.
- The whole default sweep (4 systems × 6 and 12 drones × 1000 runs) is roughly 1000 CPU-hours.
- A narrower window cuts it in proportion: `--entry-time 6000 10000` averages 8000 s of warm-up
  instead of 11,000 s.

The laptop only gains about 2× in throughput from 12 runs at once, while one run alone is 6×
faster than each of 12 at once. So run the full sweep on the server. The threat node adds about
3% to a run: 12 drones, 35.6 s for the 351 s that run lasted, against about 34.7 s for the same
351 s of the run without it.
