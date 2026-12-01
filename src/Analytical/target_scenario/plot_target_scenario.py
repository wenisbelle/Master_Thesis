"""
Plots the runs of multiple_runs_target.py, every system against the number of drones:

(a) the success rate, the share of the runs where a drone camera saw the threat before it
    reached the base, with its 95% Wilson interval;
(b) how far from the base the threat was seen: the mean (point) and one standard deviation
    around it (bar), over the runs where it was seen. --failures-as-zero takes every run
    instead, a threat that reached the base at 0 m. The grey band is where the threats enter,
    1000 m (middle of a side) to 1414 m (a corner) from the base.

    python3 Analytical/target_scenario/plot_target_scenario.py                       # every system and size found, 200 m
    python3 Analytical/target_scenario/plot_target_scenario.py --system swarm naive --drones 6 12
    python3 Analytical/target_scenario/plot_target_scenario.py --save target_200.pdf target_200.png
    python3 Analytical/target_scenario/plot_target_scenario.py --results-root /tmp/smoke

It reads <results-root>/<system>/results/<range>/<drones>/runs.csv, written by
multiple_runs_target.py with the same --range. A system without runs for a size is left out
there. The numbers behind the points are printed too.
"""

import os
import sys
import argparse

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from multiple_runs_target import (TARGET_DIR, ANALYTICAL_DIR, TRANSMISSION_RANGE, RESULTS_DIRECTORY, RUNS_FILE,
                                  results_directory, load_runs, statistics, format_mean_std)
from scenario import SYSTEMS

##### The styles of plot_multiple_runs.py, so a system looks the same in every figure #####
if ANALYTICAL_DIR not in sys.path:
    sys.path.append(ANALYTICAL_DIR)
from plot_multiple_runs import SYSTEM_STYLES, GRID

##### Horizontal shift between the systems at one swarm size, so the bars do not overlap #####
DODGE = 0.12
ENTRY_BAND_COLOR = "0.9"


def found_drones(results_root: str, systems: list, transmission_range: float) -> list:
    """Every swarm size with runs of at least one of the systems."""
    sizes = set()
    for system in systems:
        directory = os.path.join(results_root, system, RESULTS_DIRECTORY, f"{transmission_range:g}")
        if os.path.isdir(directory):
            sizes.update(int(name) for name in os.listdir(directory)
                         if name.isdigit() and os.path.exists(os.path.join(directory, name, RUNS_FILE)))
    return sorted(sizes)


def gather(results_root: str, systems: list, transmission_range: float, sizes: list) -> dict:
    """statistics() of every (system, size) with runs."""
    table = {}
    for system in systems:
        for drones in sizes:
            directory = results_directory(results_root, system, transmission_range, drones)
            if not os.path.exists(os.path.join(directory, RUNS_FILE)):
                continue
            config, runs = load_runs(directory)
            if runs:
                table[system, drones] = statistics(runs), config
    return table


def plot(table: dict, systems: list, sizes: list, transmission_range: float, failures_as_zero: bool):
    fig, (ax_rate, ax_distance) = plt.subplots(1, 2, figsize=(10, 4.6))
    ##### Room for the legend above the panels (no "outside" legend before matplotlib 3.7) #####
    fig.subplots_adjust(top=0.78, wspace=0.28)
    distance_key = "distance_all" if failures_as_zero else "distance"
    drawn = [system for system in systems if any((system, drones) in table for drones in sizes)]

    for k, system in enumerate(drawn):
        style = SYSTEM_STYLES[system]
        offset = (k - (len(drawn) - 1) / 2) * DODGE
        points = [(i + offset, table[system, drones][0]) for i, drones in enumerate(sizes) if (system, drones) in table]
        x = np.array([p[0] for p in points])
        stats = [p[1] for p in points]
        common = dict(color=style["color"], ls=style["ls"], marker=style["marker"], ms=8, lw=1.5, capsize=4,
                      elinewidth=1.2, markeredgecolor="white", markeredgewidth=0.8)

        rate = np.array([100 * s["success_rate"] for s in stats])
        low = np.array([100 * s["success_low"] for s in stats])
        high = np.array([100 * s["success_high"] for s in stats])
        ax_rate.errorbar(x, rate, yerr=[rate - low, high - rate], **common)

        mean = np.array([s[distance_key][0] for s in stats])
        std = np.array([s[distance_key][1] for s in stats])
        valid = np.isfinite(mean)
        ax_distance.errorbar(x[valid], mean[valid], yerr=std[valid], **common)

    ##### Where the threats enter: the border, from the middle of the nearest side to a corner #####
    half_width, half_height = next(iter(table.values()))[1]["map_half_sides"]
    entry_near, entry_far = min(half_width, half_height), float(np.hypot(half_width, half_height))
    ##### Named in the legend, a label inside the band would sit under the bars #####
    ax_distance.axhspan(entry_near, entry_far, color=ENTRY_BAND_COLOR, zorder=0, lw=0)

    for ax in (ax_rate, ax_distance):
        ax.set_xticks(range(len(sizes)), [str(drones) for drones in sizes])
        ax.set_xlim(-0.5, len(sizes) - 0.5)
        ax.set_xlabel("drones")
        ax.grid(axis="y", **GRID)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    ##### A little room below 0 and above 100, so a point there is not cut in half #####
    ax_rate.set_ylim(-3, 103)
    ax_rate.set_yticks(range(0, 101, 20))
    ax_rate.set_ylabel("threats seen before the base (%)")
    ax_rate.set_title("(a) success rate, 95% Wilson interval", fontsize=10, loc="left")
    ax_distance.set_ylim(-0.02 * entry_far, entry_far * 1.05)
    ax_distance.set_ylabel("distance from the base when seen (m)")
    ax_distance.set_title("(b) where it was seen, mean ± std, "
                          + ("unseen = 0 m" if failures_as_zero else "seen runs"),
                          fontsize=10, loc="left")

    runs = sorted({stats["runs"] for stats, _ in table.values()})
    runs_text = f"{runs[0]} runs per point" if len(runs) == 1 else f"{runs[0]}-{runs[-1]} runs per point"
    handles = [Line2D([], [], color=SYSTEM_STYLES[s]["color"], ls=SYSTEM_STYLES[s]["ls"], lw=1.5,
                      marker=SYSTEM_STYLES[s]["marker"], ms=8, markeredgecolor="white") for s in drawn]
    handles.append(Patch(color=ENTRY_BAND_COLOR))
    labels = drawn + [f"threat enters ({entry_near:.0f}-{entry_far:.0f} m)"]
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=len(labels), frameon=False,
               title=f"Target scenario, {transmission_range:g} m, {runs_text}")
    return fig


def print_table(table: dict, systems: list, sizes: list) -> None:
    print(f"{'system':<12} {'drones':>6} {'runs':>5}  {'success':>22}  {'distance seen (m)':>18}  "
          f"{'time to see (s)':>16}  {'distance, all (m)':>18}")
    for drones in sizes:
        for system in systems:
            if (system, drones) not in table:
                continue
            s, _ = table[system, drones]
            print(f"{system:<12} {drones:>6} {s['runs']:>5}  {100 * s['success_rate']:>6.1f} % "
                  f"[{100 * s['success_low']:>5.1f}, {100 * s['success_high']:>5.1f}]  "
                  f"{format_mean_std(s['distance']):>18}  {format_mean_std(s['time'], 1):>16}  "
                  f"{format_mean_std(s['distance_all']):>18}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Success rate and distance of the target scenario runs")
    parser.add_argument("--system", choices=SYSTEMS, nargs="+", default=list(SYSTEMS),
                        help="systems to draw (default: every one with runs)")
    parser.add_argument("--drones", type=int, nargs="+",
                        help="swarm sizes to draw (default: every size with runs)")
    parser.add_argument("--range", type=float, default=TRANSMISSION_RANGE, dest="transmission_range",
                        help="communication range of the runs, in m (default: %(default)s)")
    parser.add_argument("--results-root", default=TARGET_DIR,
                        help="where multiple_runs_target.py wrote them (default: this directory)")
    parser.add_argument("--failures-as-zero", action="store_true",
                        help="(b) over every run, a threat that reached the base at 0 m")
    parser.add_argument("--save", nargs="+", metavar="PATH",
                        help="files to save the figure to, the extension gives the format (pdf, png, svg)")
    parser.add_argument("--no-show", action="store_true", help="do not open the figure window")
    args = parser.parse_args()

    results_root = os.path.abspath(args.results_root)
    systems = list(dict.fromkeys(args.system))
    sizes = sorted(set(args.drones)) if args.drones else found_drones(results_root, systems, args.transmission_range)
    table = gather(results_root, systems, args.transmission_range, sizes)
    if not table:
        parser.error(f"no runs of {', '.join(systems)} at {args.transmission_range:g} m in "
                     f"{results_root}/<system>/{RESULTS_DIRECTORY}/{args.transmission_range:g}/<drones>")
    ##### Only the sizes some system has #####
    sizes = [drones for drones in sizes if any((system, drones) in table for system in systems)]

    print_table(table, systems, sizes)
    fig = plot(table, systems, sizes, args.transmission_range, args.failures_as_zero)
    for path in args.save or []:
        fig.savefig(path, bbox_inches="tight")
        print(f"{path}: saved")
    if not args.no_show:
        plt.show()
    return 0


if __name__ == "__main__":
    sys.exit(main())
