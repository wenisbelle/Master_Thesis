"""
The centralized system: the scenario, the cost and the GA of swarm/main.py, with the
drones of centralized/protocol.py. Every simulation gets a new CentralizedWorld (the
global map, the true state of every drone and the charging scheduler, see world.py).
The drones send nothing to each other: the only messages are the ones of a landed drone
with the base node (since 2026-11-24, recharge_base.py). See README.md.

    python3 -m Analytical.centralized.main --mode train        # GA over the 4 coverage genes
    python3 -m Analytical.centralized.main --mode test
"""

import os
import sys
import random
import logging
import argparse
import multiprocessing
from functools import partial

from gradysim.simulator.handler.timer import TimerHandler
from gradysim.simulator.handler.visualization import VisualizationHandler
from gradysim.simulator.simulation import SimulationConfiguration, SimulationBuilder
from .protocol import drone_protocol_factory, DroneStatus
from .recharge_base import recharge_base_factory, base_node_id, BASE_ANTENNA_ALTITUDE
from .world import CentralizedWorld
from gradysim.simulator.handler.communication import CommunicationHandler, CommunicationMedium

from gradysim.simulator.handler.mobility import (
    DynamicVelocityMobilityConfiguration,
    DynamicVelocityMobilityHandler,
)

from deap import algorithms, base, creator, tools
import numpy as np

how_many_simulations = 0
CORES_TO_USE = 16

##### Scenario, shared by the tuning and the test runs 
SIMULATION_DURATION = 30000
MAP_WIDTH = 100   # cells, 20 m apart: 2000 m x 2000 m centred on (0, 0)
MAP_HEIGHT = 100
NUMBER_OF_DRONES = 3  # used by the test runs, the GA tuning uses TRAINING_DRONE_COUNTS
UNCERTAINTY_RATE = 0.001
VANISHING_UPDATE_TIME = 1.0
##### No radio between the drones in centralized: only the messages of a drone landed on the base with  #####
##### the base node use it, at a distance of 0. Kept so the scripts shared with swarm and egocentric     #####
##### (multiple_runs.py) can set it the same way and file the runs under multiple_runs/<range>/.         #####
TRANSMISSION_RANGE = 200
##### Two MAPPING drones closer than this make a pair decision, the encounter of swarm (README.md). #####
##### Fixed, so the centralized system is the same at every range of the swarm sweep.             #####
ENCOUNTER_RADIUS = 100.0
DRONE_SPEED = 15.0  # cruise speed, m/s. Also the speed limit of the mobility handler
DRONE_MAX_ACCELERATION = 10.0  # horizontal acceleration limit of the mobility handler, m/s^2 (3.0 before 2026-11-24)

##### Fixed protocol parameters, not tuned 
DISCHARGE_RATE = 0.000335  # battery fraction per second. Since 2026-11-26 battery_capacity is doubled to 10000 mAh (protocol.py) with the mass unchanged, so it is half of the 0.00067 measured cruising at 15 m/s with the random air speed (battery plugin body-frame fix, 2026-11-23)
CHARGING_BASE_POSITION = (0.0, 0.0)  # base of the test runs, the GA tuning draws one per run, see sample_base_position
##### A charge lasts RECHARGE_FIXED_TIME + (1 - battery) * RECHARGE_TIME_PER_BATTERY s, with the battery #####
##### the drone lands with (a flat 300 s before 2026-11-27). Given to the drones, and to the base       #####
RECHARGE_FIXED_TIME = 100
RECHARGE_TIME_PER_BATTERY = 500
CHARGING_BASE_CAPACITY = 2  # Nc, the pads of the base. None: int(number_of_drones / 3), see charging_base_capacity. main_test.py sets a fixed value
DISTANCE_BETWEEN_CELLS = 20  # cell spacing, m. Same as the protocol's, needed to put the base on a cell
KERNEL_N_SIGMA = 3  # kernel truncation radius, in sigmas. Above ~3 the cut-off weight is negligible
INITIAL_UNCERTAINTY = 1.0  # uncertainty of every cell at t=0, the first sweep of the map weighs less in the cost
MIN_CHARGE_MARGIN = 0.25  # fraction of battery for going near the base of recharging. The reserve of the scheduler. 0.25 since 2026-11-24 (was 0.20), the same as the egocentric and swarm hand-tuned charge_margin

##### Camera of the drones, the same as the protocol's (GlobalMapMonitor checks it on its first sample). 
##### Only used for the lower bound of the uncertainty, see uncertainty_lower_bound                      
DRONE_ALTITUDE = 50.0
CAMERA_ANGLE = np.pi / 6

##### Cost: eta + dead, both dimensionless and comparable across swarm sizes, see simulation_cost_terms. 
##### With 2000, at 6 drones a dead drone-second costs as much as ~150 s of the whole uncertainty term,    
##### as in the raw cost. At 12 drones it is half of that, a drone is half as big a share of the fleet.  
DEAD_FLEET_PENALTY = 2000.0
COST_TERMS = ("eta", "dead")  # the terms summed into the cost, see simulation_cost_terms. charging is still computed and logged in test mode

##### Weights of the raw cost (integrals of the map uncertainty and of the dead drones), not used in the  
##### cost any more.      
##### UNCERTAINTY_WEIGHT was 0.01 on the 50x50 map at 10 m/s. On 100x100 at 15 m/s the accumulated #####
##### uncertainty of BEST_INDIVIDUAL is 13.9x larger (GA aggregate, 3 seeds x sizes 3/5/7/10), so the  #####
##### weight is divided by it: the uncertainty term keeps its old size next to the penalties.         #####
UNCERTAINTY_WEIGHT = 0.00072          # cost per unit of global uncertainty per simulated second
DEAD_DRONE_PENALTY = 1000.0           # cost per dead drone per simulated second
CHARGING_CONGESTION_PENALTY = 30.0    # K of congestion_penalty_rate, cost per simulated second
CHARGING_CONGESTION_STEEPNESS = 5.0   # beta of congestion_penalty_rate, how fast the cost grows with the share of the swarm above Nc
#COST_TERMS = ("uncertainty", "dead", "charging")

##### How often the global map is assembled and sampled, in simulated seconds. 
GLOBAL_MAP_SAMPLE_INTERVAL = 1.0

##### GA genome layout: (name, low, high), in the order the individual stores them.
##### The genes of swarm that choose where to map, with the same bounds. The energy genes
##### (charging_base_multiplier, a, b, c, charge_margin) are gone: the scheduler of
##### world.py decides the returns, with the fixed reserve MIN_CHARGE_MARGIN.
GENE_BOUNDS = [
    ("base_variance",            0.25,  100.0),   # sigma_0^2 of Eq. (11), in cells^2
    ("alpha_variance_modifier",  0.0,   100.0),   # alpha of Eq. (11)
    ("energy_gamma",             0.10,  100.0),   # gamma of Eq. (14)
    ("distance_between_drone_norm", 10.0, 1000.0),
]

##### GA parameters (mode "train") #####
POPULATION_SIZE = 30  # fewer genes than swarm and egocentric, so a smaller GA
NUMBER_OF_GENERATIONS = 10
CROSSOVER_PROBABILITY = 0.8
MUTATION_PROBABILITY = 0.30
ELITE_SIZE = 1  # best individuals copied unchanged into the next generation
RUNS_PER_EVALUATION = 3  # base locations each individual is evaluated on for every swarm size, drawn again every generation
#TRAINING_DRONE_COUNTS = (3, 5, 7, 10)
#TRAINING_DRONE_COUNTS = (6, 12)
TRAINING_DRONE_COUNTS = tuple(range(5, 13))  # swarm sizes the GA draws from, 5 to 12
DRONE_COUNTS_PER_GENERATION = 3  # different sizes drawn from TRAINING_DRONE_COUNTS every generation, the cost is the mean over them
BASE_POSITION_SIGMA = 333.0  # std deviation of the base around the map centre, m. 3 sigma reaches the map border
GA_LOGBOOK_FILE = "ga_logbook.txt"

##### Test parameters (mode "test") #####
##### NOT TUNED for centralized: the coverage genes of the swarm individual tuned at 200 m
##### (swarm/ga_logs/ga_logbook_200.txt, the BEST_INDIVIDUAL of swarm/main.py). Replace it
##### after a GA run of this system, see default_individual.
BEST_INDIVIDUAL = [94.15558594625281, 93.66581511438385, 30.95779975852564, 292.09101151530143]

##### The GA logbook of this system, range independent: there is no radio. #####
##### When it exists, it is the individual of every run, see default_individual. #####
CENTRALIZED_LOGBOOK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ga_logs", "ga_logbook.txt")


NUMBER_OF_TEST_RUNS = 10
TEST_LOG_DIR = "/logs"
##### Plots. Only makes sense on a single test run, they slow the simulation down #####
ENABLE_MAP_PLOT = False
ENABLE_SIMULATION_PLOT = False


def unpack_individual(individual):
    """
    Maps the flat GA genome onto the protocol's tunable parameters, in the
    order declared by GENE_BOUNDS.
    """
    base_variance, alpha, gamma, drone_norm = individual
    return dict(
        base_variance=base_variance,
        alpha_variance_modifier=alpha,
        energy_gamma=gamma,
        distance_between_drone_norm=drone_norm,
    )


def from_swarm_individual(swarm_individual) -> list:
    """
    The centralized individual with the coverage genes of a swarm individual: the genes of
    GENE_BOUNDS, picked by name from the GENE_BOUNDS of swarm/main.py. Centralized and swarm
    then choose where to map with the same genes.
    """
    from ..swarm.main import GENE_BOUNDS as SWARM_GENE_BOUNDS
    swarm_genes = {name: value for (name, _, _), value in zip(SWARM_GENE_BOUNDS, swarm_individual)}
    return [float(swarm_genes[name]) for name, _, _ in GENE_BOUNDS]


def default_individual(transmission_range: float) -> tuple:
    """
    (individual, where it comes from) of the runs filed under transmission_range, for
    multiple_runs.py. The range does not change the centralized system, only which
    individual runs:
    - the Parameters line of CENTRALIZED_LOGBOOK, when this system was tuned;
    - otherwise the coverage genes of the swarm individual tuned for the range
      (swarm/ga_logs/ga_logbook_<range>.txt), so centralized and swarm map with the same
      genes and differ only in the information and the energy decision.
    Raises ValueError when there is neither.
    """
    ##### The logbook readers of the scripts of Analytical, which is not a package on the path #####
    analytical_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if analytical_dir not in sys.path:
        sys.path.insert(0, analytical_dir)
    from all_tests_distance import best_individual, tuned_individuals, tuned_ranges
    if os.path.exists(CENTRALIZED_LOGBOOK):
        return best_individual(CENTRALIZED_LOGBOOK), CENTRALIZED_LOGBOOK
    swarm_individual = tuned_individuals("swarm", [transmission_range])[transmission_range]
    return (from_swarm_individual(swarm_individual),
            f"coverage genes of {tuned_ranges('swarm')[transmission_range]} (centralized not tuned)")


def sample_base_position(seed: int) -> tuple:
    """
    Position of the recharge base of the training run seeded by seed: a Gaussian
    centred in the middle of the map, with BASE_POSITION_SIGMA, snapped to the
    nearest cell centre, which is the point the drones fly to when going to the
    base. Draws outside the map are drawn again (a truncated Gaussian), clipping
    them would pile the bases up on the border.

    It only depends on the seed, so every individual evaluated on that seed gets
    the same base.
    """
    rng = np.random.default_rng(seed)
    cells = np.array([MAP_WIDTH, MAP_HEIGHT])
    map_center_offset = cells * DISTANCE_BETWEEN_CELLS / 2
    while True:
        cell = np.round((rng.normal(0.0, BASE_POSITION_SIGMA, size=2) + map_center_offset)
                        / DISTANCE_BETWEEN_CELLS)
        if np.all(cell >= 0) and np.all(cell < cells):
            return tuple(float(c) for c in cell * DISTANCE_BETWEEN_CELLS - map_center_offset)


def congestion_penalty_rate(excess: int, number_of_drones: int) -> float:
    """
    Cost per simulated second of having excess drones CHARGING above the base
    capacity: K * (exp(beta * excess / number_of_drones) - 1). It is zero with
    no excess, grows faster than linearly with every extra drone, and the same
    excess costs more in a smaller swarm, where it is a bigger share of it.
    """
    return CHARGING_CONGESTION_PENALTY * (
        np.exp(CHARGING_CONGESTION_STEEPNESS * excess / number_of_drones) - 1.0)


def charging_base_capacity(number_of_drones: int) -> int:
    """
    Nc, the pads of the base: the drones that can charge at once, the others wait
    landed. CHARGING_BASE_CAPACITY when set (main_test.py), else int(number_of_drones / 3).
    """
    if CHARGING_BASE_CAPACITY is not None:
        return CHARGING_BASE_CAPACITY
    return int(number_of_drones/3)


def uncertainty_lower_bound(number_of_drones: int) -> float:
    """
    U*(N) = r * M * A / (2 * N * w * v): the lowest time average of the global
    uncertainty any policy with number_of_drones drones can reach.
    r = UNCERTAINTY_RATE / VANISHING_UPDATE_TIME per second, M cells, A the map
    area in m^2, v = DRONE_SPEED and w = 2 * DRONE_ALTITUDE * tan(CAMERA_ANGLE)
    the strip the camera sees. About 23100 / N in the current scenario. Why, in
    simulation_cost_terms.
    """
    rate = UNCERTAINTY_RATE / VANISHING_UPDATE_TIME
    strip_width = 2.0 * DRONE_ALTITUDE * np.tan(CAMERA_ANGLE)
    area = (MAP_WIDTH * DISTANCE_BETWEEN_CELLS) * (MAP_HEIGHT * DISTANCE_BETWEEN_CELLS)
    cells = MAP_WIDTH * MAP_HEIGHT
    return rate * cells * area / (2.0 * number_of_drones * strip_width * DRONE_SPEED)


class GlobalMapMonitor:
    """
    Assembles and samples the global map of the swarm while the simulation runs.

    The global map is the element-wise minimum of the uncertainty maps of every
    drone: a cell is as well known as the best informed drone believes it to be.
    No drone ever holds this map, each one only knows its own observations plus
    whatever it was told during an encounter, so it cannot be read from a
    protocol at the end of the run. It only exists as a property of the system,
    and it has to be assembled from the outside while the simulation is still
    running.

    accomulated_uncertainty is the integral of the global uncertainty over time,
    in uncertainty*second. eta, its time average over
    uncertainty_lower_bound(number_of_drones), is the uncertainty term of the
    cost, see simulation_cost_terms.

    The status of the swarm is sampled at the same instants, for the penalties:
    accomulated_dead_time is the integral of the number of DEAD drones, in
    drone*second, and accomulated_charging_excess the integral of the number of
    drones CHARGING above nc_charging_base, also in drone*second.
    accomulated_charging_penalty is the integral of congestion_penalty_rate of
    that number, the congestion term of the cost. It is not linear, so it has
    to be accumulated sample by sample.

    Since 2026-11-24 the base has Nc pads (recharge_base.py): a drone that lands
    on a full base waits on the ground, so the drones CHARGING never exceed Nc and
    the congestion term stays 0 (from 3 drones on). Waiting costs through the map
    instead, a waiting drone does not map. accomulated_waiting_time is the integral
    of the drones WAITING, in drone*second, for the reports.
    """

    def __init__(self, simulation, number_of_drones: int, sample_interval: float):
        self.sim = simulation
        self.number_of_drones = number_of_drones
        self.sample_interval = sample_interval
        self.nc_charging_base = charging_base_capacity(number_of_drones)
        self._protocols = None

        self.times = []
        self.uncertainty = []
        self.unvisited = []
        self.accomulated_uncertainty = 0.0
        self.uncertainty_lower_bound = uncertainty_lower_bound(number_of_drones)
        self.map = None
        self.visited = None

        self.dead_drones = []
        self.charging_drones = []
        ##### Drones in the waiting room of the base, see recharge_base.py #####
        self.waiting_drones = []
        self.accomulated_waiting_time = 0.0
        self.accomulated_dead_time = 0.0
        self.accomulated_charging_excess = 0.0
        self.accomulated_charging_penalty = 0.0

    def sample(self, time: float) -> None:
        if self._protocols is None:
            ##### The protocols only exist once the simulation has been         
            ##### initialized, which happens on its first step
            self._protocols = [self.sim.get_node(i).protocol_encapsulator.protocol
                               for i in range(self.number_of_drones)]
            ##### uncertainty_lower_bound uses the camera constants of this module, they #####
            ##### have to be the ones the drones fly with                                #####
            protocol = self._protocols[0]
            if not (np.isclose(protocol.DRONE_ALTITUDE, DRONE_ALTITUDE)
                    and np.isclose(protocol.CAMERA_ANGLE, CAMERA_ANGLE)
                    and protocol.DISTANCE_BETWEEN_CELLS == DISTANCE_BETWEEN_CELLS):
                raise ValueError(
                    f"camera of the protocol (altitude {protocol.DRONE_ALTITUDE}, angle {protocol.CAMERA_ANGLE}, "
                    f"cells {protocol.DISTANCE_BETWEEN_CELLS} m) differs from main.py (altitude {DRONE_ALTITUDE}, "
                    f"angle {CAMERA_ANGLE}, cells {DISTANCE_BETWEEN_CELLS} m)")

        self.map = np.min([p.map[:, :, 0] for p in self._protocols], axis=0)
        self.visited = np.any([p.is_cell_visited > 0 for p in self._protocols], axis=0)

        uncertainty = float(self.map.sum())
        self.accomulated_uncertainty += uncertainty * self.sample_interval

        self.times.append(float(time))
        self.uncertainty.append(uncertainty)
        self.unvisited.append(int(self.visited.size - self.visited.sum()))

        ##### Penalties. A dead drone counts for every sample until the end of #####
        ##### the run, so the earlier it dies the more it costs.                #####
        dead = sum(p.status == DroneStatus.DEAD for p in self._protocols)
        charging = sum(p.status == DroneStatus.CHARGING for p in self._protocols)
        self.accomulated_dead_time += dead * self.sample_interval
        excess = max(0, charging - self.nc_charging_base)
        self.accomulated_charging_excess += excess * self.sample_interval
        self.accomulated_charging_penalty += (congestion_penalty_rate(excess, self.number_of_drones)
                                              * self.sample_interval)

        self.dead_drones.append(dead)
        self.charging_drones.append(charging)
        waiting = sum(p.status == DroneStatus.WAITING for p in self._protocols)
        self.accomulated_waiting_time += waiting * self.sample_interval
        self.waiting_drones.append(waiting)

    @property
    def final_uncertainty(self) -> float:
        return self.uncertainty[-1] if self.uncertainty else float("nan")

    @property
    def unvisited_cells(self) -> int:
        return self.unvisited[-1] if self.unvisited else 0

    @property
    def sampled_time(self) -> float:
        """T of the averages: every sample adds sample_interval to the integrals."""
        return len(self.times) * self.sample_interval

    @property
    def mean_uncertainty(self) -> float:
        return self.accomulated_uncertainty / self.sampled_time if self.times else float("nan")

    @property
    def eta(self) -> float:
        """Mean global uncertainty over its lower bound U*(N), see simulation_cost_terms."""
        return self.mean_uncertainty / self.uncertainty_lower_bound

    @property
    def dead_fleet_share(self) -> float:
        """Share of the fleet time spent DEAD, int(dead) dt / (N T), between 0 and 1."""
        if not self.times:
            return float("nan")
        return self.accomulated_dead_time / (self.number_of_drones * self.sampled_time)


def run_stepped_simulation(simulation, sample_interval: float, observers=()) -> None:
    """
    Runs the simulation one event at a time, calling every observer with the
    current simulated time once per sample_interval.

    step_simulation() is used instead of start_simulation() because the swarm
    level quantities, the global map above all, are not held by any protocol
    and have to be read from the outside, while the run is still going.
    """
    def notify(time):
        for observe in observers:
            observe(time)

    ##### The first step initializes every protocol, only after it the 
    ##### drones have a map to sample.                                    
    running = simulation.step_simulation()
    notify(simulation._current_timestamp)
    if not running:
        return

    next_sample = sample_interval
    while running:
        while running and simulation._current_timestamp < next_sample:
            running = simulation.step_simulation()
        if not running:
            break
        while next_sample <= simulation._current_timestamp:
            notify(next_sample)
            next_sample += sample_interval

    ##### The loop above stops on the event that ends the simulation, so the 
    ##### final state would otherwise be missing from every observer.        
    notify(simulation._current_timestamp)


#### Objective function using simulation
#### GradySim function 
def create_and_run_simulation(individual, mode: str = "train",
                              enable_map_plot: bool = False,
                              enable_simulation_plot: bool = False,
                              sample_interval: float = GLOBAL_MAP_SAMPLE_INTERVAL,
                              observer_factory=None,
                              number_of_drones: int = None,
                              seed: int = None,
                              charging_base_position: tuple = None):
    """
    Runs one simulation with the given individual and returns
    (results_aggregator, global_map): the per drone results filled in by
    finish() and the GlobalMapMonitor sampled during the run. The behavior is
    the same for both modes, the only difference is that "test" writes the
    detailed logs, based on the recorder.py, and may draw the plots. While the train
    is used for the GA optimization.

    The simulation is driven event by event so the global map can be sampled
    every sample_interval seconds, see run_stepped_simulation.

    observer_factory, when given, is called with the built simulation and must
    return a callable observe(time), invoked on every sample next to the global
    map monitor. main_test.py uses it to record the run.

    number_of_drones is the size of the swarm. When None, NUMBER_OF_DRONES is
    read at call time, so main_test.py can still override the module value.

    seed, when given, fixes the scenario: every drone draws its initial
    destination and its wind from its own streams, seeded by (seed, drone id),
    see the protocol's initialize. The same seed gives the same scenario to
    every individual, even after their decisions diverge. The global
    generators are seeded too, for anything else that draws from them. When
    None the run is random.

    charging_base_position is the (x, y) of the recharge base, the drones also
    take off from it. When None, CHARGING_BASE_POSITION is used.
    """
    ##### Configuring global parameter
    global how_many_simulations
    how_many_simulations += 1

    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    if number_of_drones is None:
        number_of_drones = NUMBER_OF_DRONES

    if charging_base_position is None:
        charging_base_position = CHARGING_BASE_POSITION

    ##### Configuring the simulation
    config = SimulationConfiguration(
        duration=SIMULATION_DURATION,
        real_time=False,
    )
    builder = SimulationBuilder(config)

    builder.add_handler(TimerHandler())
    # BatteryPowerPlugin requires DynamicVelocityMobilityHandler for velocity telemetry.
    mobility_config = DynamicVelocityMobilityConfiguration(
        update_rate=0.05,
        max_speed_xy=DRONE_SPEED,
        max_speed_z=10.0,
        max_acc_xy=DRONE_MAX_ACCELERATION,
        max_acc_z=3.0,
        send_telemetry=True,
    )
    builder.add_handler(DynamicVelocityMobilityHandler(mobility_config))
    ##### The drones send nothing to each other, they read the world. The handler only carries the  #####
    ##### messages of a landed drone with the base node (since 2026-11-24), see recharge_base.py     #####
    builder.add_handler(CommunicationHandler(CommunicationMedium(
        transmission_range=TRANSMISSION_RANGE
    )))

    if enable_simulation_plot:
        builder.add_handler(VisualizationHandler())

    results_aggregator = {}
    ##### The global map, the true state of every drone and the scheduler, new for every run. #####
    ##### The scheduler also reads the pads and the waiting room of the base node, world.base, #####
    ##### set below once the simulation is built                                               #####
    world = CentralizedWorld()
    ConfiguredDrone = drone_protocol_factory(
        uncertainty_rate=UNCERTAINTY_RATE,
        vanishing_update_time=VANISHING_UPDATE_TIME,
        number_of_drones=number_of_drones,
        map_width=MAP_WIDTH,
        map_height=MAP_HEIGHT,
        drone_speed=DRONE_SPEED,
        drone_max_acceleration=DRONE_MAX_ACCELERATION,
        recharge_fixed_time=RECHARGE_FIXED_TIME,
        recharge_time_per_battery=RECHARGE_TIME_PER_BATTERY,
        **unpack_individual(individual),
        discharge_rate=DISCHARGE_RATE,
        charging_base_position=charging_base_position,
        min_charge_margin=MIN_CHARGE_MARGIN,
        Nc_charging_base=charging_base_capacity(number_of_drones),
        results_aggregator=results_aggregator,
        world=world,
        encounter_radius=ENCOUNTER_RADIUS,
        mode=mode,
        enable_map_plot=enable_map_plot,
        kernel_n_sigma=KERNEL_N_SIGMA,
        initial_uncertainty=INITIAL_UNCERTAINTY,
        seed=seed
    )

    ##### The drones take off from the recharge base #####
    for _ in range(number_of_drones):
        builder.add_node(ConfiguredDrone, (charging_base_position[0], charging_base_position[1], 0))

    ##### The base is a node (since 2026-11-24), added after the drones so they keep the ids  #####
    ##### 0..number_of_drones-1. It owns the pads and the waiting room, see recharge_base.py  #####
    builder.add_node(recharge_base_factory(charging_base_capacity(number_of_drones), RECHARGE_FIXED_TIME, RECHARGE_TIME_PER_BATTERY, mode=mode),
                     (charging_base_position[0], charging_base_position[1], BASE_ANTENNA_ALTITUDE))

    # Building & starting
    simulation = builder.build()
    ##### The base node itself: the scheduler reads its pads and its waiting room, the reports its waits #####
    recharge_base = simulation.get_node(base_node_id(number_of_drones)).protocol_encapsulator.protocol
    world.base = recharge_base

    global_map = GlobalMapMonitor(simulation, number_of_drones, sample_interval)
    global_map.recharge_base = recharge_base
    ##### Kept with the monitor, so the caller can read what the scheduler did #####
    global_map.world = world
    observers = [global_map.sample]
    if observer_factory is not None:
        observers.append(observer_factory(simulation))

    run_stepped_simulation(simulation, sample_interval, observers)

    return results_aggregator, global_map


def simulation_cost_terms(global_map: GlobalMapMonitor) -> dict:
    """
    The weighted terms of the cost of one simulation, keyed by COST_TERMS. Their
    sum is the value minimized, they are kept apart so the GA can log which one
    drives it.

    eta = mean(U) / U*(N), the uncertainty term:

      U      the global uncertainty, summed over the map. A cell starts at
             INITIAL_UNCERTAINTY and grows by r per second until a drone sees it,
             then restarts from 0: after its first visit it is r times the time
             since the last one. The average starts at t = 0, so the first sweep
             and the first charging wave count.
      U*(N)  r*M*A / (2*N*w*v), the lowest mean any policy with N drones can
             reach (uncertainty_lower_bound). N drones see at most N*w*v m^2 per
             second, so a cell is seen at best once every Tv = A / (N*w*v) s. In
             between, its uncertainty rises from 0 to r*Tv, a sawtooth of mean
             r*Tv/2. Uneven intervals only raise the mean:
             sum(Ti^2) / (2*sum(Ti)) >= mean(Ti) / 2. Battery, base, turns,
             overlap and INITIAL_UNCERTAINTY are left out, so eta >= 1 over a
             long run.

    The raw uncertainty falls as 1/N, like U*. Summed over the swarm sizes of the GA,
    it made small swarms weigh more (6 drones twice as much as 12). eta
    measures each size against what that size could do: a policy x% worse costs
    x% more at any N, and a bad policy does not look good just because it has
    many drones.

    dead = DEAD_FLEET_PENALTY * int(dead) dt / (N*T), the share of the fleet
    time spent DEAD, comparable across sizes as well.

    charging, the congestion penalty, is only logged, it is not in COST_TERMS:
    with the Nc pads of the base it stays 0.
    """
    #return dict(
    #    uncertainty=UNCERTAINTY_WEIGHT * global_map.accomulated_uncertainty,
    #    dead=DEAD_DRONE_PENALTY * global_map.accomulated_dead_time,
    #    charging=global_map.accomulated_charging_penalty,
    #)
    return dict(
        eta=global_map.eta,
        dead=DEAD_FLEET_PENALTY * global_map.dead_fleet_share,
        charging=global_map.accomulated_charging_penalty,
    )


def format_cost_terms(terms: dict) -> str:
    return ", ".join(f"{term}: {terms[term]:.6g}" for term in COST_TERMS)


def evaluate_simulation_cost(results_aggregator, global_map: GlobalMapMonitor,
                             mode: str = "train"):
    """
    Turns the result of the simulation into the single value to be minimized.
    """
    ##### Getting the results of the simulation #####
    ##### The swarm size comes from the run itself, it changes during the tuning #####
    number_of_drones = global_map.number_of_drones
    medium_uncertainty = 0
    for i in range(number_of_drones):
        medium_uncertainty += results_aggregator[i]['accomulated_uncertainty']/number_of_drones

    ##### Penalties, accumulated by the monitor on every sample #####
    terms = simulation_cost_terms(global_map)
    dead_penalty = terms["dead"]
    charging_penalty = terms["charging"]

    ##### Cost for optimization: only the COST_TERMS, the other terms are just logged #####
    total_cost = sum(terms[term] for term in COST_TERMS)

    if mode == "test":
        logging.info(f"Global accomulated uncertainty: {global_map.accomulated_uncertainty}, "
                     f"mean: {global_map.mean_uncertainty}, lower bound U*: {global_map.uncertainty_lower_bound}, "
                     f"eta: {terms['eta']}")
        logging.info(f"Global final uncertainty: {global_map.final_uncertainty}")
        logging.info(f"Global unvisited cells: {global_map.unvisited_cells}")
        logging.info(f"Medium accomulated uncertainty per drone: {medium_uncertainty}")
        logging.info(f"Dead drone time: {global_map.accomulated_dead_time} drone*s "
                     f"({global_map.dead_fleet_share:.6f} of the fleet time), penalty: {dead_penalty}")
        logging.info(f"Charging above Nc: {global_map.accomulated_charging_excess} drone*s, penalty: {charging_penalty}")
        logging.info(f"Cost: {total_cost}")

    return total_cost


########### GA part ##########
def objective_function(individual, seeds, base_positions, drone_counts):
    """
    Returns (fitness, cost_terms): the fitness tuple and the COST_TERMS that add
    up to it, aggregated the same way. evaluate_generation stores the terms on
    the individual, so the logbook can show what the best cost is made of.
    """
    if not is_feasible(individual):
        return (1000000.0,), dict.fromkeys(COST_TERMS, float("nan"))  # Return a large cost for infeasible solutions

    ##### The wind and the initial destinations are random, so a single run is a  #####
    ##### noisy cost: the same individual can go from 52k to 93k. The individual   #####
    ##### is evaluated by the average of RUNS_PER_EVALUATION runs instead.          #####
    ##### The parameters must work for any swarm size, not only one, so this is     #####
    ##### repeated for every size in drone_counts, the DRONE_COUNTS_PER_GENERATION   #####
    ##### sizes of TRAINING_DRONE_COUNTS drawn for the generation, and the averages  #####
    ##### are averaged. Both terms are normalized per swarm size                    #####
    ##### (simulation_cost_terms), so every size weighs the same.                   #####
    ##### Run r uses seeds[r] and base_positions[r], the same for every individual #####
    ##### of a generation (common random numbers), so cost differences come from   #####
    ##### the parameters, not from the wind, start positions or base each          #####
    ##### individual happened to get. The base of run r is also the same for every #####
    ##### swarm size, every size is tested in the same RUNS_PER_EVALUATION places.  #####
    run_costs = {}
    average_costs = {}
    average_terms = {}
    for number_of_drones in drone_counts:
        costs = []
        terms = []
        for r in range(RUNS_PER_EVALUATION):
            results_aggregator, global_map = create_and_run_simulation(
                individual, mode="train", number_of_drones=number_of_drones,
                seed=seeds[r] + number_of_drones,
                charging_base_position=base_positions[r])
            costs.append(evaluate_simulation_cost(results_aggregator, global_map, mode="train"))
            terms.append(simulation_cost_terms(global_map))
        run_costs[number_of_drones] = costs
        average_costs[number_of_drones] = float(np.mean(costs))
        average_terms[number_of_drones] = {term: float(np.mean([t[term] for t in terms]))
                                           for term in COST_TERMS}
    total_cost = float(np.mean([average_costs[n] for n in drone_counts]))
    ##### Same aggregation as total_cost, term by term, so the terms add up to it #####
    cost_terms = {term: float(np.mean([average_terms[n][term] for n in drone_counts]))
                  for term in COST_TERMS}

    ##### Single print, the evaluations run in parallel and the lines would interleave #####
    print(f"Individual: {individual}\n"
          + "".join(f"{n} drones, cost of each run: {run_costs[n]}, average: {average_costs[n]} "
                    f"({format_cost_terms(average_terms[n])})\n"
                    for n in drone_counts)
          + f"Variable to be minimized: {total_cost} ({format_cost_terms(cost_terms)})")
    print(f"Total number of simulations: {how_many_simulations}")

    return (total_cost,), cost_terms

def is_feasible(individual):
    """Every gene has to stay inside its own GENE_BOUNDS range."""
    if len(individual) != len(GENE_BOUNDS):
        return False
    for value, (_, low, high) in zip(individual, GENE_BOUNDS):
        if not (low <= value <= high):
            return False
    return True


def run_training():
    """
    Tunes the protocol parameters with a GA. Every individual is evaluated by
    a full simulation, so the evaluations run in parallel and the protocol
    keeps its per-routine logs disabled.
    """
    ### Defining the GA ###
    creator.create("FitnessMin", base.Fitness, weights=(-1.0,)) ## Minimize the accomulated uncertainty
    creator.create("Individual", list,  fitness=creator.FitnessMin) ## individual

    toolbox = base.Toolbox()

    ##### Each gene is drawn inside its own range, they are not commensurable #####
    def random_individual():
        return creator.Individual(random.uniform(low, high) for _, low, high in GENE_BOUNDS)

    toolbox.register("individual", random_individual)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)

    ##### Mutation step scaled per gene, a single sigma would be meaningless #####
    mutation_sigmas = [(high - low) * 0.1 for _, low, high in GENE_BOUNDS]

    toolbox.register("evaluate", objective_function)
    LOW  = [low  for _, low, high in GENE_BOUNDS]
    HIGH = [high for _, low, high in GENE_BOUNDS]
    toolbox.register("mate", tools.cxSimulatedBinaryBounded, low=LOW, up=HIGH, eta=15)
    toolbox.register("mutate", tools.mutPolynomialBounded, low=LOW, up=HIGH, eta=20,
                     indpb=1.0 / len(GENE_BOUNDS))

    ##### The Gaussian mutation can push a gene out of its GENE_BOUNDS range. Such an #####
    ##### individual would cost 1e6 in objective_function and be thrown away, the     #####
    ##### mutation wasted. Clamping it back keeps every individual valid.             #####
    def clamp_to_bounds(mutate):
        def wrapper(*args, **kwargs):
            offspring = mutate(*args, **kwargs)
            for child in offspring:
                for k, (_, low, high) in enumerate(GENE_BOUNDS):
                    child[k] = min(max(child[k], low), high)
            return offspring
        return wrapper

    toolbox.decorate("mutate", clamp_to_bounds)
    toolbox.register("select", tools.selTournament, tournsize=3)

    ### Parallelization
    ##### Forked explicitly: the workers have to inherit the module constants main() may have #####
    ##### changed. A spawned worker would import them again with their default values.        #####
    pool = multiprocessing.get_context("fork").Pool(processes=CORES_TO_USE)
    toolbox.register("map", pool.map)

    pop = toolbox.population(n=POPULATION_SIZE)
    hof = tools.HallOfFame(1)
    stats = tools.Statistics(lambda ind: ind.fitness.values)
    stats.register("avg", np.mean)
    stats.register("std", np.std)
    stats.register("min", np.min)
    stats.register("max", np.max)

    ##### min_<term> columns: the COST_TERMS of the individual that scored min, #####
    ##### they add up to it. They show which term the GA is actually fighting.  #####
    min_term_fields = [f"min_{term}" for term in COST_TERMS]
    log = tools.Logbook()
    log.header = ["gen", "nevals"] + stats.fields + min_term_fields

    def evaluate_generation(gen, population):
        ##### New scenarios every generation, shared by all its individuals (see    #####
        ##### objective_function). Everyone is re-evaluated, elites included, so a  #####
        ##### lucky score from an earlier generation does not stick.                 #####
        seeds = [random.randrange(2**31) for _ in range(RUNS_PER_EVALUATION)]
        base_positions = [sample_base_position(seed) for seed in seeds]
        drone_counts = sorted(random.sample(TRAINING_DRONE_COUNTS, DRONE_COUNTS_PER_GENERATION))
        print(f"Generation {gen} drone counts: {drone_counts}, seeds: {seeds}, base positions: {base_positions}")
        evaluations = toolbox.map(partial(toolbox.evaluate, seeds=seeds, base_positions=base_positions,
                                          drone_counts=drone_counts),
                                  population)
        for ind, (fit, cost_terms) in zip(population, evaluations):
            ind.fitness.values = fit
            ind.cost_terms = cost_terms
        hof.update(population)
        best = tools.selBest(population, 1)[0]
        log.record(gen=gen, nevals=len(population), **stats.compile(population),
                   **{field: best.cost_terms[term] for field, term in zip(min_term_fields, COST_TERMS)})
        print(log.stream)

    ##### Own loop instead of eaSimple: eaSimple has no elitism and only evaluates #####
    ##### changed individuals, so with a noisy cost it keeps old lucky scores.     #####
    try:
        evaluate_generation(0, pop)
        for gen in range(1, NUMBER_OF_GENERATIONS + 1):
            elites = [toolbox.clone(ind) for ind in tools.selBest(pop, ELITE_SIZE)]
            offspring = algorithms.varAnd(toolbox.select(pop, len(pop) - ELITE_SIZE), toolbox,
                                          CROSSOVER_PROBABILITY, MUTATION_PROBABILITY)
            pop = elites + offspring
            evaluate_generation(gen, pop)
    finally:
        pool.close()
        pool.join()

    print("=== Final Results ===")
    print(log)

    ##### The Hall of Fame compares costs measured on different seeds, so it keeps #####
    ##### the luckiest evaluation. The best of the last generation was measured on #####
    ##### the same seeds as its competitors, and survived several re-evaluations.  #####
    final_best = tools.selBest(pop, 1)[0]

    with open(GA_LOGBOOK_FILE, "w") as f:
        # Use str(log) to get the Logbook content as a string
        f.write(str(log))
        f.write("\n\n=== Best Individual of the Last Generation ===\n")
        f.write(f"Fitness: {final_best.fitness.values[0]}\n")
        f.write(f"Cost terms: {format_cost_terms(final_best.cost_terms)}\n")
        for (name, _, _), value in zip(GENE_BOUNDS, final_best):
            f.write(f"{name}: {value}\n")
        f.write(f"Parameters: {list(final_best)}\n")

    print("=== Best Individual of the Last Generation ===")
    print(f"Fitness: {final_best.fitness.values[0]}")
    print(f"Cost terms: {format_cost_terms(final_best.cost_terms)}")
    print(f"Parameters: {final_best}\n")

    print("=== Top Best Individuals ===")
    for rank, individual in enumerate(hof):
        print(f"Rank {rank + 1}:")
        print(f"Fitness: {individual.fitness.values[0]}")
        print(f"Cost terms: {format_cost_terms(individual.cost_terms)}")
        print(f"Parameters: {individual}\n")


def run_test():
    """
    Repeats the simulation with the individual already tuned, writing the
    detailed logs so the results can be analyzed.
    """
    os.makedirs(TEST_LOG_DIR, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        filename=os.path.join(TEST_LOG_DIR, "simulation.log"),
        filemode='w',
        #format='%(asctime)s - %(levelname)s - %(message)s'
        format='%(message)s'
    )

    costs = []
    for run in range(NUMBER_OF_TEST_RUNS):
        logging.info(f"##### Run {run + 1} of {NUMBER_OF_TEST_RUNS} #####")

        results_aggregator, global_map = create_and_run_simulation(
            BEST_INDIVIDUAL,
            mode="test",
            enable_map_plot=ENABLE_MAP_PLOT,
            enable_simulation_plot=ENABLE_SIMULATION_PLOT
        )
        cost = evaluate_simulation_cost(results_aggregator, global_map, mode="test")
        costs.append(cost)

        print(f"Global map: {global_map.final_uncertainty:.1f} final uncertainty, "
              f"{global_map.unvisited_cells} cells never seen by the swarm")

        print(f"Run {run + 1}/{NUMBER_OF_TEST_RUNS}. Variable to be minimized: {cost}")

    print("=== Test Results ===")
    print(f"Individual: {BEST_INDIVIDUAL}")
    print(f"Runs: {NUMBER_OF_TEST_RUNS}")
    print(f"Mean cost: {np.mean(costs)}")
    print(f"Standard deviation: {np.std(costs)}")
    print(f"Min cost: {np.min(costs)}")
    print(f"Max cost: {np.max(costs)}")

    logging.info(f"Mean cost: {np.mean(costs)}, standard deviation: {np.std(costs)}")


def main():
    global ENCOUNTER_RADIUS, GA_LOGBOOK_FILE
    parser = argparse.ArgumentParser(description="Centralized coordination protocol: global map, true "
                                                 "state of every drone, central charging scheduler")
    parser.add_argument("--mode", choices=["train", "test"], default="train",
                        help="train tunes the parameters with the GA, "
                             "test repeats the simulation with the tuned individual")
    parser.add_argument("--encounter-radius", type=float, default=ENCOUNTER_RADIUS,
                        help="distance under which two MAPPING drones make a pair decision, in m "
                             "(default: %(default)s)")
    parser.add_argument("--logbook", default=GA_LOGBOOK_FILE,
                        help="file the GA logbook is written to in train mode. Move it to "
                             "centralized/ga_logs/ga_logbook.txt to make it the default individual "
                             "of multiple_runs.py (default: %(default)s)")
    args = parser.parse_args()

    ##### Module constants, read when each simulation is built. The GA workers are #####
    ##### forked after this point (see run_training), so they get these values too. #####
    ENCOUNTER_RADIUS = args.encounter_radius
    GA_LOGBOOK_FILE = args.logbook
    print(f"Mode: {args.mode}, encounter radius: {ENCOUNTER_RADIUS:g} m, logbook: {GA_LOGBOOK_FILE}")

    if args.mode == "train":
        run_training()
    else:
        run_test()


if __name__ == "__main__":
    main()
