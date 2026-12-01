"""
One run of the target scenario on one of the four Analytical systems: the persistent mapping of
the system, with its recharge base in the middle of the map, and a threat (threat.py) that enters
through the border at a random time and drives to the base. The run ends when a drone camera sees
the threat or when it reaches the base.

The systems are not copied: the run is Analytical/<system>/main.py's own create_and_run_simulation,
with its constants, protocol and base node as they are today. watched() changes three names of that
module for the length of the run, and nothing in the systems' files:
- SimulationBuilder: build() adds the threat node after the drones and the base, so they keep
  their ids (the drones 0..n-1, the base n), and the simulation it returns stops as soon as the
  run is decided;
- drone_protocol_factory: the drone class it returns is subclassed, its camera routine also asks
  the tracker whether the drone sees the threat. The camera only runs while the drone is MAPPING
  or GOING_TO_BASE, a drone on the base or DEAD does not look;
- nothing else: run_stepped_simulation, the monitor and the drones' decisions are untouched.

Each run of multiple_runs_target.py runs in a process of its own, forked, so the change never
outlives the run. watched() puts the names back anyway, for runs made in the same process.
"""

import math
import contextlib
import importlib
import traceback

from threat import ThreatTracker, threat_protocol_factory, THREAT_ALTITUDE

SYSTEMS = ("naive", "egocentric", "swarm", "centralized")
##### The base is always in the middle of the map, the centre of cell (50, 50) on the 100 cell map #####
BASE_POSITION = (0.0, 0.0)
##### The run stops by itself at the outcome. The duration is only a cap: the entry, plus the #####
##### drive to the base at full speed, plus this much                                            #####
DURATION_SLACK = 120.0


def system_main(system: str):
    return importlib.import_module(f"Analytical.{system}.main")


def map_half_sides(main) -> tuple:
    """Half the width and height of the map in m, centred on (0, 0) as in the protocols."""
    return (main.MAP_WIDTH * main.DISTANCE_BETWEEN_CELLS / 2,
            main.MAP_HEIGHT * main.DISTANCE_BETWEEN_CELLS / 2)


@contextlib.contextmanager
def watched(main, tracker: ThreatTracker, threat_class, threat_position: tuple):
    """main builds its next simulations with the threat in, and with the drone cameras watched."""
    original_builder = main.SimulationBuilder
    original_factory = main.drone_protocol_factory

    class TargetScenarioBuilder(original_builder):
        def build(self):
            ##### Last node: the drones and the base keep their ids #####
            tracker.threat_id = self.add_node(threat_class, threat_position)
            simulation = super().build()
            tracker.attach(simulation)
            step = simulation.step_simulation

            def step_until_decided():
                running = step()
                if running and tracker.outcome is not None:
                    ##### As at the end of the duration: every node's finish() runs #####
                    simulation._finalize_simulation()
                    return False
                return running

            simulation.step_simulation = step_until_decided
            return simulation

    def watched_factory(*args, **kwargs):
        drone_class = original_factory(*args, **kwargs)

        class WatchedDrone(drone_class):
            def camera_routine(self):
                super().camera_routine()
                ##### The simulator would swallow the exception and end the run, the tracker keeps it #####
                try:
                    tracker.camera_tick(self)
                except Exception:
                    tracker.error = traceback.format_exc()
                    raise

        WatchedDrone.__name__ = WatchedDrone.__qualname__ = drone_class.__name__
        return WatchedDrone

    main.SimulationBuilder = TargetScenarioBuilder
    main.drone_protocol_factory = watched_factory
    try:
        yield
    finally:
        main.SimulationBuilder = original_builder
        main.drone_protocol_factory = original_factory


def run_target_scenario(system: str, individual: list, number_of_drones: int, seed: int,
                        threat: dict, transmission_range: float) -> dict:
    """
    One run: system with the individual, number_of_drones drones taking off from the base, seeded by
    seed (the wind and the first destinations, as in multiple_runs.py), and threat, from
    threat.sample_threat. Returns the record of the run: the outcome (ThreatTracker.decide), the
    threat, the state of the swarm when it entered and the dead drones when the run ended. Raises
    when the run ended without an outcome.
    """
    main = system_main(system)
    speed = main.DRONE_SPEED
    entry = (threat["entry_x"], threat["entry_y"])
    entry_distance = math.hypot(entry[0] - BASE_POSITION[0], entry[1] - BASE_POSITION[1])

    tracker = ThreatTracker(number_of_drones, BASE_POSITION)
    threat_class = threat_protocol_factory(tracker, threat["entry_time"], BASE_POSITION, speed)

    ##### Module constants, read when the simulation is built #####
    saved = {name: getattr(main, name) for name in ("TRANSMISSION_RANGE", "SIMULATION_DURATION")}
    main.TRANSMISSION_RANGE = transmission_range
    main.SIMULATION_DURATION = threat["entry_time"] + entry_distance / speed + DURATION_SLACK
    try:
        with watched(main, tracker, threat_class, (*entry, THREAT_ALTITUDE)):
            results, _ = main.create_and_run_simulation(
                individual, mode="train", number_of_drones=number_of_drones, seed=seed,
                charging_base_position=BASE_POSITION)
    finally:
        for name, value in saved.items():
            setattr(main, name, value)

    if tracker.error is not None:
        raise RuntimeError(f"the threat or a camera hook failed:\n{tracker.error}")
    if tracker.camera_ticks == 0:
        raise RuntimeError(f"no camera tick reached the tracker: {system}/main.py no longer builds its drones "
                           f"through drone_protocol_factory, or they no longer call camera_routine")
    if tracker.outcome is None:
        raise RuntimeError(f"the run ended at {tracker.simulation._current_timestamp:.1f} s without an outcome "
                           f"(the threat entered at {threat['entry_time']:.1f} s). A callback probably raised, "
                           f"see the simulator's log above")

    dead = sum(1 for drone in tracker.drones() if drone.status.name == "DEAD")
    return {**threat, "entry_distance": entry_distance, **tracker.record, **tracker.at_entry,
            "dead_at_end": dead}
