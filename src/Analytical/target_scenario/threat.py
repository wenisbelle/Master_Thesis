"""
The threat of the target scenario: a node that enters the map through its border at a random
time and goes straight to the recharge base, on the ground, at the cruise speed of the drones.
The run ends the first time the camera of a drone has it in view (a success: the swarm caught
it, that far from the base) or when it reaches the base unseen (a failure).

The drones know nothing about it and do not react to it, they keep mapping. Only the camera of
every drone is watched (scenario.py) to tell when one of them sees it.
"""

import math
import traceback

import numpy as np

from gradysim.protocol.interface import IProtocol
from gradysim.protocol.messages.mobility import SetVelocityMobilityCommand

##### On the ground #####
THREAT_ALTITUDE = 0.0
##### The threat checks this often whether it reached the base, in s: at most 1.5 m past it at 15 m/s #####
ARRIVAL_CHECK_INTERVAL = 0.1
##### Second word of the seed of the stream the threat is drawn from. The drones draw theirs from #####
##### (seed, drone id), see the protocols' initialize, so this one never collides with them.     #####
THREAT_STREAM = 7_777_777

##### Outcomes of a run #####
SEEN = "seen"
REACHED_BASE = "reached_base"


def sample_threat(seed: int, half_width: float, half_height: float, entry_window: tuple) -> dict:
    """
    The threat of the run seeded by seed: when it enters, uniform in entry_window (s), and where,
    uniform along the border of the map [-half_width, half_width] x [-half_height, half_height].
    It only depends on the seed, so run k has the same threat on every system.
    """
    rng = np.random.default_rng([seed, THREAT_STREAM])
    entry_time = float(rng.uniform(*entry_window))
    ##### A point on the perimeter: the bottom, right, top and left sides one after the other #####
    width, height = 2 * half_width, 2 * half_height
    s = float(rng.uniform(0.0, 2 * (width + height)))
    if s < width:
        x, y = -half_width + s, -half_height
    elif s < width + height:
        x, y = half_width, -half_height + (s - width)
    elif s < 2 * width + height:
        x, y = half_width - (s - width - height), half_height
    else:
        x, y = -half_width, half_height - (s - 2 * width - height)
    return {"entry_time": entry_time, "entry_x": x, "entry_y": y}


def camera_sees(camera, camera_position, target_position) -> bool:
    """
    Whether the target is in the view of the camera of a drone at camera_position: the same cone
    as gradysim's CameraHardware.take_picture, from the drone's own camera configuration (every
    protocol makes it CameraConfiguration(100, 30, 180, 0): 100 m of reach, 30 degrees around
    the vertical, looking down). From the 50 m the drones fly at, it is the disk of
    50 tan 30 = 28.9 m the protocol marks as seen on the map.

    take_picture itself cannot be called: it lists the nodes through mobility.nodes, which the
    DynamicVelocityMobilityHandler the systems use does not have.
    """
    configuration = camera._configuration
    relative = [t - c for t, c in zip(target_position, camera_position)]
    distance = math.sqrt(sum(r * r for r in relative))
    if distance > configuration.camera_reach:
        return False
    if distance == 0:
        return True
    cosine = sum(v * r for v, r in zip(camera._camera_vector, relative)) / distance
    ##### Same tolerance as take_picture #####
    angle = math.acos(max(-1.0, min(1.0, cosine))) - 1e-6
    return angle <= camera._camera_theta


class ThreatTracker:
    """
    What happens to the threat in one run. The threat node tells it when it enters and when it
    reaches the base, the camera tick of every drone (scenario.watched) asks it whether the drone
    sees the threat. outcome is None until the run is decided.
    """

    def __init__(self, number_of_drones: int, base_position: tuple):
        self.number_of_drones = number_of_drones
        self.base_position = base_position
        self.simulation = None
        self.threat_id = None
        self.entered_at = None
        self.at_entry = {}
        self.outcome = None
        self.record = {}
        ##### Every camera tick of the run, before the entry too: none means the hook did not take #####
        self.camera_ticks = 0
        ##### A traceback raised in a callback: the simulator logs it and ends the run quietly #####
        self.error = None

    def attach(self, simulation) -> None:
        self.simulation = simulation

    def drones(self) -> list:
        return [self.simulation.get_node(i).protocol_encapsulator.protocol for i in range(self.number_of_drones)]

    def threat_position(self) -> tuple:
        return self.simulation.get_node(self.threat_id).position

    def distance_to_base(self, position) -> float:
        return math.hypot(position[0] - self.base_position[0], position[1] - self.base_position[1])

    def enter(self, time: float) -> None:
        """The threat enters the map: the state of the swarm at that instant, for the analysis."""
        self.entered_at = time
        drones = self.drones()
        statuses = [drone.status.name for drone in drones]
        for name in ("MAPPING", "GOING_TO_BASE", "CHARGING", "WAITING", "DEAD"):
            self.at_entry[f"{name.lower()}_at_entry"] = statuses.count(name)
        ##### The global map of the monitor of main.py: the best informed drone on every cell #####
        self.at_entry["global_uncertainty_at_entry"] = float(
            np.min([drone.map[:, :, 0] for drone in drones], axis=0).sum())

    def camera_tick(self, drone) -> None:
        """Called after every camera routine of a drone, MAPPING or GOING_TO_BASE (the others do not look)."""
        self.camera_ticks += 1
        if self.entered_at is None or self.outcome is not None:
            return
        threat = self.threat_position()
        position = drone.provider.node.position
        if camera_sees(drone.camera, position, threat):
            self.decide(SEEN, drone.provider.current_time(), threat, {
                "detector": drone.provider.get_id(),
                "detector_status": drone.status.name,
                "detector_x": position[0], "detector_y": position[1], "detector_z": position[2],
            })

    def reached_base(self, time: float) -> None:
        self.decide(REACHED_BASE, time, self.threat_position(), {})

    def decide(self, outcome: str, time: float, threat_position, detector: dict) -> None:
        self.outcome = outcome
        self.record = {
            "outcome": outcome,
            "success": int(outcome == SEEN),
            "outcome_time": time,
            "time_to_outcome": time - self.entered_at,
            ##### Where it was stopped. One that reached the base was not stopped: 0 m #####
            "distance_to_base": self.distance_to_base(threat_position) if outcome == SEEN else 0.0,
            "threat_x": threat_position[0],
            "threat_y": threat_position[1],
            **detector,
        }


class Threat(IProtocol):
    """
    The threat node. It waits on the border of the map until entry_time, invisible: the drones only
    look for it once it has entered. Then it drives to the base in a straight line at speed, on the
    ground. It does not take part in the radio: it ignores what it hears and sends nothing.
    """
    tracker: ThreatTracker = None
    entry_time = 0.0
    base_position = (0.0, 0.0)
    speed = 15.0

    def initialize(self) -> None:
        self.heading = None
        self.provider.schedule_timer("enter", self.entry_time)

    def handle_timer(self, timer: str) -> None:
        ##### The simulator would swallow the exception and end the run, the tracker keeps it #####
        try:
            self.move(timer)
        except Exception:
            self.tracker.error = traceback.format_exc()
            raise

    def move(self, timer: str) -> None:
        if self.tracker.outcome is not None:
            return
        x, y, _ = self.provider.node.position
        if timer == "enter":
            dx, dy = self.base_position[0] - x, self.base_position[1] - y
            distance = math.hypot(dx, dy)
            self.heading = (dx / distance, dy / distance)
            ##### The mobility handler holds the velocity, set once: the line is straight. It reaches #####
            ##### the speed after speed / max acceleration, 1.5 s, like the drones                    #####
            self.provider.send_mobility_command(SetVelocityMobilityCommand(
                self.speed * self.heading[0], self.speed * self.heading[1], 0.0))
            self.tracker.enter(self.provider.current_time())
            self.provider.schedule_timer("arrival_check", self.provider.current_time() + ARRIVAL_CHECK_INTERVAL)
        elif timer == "arrival_check":
            ##### Still ahead of the base along the heading, or already on it #####
            remaining = (self.base_position[0] - x) * self.heading[0] + (self.base_position[1] - y) * self.heading[1]
            if remaining <= 0.0:
                self.provider.send_mobility_command(SetVelocityMobilityCommand(0.0, 0.0, 0.0))
                self.tracker.reached_base(self.provider.current_time())
                return
            self.provider.schedule_timer("arrival_check", self.provider.current_time() + ARRIVAL_CHECK_INTERVAL)

    def handle_packet(self, message: str) -> None:
        pass

    def handle_telemetry(self, telemetry) -> None:
        pass

    def finish(self) -> None:
        pass


def threat_protocol_factory(tracker: ThreatTracker, entry_time: float, base_position: tuple, speed: float):
    """The threat node of one run, reporting to tracker."""
    class ConfiguredThreat(Threat):
        pass
    ConfiguredThreat.tracker = tracker
    ConfiguredThreat.entry_time = entry_time
    ConfiguredThreat.base_position = base_position
    ConfiguredThreat.speed = speed
    return ConfiguredThreat
