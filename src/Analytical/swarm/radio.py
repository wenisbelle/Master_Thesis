"""
Energy of the radio of a drone: the first-order radio model (Heinzelman et al., 2000), with
its amplifier term taken from the free-space link budget of an omnidirectional antenna.

Sending a message of L bits costs, and receiving it costs

    E_tx(L) = L * (E_elec + eps_amp * R^2)          E_rx(L) = L * E_elec

E_elec   energy of the radio electronics per bit (oscillator, mixer, filters, baseband), the same to
         send and to receive. 50 nJ/bit, the value of Heinzelman et al.: about the 0.3 W a Wi-Fi chip
         draws while it receives at 6 Mbit/s.
R        TRANSMISSION_RANGE of main.py. The antenna is omnidirectional and the radio does not adapt
         its power to where the receiver is, so it always sends with the power that reaches R in every
         direction. A broadcast costs the same as a unicast, whatever the distance of the receiver, and
         reaching more drones costs nothing more to the sender (each receiver pays its own E_rx).
eps_amp  energy of the power amplifier per bit and per m^2. By Friis, the power the antenna has to
         radiate so that a receiver at R gets the sensitivity P_sens with a margin M is

             P_out(R) = P_sens * M * (4 pi R / lambda)^2 / (G_t * G_r)

         The amplifier draws P_out / eta_PA from the battery for the L / B seconds the message takes, so

             eps_amp = P_sens * M * (4 pi / lambda)^2 / (G_t * G_r * eta_PA * B)

The path loss exponent is 2 (free space) and not the 4 of the two-ray model: the drones fly at 50 m,
and the base antenna is at 50 m (BASE_ANTENNA_ALTITUDE), so the links are in line of sight and the
two-ray breakpoint, 4 pi h_t h_r / lambda, is about 250 km away at 2.4 GHz.

L is what the system needs to pass, not the JSON text the simulator hands over: an int is 4 bytes, a
float 8 bytes, and the map (base64 of its float64 bytes, see protocol.encode_map) counts as its
values times float_bytes. The keys of a message are not counted, both ends know the format. A message
is cut into frames of frame_payload_bytes, and each frame adds frame_overhead_bytes of headers.

With the defaults, a 100x100 map (2 layers, float64) is 1.28 Mbit, 1.34 Mbit with the headers. At
100 m it costs 69 mJ to send and 67 mJ to receive, and keeps the radio busy 0.22 s at 6 Mbit/s.
The protocol answers each heartbeat with the map, so every pair of drones in range swaps two maps
a second: 0.45 s of the 1 s of a half-duplex radio. Three drones in range of each other already
need 1.34 s a second, more than the channel can carry. The simulator delivers every message at
once, whatever its size, see RadioMeter.peak_busy_fraction.

Not modelled: the idle listening of the radio (its electronics stay on, about 0.3 W, whatever the
traffic), retransmissions, acknowledgements and the contention of the MAC.

    python -m Analytical.swarm.radio [--map-size 100] [--drones 12]

prints the cost of each message for the ranges of the sweep.
"""

##### How to use it in the swarm protocol (it is not wired in: nothing imports this file) #####
#
# main.py
#     from .radio import RadioConfiguration
#     RADIO = RadioConfiguration(bill_battery=False)  # True also takes the energy from the battery
#     drone_protocol_factory(..., transmission_range=TRANSMISSION_RANGE, radio=RADIO)
#
# protocol.py
#     from .radio import RadioConfiguration, RadioMeter
#     - Drone._config gets 'transmission_range': 100.0 and 'radio': RadioConfiguration(), and
#       drone_protocol_factory takes both as arguments and puts them in that config.
#     - In __init__, after self.battery:
#           self.radio = RadioMeter(self._config["radio"], self._config["transmission_range"], self.battery)
#     - Every message the drone sends calls self.radio.transmitted(message, self.provider.current_time())
#       with the dict, before json.dumps. Simplest: one Drone.transmit(message, destination_id=None)
#       that sends a BroadcastMessageCommand (None) or a SendMessageCommand and then calls it, used by
#       send_heartbeat, send_goto_command, the gossip answer and send_dead_notification.
#     - The LANDED and TAKE_OFF messages to the base: make send_landed and send_take_off of
#       recharge_base.py return their message, and pass it to self.radio.transmitted.
#     - First line of handle_packet, after json.loads: self.radio.received(data, self.provider.current_time())
#     - finish(): add **self.radio.results(MessageType.GOSSIPING_MESSAGE.value) to the drone's results.
#
# bill_battery=True needs BatteryPowerPlugin.consume_energy (gradysim battery_power/plugin.py).
# Report: main_test.py can print format_report(results, main.RADIO, main.TRANSMISSION_RANGE, duration,
# cruise_power=main.DISCHARGE_RATE * battery capacity in J, battery_efficiency=...).

import math
from dataclasses import dataclass

SPEED_OF_LIGHT = 299_792_458.0  # m/s


def from_db(value_db: float) -> float:
    return 10.0 ** (value_db / 10.0)


@dataclass(frozen=True)
class RadioConfiguration:
    """The radio of every drone. The defaults are a 2.4 GHz Wi-Fi radio at its slowest OFDM rate."""

    bitrate: float = 6e6
    """B, bit/s. 6 Mbit/s, the lowest and most robust OFDM rate of IEEE 802.11a/g."""

    frequency: float = 2.4e9
    """Carrier frequency, Hz. lambda = c / f, 12.5 cm at 2.4 GHz."""

    antenna_gain_dbi: float = 2.15
    """G_t = G_r, dBi. A half-wave dipole, omnidirectional in the horizontal plane."""

    sensitivity_dbm: float = -82.0
    """P_sens, dBm. The minimum sensitivity IEEE 802.11 asks of a receiver at 6 Mbit/s."""

    link_margin_db: float = 10.0
    """M, dB. Room for fading, the tilt of the drones and the nulls of the antenna pattern."""

    amplifier_efficiency: float = 0.25
    """eta_PA, radiated power over the power the amplifier draws. OFDM amplifiers run backed off."""

    electronics_energy_per_bit: float = 50e-9
    """E_elec, J/bit. Heinzelman et al. (2000): 50 nJ/bit, the same to send and to receive."""

    int_bytes: int = 4
    """Bytes of an int of a message: ids, message types, statuses."""

    float_bytes: int = 8
    """Bytes of a float of a message, map values included. 8 is the float64 the drones keep; 4
    would send the map as float32, half the bits."""

    frame_payload_bytes: int = 1472
    """Bytes of a message a frame carries, the 1500 B IP MTU less the IPv4 and UDP headers."""

    frame_overhead_bytes: int = 64
    """Headers of every frame: IPv4 20, UDP 8, LLC/SNAP 8, 802.11 MAC 24 and FCS 4 bytes."""

    bill_battery: bool = False
    """Takes the radio energy from the battery of the drone. Off, the energy is only counted and the
    runs are the same as before the radio model, bit for bit. See RadioMeter.bill."""

    @property
    def wavelength(self) -> float:
        return SPEED_OF_LIGHT / self.frequency

    def radiated_power(self, transmission_range: float) -> float:
        """P_out(R), W: what the antenna radiates so a receiver at R gets P_sens with the margin."""
        sensitivity = from_db(self.sensitivity_dbm) * 1e-3
        path_loss = (4.0 * math.pi * transmission_range / self.wavelength) ** 2
        return sensitivity * from_db(self.link_margin_db) * path_loss / from_db(self.antenna_gain_dbi) ** 2

    def amplifier_energy_per_bit(self, transmission_range: float) -> float:
        """eps_amp * R^2, J/bit: what the power amplifier draws per bit sent."""
        return self.radiated_power(transmission_range) / (self.amplifier_efficiency * self.bitrate)

    def transmit_energy_per_bit(self, transmission_range: float) -> float:
        """E_elec + eps_amp * R^2, J/bit."""
        return self.electronics_energy_per_bit + self.amplifier_energy_per_bit(transmission_range)

    @property
    def receive_energy_per_bit(self) -> float:
        """E_elec, J/bit."""
        return self.electronics_energy_per_bit


def payload_bytes(value, configuration: RadioConfiguration) -> int:
    """
    Bytes of the content of a message as the radio would send it in binary. A str is the base64 of
    a float64 array (the map, see protocol.encode_map): its values count float_bytes each.
    """
    if isinstance(value, str):
        raw_bytes = len(value) * 3 // 4 - value[-2:].count("=")
        return raw_bytes // 8 * configuration.float_bytes
    if isinstance(value, dict):
        return sum(payload_bytes(item, configuration) for item in value.values())
    if isinstance(value, (list, tuple)):
        return sum(payload_bytes(item, configuration) for item in value)
    if isinstance(value, float):
        return configuration.float_bytes
    return configuration.int_bytes  # int, bool, None


def message_bits(message: dict, configuration: RadioConfiguration) -> int:
    """L, bits on the air: the payload cut into frames, each with its headers."""
    payload = payload_bytes(message, configuration)
    frames = max(1, math.ceil(payload / configuration.frame_payload_bytes))
    return 8 * (payload + frames * configuration.frame_overhead_bytes)


class RadioMeter:
    """
    The radio of one drone: counts the bits, the energy and the air time of what it sends and
    receives, by message_type. Every message the drone sends goes through transmitted, every message
    delivered to it through received.

    The radio is half duplex: in a second it can send and receive for at most a second. The
    simulator has no such limit, so for each whole second of simulated time the meter adds up the
    air time this radio would have needed: peak_busy_fraction is the largest, and overloaded_seconds
    counts the seconds above 1, the ones the radio could not have carried. The drones take off
    together, so the peak usually is the first seconds, every drone swapping maps with all others.
    """

    def __init__(self, configuration: RadioConfiguration, transmission_range: float, battery=None):
        self.configuration = configuration
        self.transmission_range = float(transmission_range)
        self.transmit_energy_per_bit = configuration.transmit_energy_per_bit(self.transmission_range)
        self.receive_energy_per_bit = configuration.receive_energy_per_bit
        self.battery = battery

        self.tx_bits = {}  # message_type: bits sent
        self.rx_bits = {}  # message_type: bits received
        self.tx_messages = {}
        self.rx_messages = {}
        self.billed_energy = 0.0  # J taken from the battery, see bill

        self._second = None
        self._busy_in_second = 0.0
        self.peak_busy_fraction = 0.0
        self._overloaded_closed_seconds = 0

    def transmitted(self, message: dict, time: float) -> None:
        self._count(self.tx_bits, self.tx_messages, message, time, self.transmit_energy_per_bit)

    def received(self, message: dict, time: float) -> None:
        self._count(self.rx_bits, self.rx_messages, message, time, self.receive_energy_per_bit)

    def _count(self, bits_by_type: dict, messages_by_type: dict, message: dict, time: float,
               energy_per_bit: float) -> None:
        bits = message_bits(message, self.configuration)
        message_type = message.get("message_type")
        bits_by_type[message_type] = bits_by_type.get(message_type, 0) + bits
        messages_by_type[message_type] = messages_by_type.get(message_type, 0) + 1

        second = int(time)
        if second != self._second:
            self._overloaded_closed_seconds += self._busy_in_second > 1.0
            self._second, self._busy_in_second = second, 0.0
        self._busy_in_second += bits / self.configuration.bitrate
        self.peak_busy_fraction = max(self.peak_busy_fraction, self._busy_in_second)

        self.bill(bits * energy_per_bit)

    def bill(self, energy: float) -> None:
        """
        With bill_battery, takes energy from the battery while it runs. On the ground and once DEAD
        the battery is stopped and keeps its charge (the base sizes the charge from the battery at
        landing), so the messages of a drone there are only counted.
        """
        if self.configuration.bill_battery and self.battery is not None and self.battery.is_active:
            self.battery.consume_energy(energy)
            self.billed_energy += energy

    @property
    def tx_energy(self) -> float:
        return sum(self.tx_bits.values()) * self.transmit_energy_per_bit

    @property
    def rx_energy(self) -> float:
        return sum(self.rx_bits.values()) * self.receive_energy_per_bit

    @property
    def overloaded_seconds(self) -> int:
        """Seconds in which the radio needed more than a second of air time."""
        return self._overloaded_closed_seconds + (self._busy_in_second > 1.0)

    @property
    def busy_time(self) -> float:
        """Seconds the radio spent sending or receiving over the run."""
        return (sum(self.tx_bits.values()) + sum(self.rx_bits.values())) / self.configuration.bitrate

    def results(self, map_message_type: int) -> dict:
        """What finish() puts in the results of the drone. map_message_type is the message with the map."""
        return {
            "radio_tx_energy": float(self.tx_energy),
            "radio_rx_energy": float(self.rx_energy),
            "radio_tx_bits": int(sum(self.tx_bits.values())),
            "radio_rx_bits": int(sum(self.rx_bits.values())),
            "radio_map_bits": int(self.tx_bits.get(map_message_type, 0) + self.rx_bits.get(map_message_type, 0)),
            "radio_maps_sent": int(self.tx_messages.get(map_message_type, 0)),
            "radio_maps_received": int(self.rx_messages.get(map_message_type, 0)),
            "radio_busy_time": float(self.busy_time),
            "radio_peak_busy_fraction": float(self.peak_busy_fraction),
            "radio_overloaded_seconds": int(self.overloaded_seconds),
            "radio_billed_energy": float(self.billed_energy),
        }


def format_report(results: dict, configuration: RadioConfiguration, transmission_range: float,
                  duration: float, cruise_power: float, battery_efficiency: float) -> str:
    """
    The radio section of the main_test report. results are the per drone results of finish().
    cruise_power is the power the battery gives while cruising, W, to compare the radio with.
    """
    power = configuration.radiated_power(transmission_range)
    lines = [
        f"{configuration.bitrate / 1e6:g} Mbit/s, omni antennas, range {transmission_range:g} m: "
        f"radiates {10 * math.log10(power * 1e3):.1f} dBm ({power * 1e3:.1f} mW), "
        f"{configuration.transmit_energy_per_bit(transmission_range) * 1e9:.1f} nJ/bit to send, "
        f"{configuration.receive_energy_per_bit * 1e9:.1f} nJ/bit to receive"
        + ("" if configuration.bill_battery else ". Counted only, not taken from the battery"),
        f"{'id':>3} {'tx J':>9} {'rx J':>9} {'maps sent':>10} {'maps recv':>10} {'map bits':>9} "
        f"{'busy s':>8} {'peak':>6} {'over 1 s':>9} {'mean W':>7} {'% cruise':>9}",
    ]
    for drone_id in sorted(results):
        r = results[drone_id]
        energy = r["radio_tx_energy"] + r["radio_rx_energy"]
        bits = r["radio_tx_bits"] + r["radio_rx_bits"]
        ##### What the battery would give for it, like the motors: energy / battery_efficiency #####
        drawn_power = energy / battery_efficiency / duration
        lines.append(f"{drone_id:>3} {r['radio_tx_energy']:>9.1f} {r['radio_rx_energy']:>9.1f} "
                     f"{r['radio_maps_sent']:>10} {r['radio_maps_received']:>10} "
                     f"{100.0 * r['radio_map_bits'] / max(bits, 1):>8.1f}% {r['radio_busy_time']:>8.0f} "
                     f"{r['radio_peak_busy_fraction']:>6.2f} {r['radio_overloaded_seconds']:>9} "
                     f"{drawn_power:>7.2f} {100.0 * drawn_power / cruise_power:>8.2f}%")
    lines.append("busy s: air time the half-duplex radio needed. peak: most air time in one second. "
                 "over 1 s: seconds that needed more than one second of air time, the radio could not "
                 "have carried them. mean W: battery power over the run, % cruise: of the cruise draw")
    return "\n".join(lines)


def message_costs(configuration: RadioConfiguration, map_width: int, map_height: int,
                  number_of_drones: int, transmission_range: float) -> dict:
    """Bits, send and receive energy and air time of the map message of the swarm protocol."""
    import numpy as np
    from .protocol import encode_map
    gossip = {
        "message_type": 1,
        "map": encode_map(np.zeros((map_width, map_height, 2))),
        "sender": 0,
        "drone_position": [0.0, 0.0, 0.0],
        "drone_velocity": [0.0, 0.0],
        "drone_status": 0,
        "sender_battery_swarm_status": [[0.0, 0.0, 0.0]] * number_of_drones,
    }
    bits = message_bits(gossip, configuration)
    return dict(bits=bits,
                tx=bits * configuration.transmit_energy_per_bit(transmission_range),
                rx=bits * configuration.receive_energy_per_bit,
                airtime=bits / configuration.bitrate)


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Cost of the map message for each transmission range.")
    parser.add_argument("--map-size", type=int, default=100, help="cells per side of the map")
    parser.add_argument("--drones", type=int, default=12, help="rows of the battery table of the message")
    parser.add_argument("--ranges", type=float, nargs="+", default=[100, 200, 500, 750, 1000, 2000])
    args = parser.parse_args()

    configuration = RadioConfiguration()
    print(f"Radio: {configuration.bitrate / 1e6:g} Mbit/s at {configuration.frequency / 1e9:g} GHz, "
          f"{configuration.antenna_gain_dbi:g} dBi omni antennas, sensitivity {configuration.sensitivity_dbm:g} dBm, "
          f"margin {configuration.link_margin_db:g} dB, amplifier efficiency {configuration.amplifier_efficiency:g}, "
          f"E_elec {configuration.electronics_energy_per_bit * 1e9:g} nJ/bit")
    print(f"{'range m':>8} {'P_out dBm':>10} {'P_out mW':>9} {'tx nJ/bit':>10} {'map Mbit':>9} "
          f"{'map tx J':>9} {'map rx J':>9} {'airtime s':>10}")
    for transmission_range in args.ranges:
        power = configuration.radiated_power(transmission_range)
        cost = message_costs(configuration, args.map_size, args.map_size, args.drones, transmission_range)
        print(f"{transmission_range:>8g} {10 * math.log10(power * 1e3):>10.1f} {power * 1e3:>9.1f} "
              f"{configuration.transmit_energy_per_bit(transmission_range) * 1e9:>10.1f} "
              f"{cost['bits'] / 1e6:>9.3f} {cost['tx']:>9.3f} {cost['rx']:>9.3f} {cost['airtime']:>10.3f}")


if __name__ == "__main__":
    main()
