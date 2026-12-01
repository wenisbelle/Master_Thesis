"""
The individual the target scenario runs egocentric with, filled in by hand: a hand-tuned one, or one
a GA tuned, copied here. One gene per line, in the GENE_BOUNDS order of Analytical/egocentric/main.py.
Everything else (Nc, the recharge times, ...) is the constants of that main.py.

Filled in on 2026-11-28 with HAND_TUNED_INDIVIDUAL of Analytical/egocentric/main_test.py. After a
change, run with --overwrite: a results directory refuses runs of another individual.
"""

INDIVIDUAL = [
    4.0,    # base_variance
    1.0,    # alpha_variance_modifier
    100.0,  # energy_gamma
    1.0,    # charging_base_multiplier
    200.0,  # distance_between_drone_norm
    0.25,   # charge_margin
]
