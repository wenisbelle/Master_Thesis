"""
The individual the target scenario runs swarm with, filled in by hand: a hand-tuned one, or one a
GA tuned, copied here. One gene per line, in the GENE_BOUNDS order of Analytical/swarm/main.py.
Everything else (MIN_CHARGE_MARGIN, Nc, the recharge times, ...) is the constants of that main.py.

Filled in on 2026-11-28 with HAND_TUNED_INDIVIDUAL of Analytical/swarm/main_test.py. After a change,
run with --overwrite: a results directory refuses runs of another individual.
"""

INDIVIDUAL = [
    4.0,    # base_variance
    1.0,    # alpha_variance_modifier
    100.0,  # energy_gamma
    1.0,    # charging_base_multiplier
    200.0,  # distance_between_drone_norm
    0.3,    # cells_charge_margin
    0.2,    # a_cells_modifier
    0.3,    # b_cells_modifier
    0.05,   # c_cells_modifier
    0.25,   # base_charge_margin
    0.20,   # a_base_modifier
    0.30,   # b_base_modifier
    0.05,   # c_base_modifier
]
