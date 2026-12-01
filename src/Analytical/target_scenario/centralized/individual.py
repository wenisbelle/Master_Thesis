"""
The individual the target scenario runs centralized with, filled in by hand: a hand-tuned one, or one
a GA tuned, copied here. One gene per line, in the GENE_BOUNDS order of Analytical/centralized/main.py.
Everything else is the constants of that main.py, the reserve of the scheduler too
(MIN_CHARGE_MARGIN, not a gene).

Filled in on 2026-11-28 with HAND_TUNED_INDIVIDUAL of Analytical/centralized/main_test.py. After a
change, run with --overwrite: a results directory refuses runs of another individual.
"""

INDIVIDUAL = [
    4.0,    # base_variance
    1.0,    # alpha_variance_modifier
    100.0,  # energy_gamma
    200.0,  # distance_between_drone_norm
]
