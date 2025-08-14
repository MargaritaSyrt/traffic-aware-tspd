"""
Repair operator for TSPD chromosomes.

Contains:
- repair: fixes infeasible chromosomes by converting selected drone nodes into truck nodes
  based on violations detected via join_algorithm.
"""

from loguru import logger
from .join_dp import join_algorithm


def repair(chromosome, truck_time, drone_time, drone_range, p_repair=0.5):
    """
    Repair infeasible chromosome by converting drone nodes to truck nodes
    based on violations detected in join_algorithm.
    """
    # copy the chromosome
    chrom = chromosome[:]
    logger.debug(f"chromosome: {chrom}")
    # join algorithm for flights
    route, _, _ = join_algorithm(chrom, truck_time, drone_time, drone_range)
    logger.debug(f"route: {route}")
    # violating drone nodes
    violating_nodes = set()
    prev_action = None
    for action in route:
        if action[0] == 'LL':
            _, launch, deliver, land, duration = action
            # drone range
            if duration > drone_range:
                violating_nodes.add(deliver)

            if prev_action and prev_action[0] == 'LL':
                # two consecutive drone nodes
                violating_nodes.add(deliver)
        prev_action = action
    # repair with probability p_repair
    for i, g in enumerate(chrom):
        if abs(g) in violating_nodes and g < 0:
            # if random.random() < p_repair:  # todo
            chrom[i] = abs(g)
    logger.debug(f"repaired chromosome: {chromosome}")
    return chrom
