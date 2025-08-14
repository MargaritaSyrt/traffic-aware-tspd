"""
Fitness evaluation and classification for TSPD chromosomes.

Functions:
- evaluate_chromosome: decodes a chromosome via join_algorithm, returns cost, feasibility type, route, and total time.
- classify: classifies a chromosome/route as feasible (0), type-1 infeasible (1), or type-2 infeasible (2).
"""


from loguru import logger
from .join_dp import join_algorithm


def evaluate_chromosome(chrom, truck_time, drone_time, drone_range):
    """Compute fitness of the chromosome.
    Returns fitness, feasibility and route"""
    route, cost, total_time = join_algorithm(chrom, truck_time, drone_time, drone_range)
    logger.debug(f"Route: {route}")
    logger.debug(f"cost: {cost}")

    if any(chrom[i] < 0 and chrom[i + 1] < 0 for i in range(len(chrom) - 1)):
        feas = 1  # Type 1
    elif any(a[0] == 'LL' and a[4] > drone_range for a in route):
        feas = 2  # Type 2
    else:
        feas = 0  # feasible
    logger.debug(f"route: {route}, feasibility: {feas}, fitness: {cost}, total_time: {total_time}")
    return cost, feas, route, total_time


def classify(route, fitness, drone_range, chrom):
    """0 – feasible, 1 – type-1, 2 – type-2"""
    if fitness == float('inf'):
        return 1
    if any(a[0] == 'LL' and a[4] > drone_range for a in route):
        return 2
    if any(chrom[i] < 0 and chrom[i + 1] < 0 for i in range(len(chrom) - 1)):
        return 1
    return 0
