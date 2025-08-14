from .fitness import classify
from .join_dp import join_algorithm
from .chromosomes import element_wise_mod, sequence_mod
import random
from loguru import logger


# Exact-partition as simple heuristics
def partition_tsp_to_tspd(tour, truck_time, drone_time, drone_range, k_drone=2, w1=2.0, w2=2.0):
    """
    tour: without 0′
    each k-th client → drone if the total depot-deliver-next ≤ drone_range
    return: Type-Aware Chromosome (TAC) without depot and 0′ node
    """
    tac = []
    last_was_drone = False
    for idx, node in enumerate(tour[1:]):
        is_drone_candidate = (idx + 1) % k_drone == 0 and not last_was_drone
        if is_drone_candidate:
            prev_n = tour[idx]
            next_n = tour[idx + 2] if idx + 2 < len(tour) else tour[0]
            flight = (drone_time[prev_n][node] + drone_time[node][next_n])
            penalty = w1 * 0 + w2 * max(0, flight - drone_range)
            if flight + penalty <= drone_range:
                tac.append(-node)  # create a drone node
                last_was_drone = True
                continue
        tac.append(+node)  # leave the node as truck
        last_was_drone = False
    return tac  # omega0 in article


def generate_initial_population(n, size):
    base = list(range(1, n + 1))
    logger.debug(base)
    population = []
    for _ in range(size):
        chrom = random.sample(base, n)  # nosec
        chrom = [g if random.random() > 0.3 else -g for g in chrom]  # nosec
        population.append(chrom)
    logger.debug(f"init population: {population}")
    return population


def generate_initial_population_from_tac(omega0, µ, truck_time, drone_time, drone_range):
    """
    Forms three subpopulations feasible, Type 1, Type 2.
    First compute w0, then "modifies" existing chromosomes until each subpopulation contains µ individuals.
    Returns subpops: {0:[(chrom,cost), ...], 1:[...], 2:[...]}"""
    subpops = {0: [], 1: [], 2: []}

    def push(ch, cost, typ):
        subpops[typ].append((ch, cost))

    # ω0
    r0, c0, t0 = join_algorithm(omega0, truck_time, drone_time, drone_range)
    push(omega0, c0, classify(r0, c0, drone_range, omega0))

    # generate until there are µ individuals in each subpopulation
    while any(len(lst) < µ for lst in subpops.values()):
        base = random.choice(sum(subpops.values(), []))[0]  # nosec
        child = element_wise_mod(base)
        if random.random() < 0.5:  # nosec
            child = sequence_mod(child)
        # decode chromosome with join
        route, cost, total_time = join_algorithm(child, truck_time, drone_time, drone_range)
        # -> feas, infeas1, infeas2
        typ = classify(route, cost, drone_range, child)
        # add to the corresponding subpopulation
        push(child, cost, typ)
    return subpops