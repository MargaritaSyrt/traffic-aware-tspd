"""
Local search for Truck-and-Drone Routing Problem.

Contains:
- local_search: iterative improvement using random neighborhood moves.
- Moves (l1–l7): various truck/drone node swaps, reinsertions, and type changes.

Chromosome format:
- Positive int = truck node
- Negative int = drone node
"""

from loguru import logger
import random
from .fitness import evaluate_chromosome


def local_search(chromosome, truck_time, drone_time, drone_range):
    logger.info(f"Starting with local search.")
    logger.debug(f"chrom: {chromosome}")
    best_chrom = chromosome
    best_cost, _, _, total_time = evaluate_chromosome(best_chrom, truck_time, drone_time, drone_range)
    max_attempts = 5  # how much?
    attempts = 0
    improved = True
    local_moves = [local_search_l1,
                   local_search_l2,
                   local_search_l3,
                   local_search_l4,
                   local_search_l5,
                   local_search_l6,
                   local_search_l7
                   ]
    while improved and attempts < max_attempts:
        improved = False
        move = random.choice(local_moves)  # nosec
        new_chrom = move(best_chrom)
        new_cost, _, _, new_total_time = evaluate_chromosome(new_chrom, truck_time, drone_time, drone_range)
        if new_cost < best_cost:
            best_cost = new_cost
            best_chrom = new_chrom
            improved = True
            total_time = new_total_time
        attempts += 1
    logger.debug(f"chrom was: {chromosome}")
    logger.debug(f"chrom ist: {best_chrom}")
    return best_chrom, best_cost, total_time


def local_search_l1(chromosome):
    """
    Choose three consecutive truck nodes and convert the middle one to a drone node.
    """
    # if depo and then 2 nodes are truck nodes, but we don't consider depo ??
    chrom = chromosome[:]
    n = len(chrom)
    # find three consecutive truck nodes
    for i in range(n - 2):
        if chrom[i] > 0 and chrom[i + 1] > 0 and chrom[i + 2] > 0:
            chrom[i + 1] = -chrom[i + 1]  # convert the middle one to a drone node
            return chrom
    return chrom


def local_search_l2(chromosome):
    """Remove a random drone node and randomly locate it between two consecutive truck nodes as a drone node.
    """
    drone_indices = [i for i, x in enumerate(chromosome) if x < 0]
    truck_positions = [i for i, x in enumerate(chromosome) if x > 0]
    if not drone_indices or len(truck_positions) < 2:
        return chromosome
    # drone node
    d_idx = random.choice(drone_indices)  # nosec
    # remove drone node
    drone_node = chromosome.pop(d_idx)
    # insert drone node between truck nodes
    insert_pos = random.randint(1, len(chromosome) - 1)  # nosec
    chromosome.insert(insert_pos, drone_node)
    return chromosome


def local_search_l3(chromosome):
    """Choose a truck node and a drone node randomly and swap them while keeping the type of each position.
    """
    truck_indices = [i for i, x in enumerate(chromosome) if x > 0]
    drone_indices = [i for i, x in enumerate(chromosome) if x < 0]
    if not truck_indices or not drone_indices:
        return chromosome
    # choose truck and drone node
    t_idx = random.choice(truck_indices)  # nosec
    d_idx = random.choice(drone_indices)  # nosec
    # swap
    chromosome[t_idx], chromosome[d_idx] = chromosome[d_idx], chromosome[t_idx]
    return chromosome


def local_search_l4(chromosome):
    """Randomly select two arcs from the truck tour and swap them.
    The truck sequence as well as the drone sequence between the two arcs will be reversed.
    """
    truck_positions = [i for i, x in enumerate(chromosome) if x > 0]
    if len(truck_positions) < 4:
        return chromosome
    # select two indices
    i1, i2 = sorted(random.sample(truck_positions, 2))  # nosec
    # reverse arcs
    chromosome[i1:i2 + 1] = reversed(chromosome[i1:i2 + 1])
    return chromosome


def local_search_l5(chromosome):
    """Randomly choose two drone nodes and swap them while promoting their type to be truck nodes.
    """
    drone_indices = [i for i, x in enumerate(chromosome) if x < 0]
    if len(drone_indices) < 2:
        return chromosome
    # select two indices
    i1, i2 = sorted(random.sample(drone_indices, 2))  # nosec
    # swap drone nodes and convert to truck nodes
    chromosome[i1], chromosome[i2] = abs(chromosome[i2]), abs(chromosome[i1])
    return chromosome


def local_search_l6(chromosome):
    """Randomly choose two drone nodes, swap them and convert one of them to truck node.
    """
    drone_indices = [i for i, x in enumerate(chromosome) if x < 0]
    if len(drone_indices) < 2:
        return chromosome
    # select two indices
    i1, i2 = random.sample(drone_indices, 2)  # nosec
    # swap drone nodes
    chromosome[i1], chromosome[i2] = chromosome[i2], chromosome[i1]
    # convert one of them to truck with probability 50%
    if random.random() < 0.5:  # nosec
        chromosome[i1] = abs(chromosome[i1])
    else:
        chromosome[i2] = abs(chromosome[i2])
    return chromosome


def local_search_l7(chromosome):
    """Randomly choose a drone node d and a drone tuple ⟨i,j,k⟩,
    change j to truck node and insert d as either ⟨i,d,j,k⟩ or ⟨i,j,d,k⟩.
    """
    chrom = chromosome[:]
    drone_indices = [i for i, g in enumerate(chrom) if g < 0]
    # must be at least 2 drones
    if len(drone_indices) < 2:
        return chrom

    # choose drone node d and remove it
    d_idx = random.choice(drone_indices)  # nosec
    d_node = chrom[d_idx]
    chrom.pop(d_idx)

    # choose the second drone node j and convert it to truck
    remaining_drone_indices = [i for i, g in enumerate(chrom) if g < 0]
    if not remaining_drone_indices:
        chrom.insert(d_idx, d_node)  # if no drones anymore
        return chrom
    j_idx = random.choice(remaining_drone_indices)  # nosec
    j_node = chrom[j_idx]
    chrom[j_idx] = abs(j_node)  # convert to truck

    # insert d either before j or after j
    if random.random() < 0.5:  # nosec
        insert_pos = j_idx
    else:
        insert_pos = j_idx + 1
    chrom.insert(insert_pos, d_node)
    return chrom
