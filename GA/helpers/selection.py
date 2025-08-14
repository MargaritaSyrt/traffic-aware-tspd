"""
Selection operators for the genetic algorithm.

Contains:
- tournament_selection: selects the best chromosome from a random subset (k-tournament)
  based on fitness evaluated via evaluate_chromosome.
"""

from .fitness import evaluate_chromosome
from loguru import logger
import random


def tournament_selection(population, fitnesses, truck_time_matrix, drone_time_matrix, drone_range, k=5):
    """ kTOURNAMENT individuals are randomly selected from the entire population
    and the best one is selected as the parent based on fitness"""
    # sort by fitness
    sorted_pop = [x for _, x in sorted(zip(fitnesses, population), key=lambda pair: pair[0])]
    logger.debug(sorted_pop)
    # take k random individuals from the sorted population
    candidates = random.sample(sorted_pop, k)  # nosec
    logger.debug(candidates)
    # return the best one
    return min(candidates, key=lambda chrom: evaluate_chromosome(chrom, truck_time_matrix, drone_time_matrix, drone_range))
