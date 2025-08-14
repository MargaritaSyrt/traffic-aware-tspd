import random
from loguru import logger


def sign_mutation(chromosome, prob=0.1):
    """independently changes the sign of each element in the chromosome with a fixed probability of 0.1"""
    logger.info(f"Starting sign mutation.")
    return [g if random.random() > prob else -g for g in chromosome]  # nosec


def tour_mutation(chromosome, fraction=0.2):
    """20% of the indices in the chromosome are randomly shuffled"""
    logger.info(f"Starting tour mutation.")
    chrom = chromosome[:]
    n = len(chrom)
    count = max(1, int(fraction * n))  # number of genes to be shuffled
    # indices to be shuffled
    indices = random.sample(range(n), count)  # nosec
    values = [chrom[i] for i in indices]  # values by indexes
    random.shuffle(values)  # nosec
    # reassemble the chromosome
    for idx, val in zip(indices, values):
        chrom[idx] = val
    return chrom
