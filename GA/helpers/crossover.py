from loguru import logger
import random


def tox1(parent1, parent2):
    """TOX1 crossover: copies a fragment of one type from p1, adds the rest from p2."""
    logger.info(f"Starting with tox1.")
    n = len(parent1)
    i1, i2 = sorted(random.sample(range(n), 2))  # nosec
    # logger.debug(f"fragment between i1={i1} and i2={i2}")
    segment_type = 'truck' if random.random() < 0.5 else 'drone'  # nosec

    # logger.debug(f"segment_type: {segment_type}")

    def type_of_node(g):
        return 'truck' if g > 0 else 'drone'

    # copy the substring of the required type from p1
    segment = [g for g in parent1[i1:i2 + 1] if type_of_node(g) == segment_type]
    # logger.debug(f"segment: {segment}")
    segment_ids = set(abs(g) for g in segment)
    # logger.debug(f"segment ids: {segment_ids}")

    # add missing genes from p2 in their order and type
    rest = [g for g in parent2 if abs(g) not in segment_ids]
    # logger.debug(f"rest: {rest}")

    # resulting child
    offspring = segment + rest
    # logger.debug(f"offspring: {offspring}")
    return offspring


def tox2(parent1, parent2):
    """TOX2 crossover"""
    logger.info(f"Starting with tox2.")
    n = len(parent1)
    i1, i2 = sorted(random.sample(range(n), 2))  # nosec
    # logger.debug(f"between: {i1} and {i2}")
    # copy the segment from p1
    segment = parent1[i1:i2 + 1]
    # logger.debug(f"segment: {segment}")
    segment_ids = set(abs(g) for g in segment)  # stores nodes without signs that are already in this segment
    # logger.debug(f"segment ids: {segment_ids}")

    # add missing genes from p2 in order
    rest = [g for g in parent2 if abs(g) not in segment_ids]
    # logger.debug(f"rest: {rest}")

    # offspring = start + segment + end
    offspring_base = rest[:i1] + segment + rest[i1:]
    # logger.debug(f"base: {offspring_base}")

    # assign signs: for i1..i2: use signs from p2, rest: use signs from p1
    sign_p1 = {abs(g): g for g in parent1}
    # logger.debug(f"sign_p1: {sign_p1}")
    sign_p2 = {abs(g): g for g in parent2}
    # logger.debug(f"sign_p2: {sign_p2}")
    offspring = []
    for idx, g in enumerate(offspring_base):
        node_id = abs(g)
        if i1 <= idx <= i2:
            signed = sign_p2.get(node_id, g)  # sign from P2
        else:
            signed = sign_p1.get(node_id, g)  # sign from P1
        offspring.append(signed)
    # logger.debug(f"offspring: {offspring}")
    return offspring
