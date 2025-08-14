"""
Main Genetic Algorithm pipeline for solving the TSPD.

Features:
- genetic_algorithm: runs GA with crossover, mutation, repair, and local search to optimize delivery routes.
- Evaluates population using travel time matrices (truck from Google, drone via haversine distance).
- Saves intermediate and final results, including the best routes and execution statistics.
"""


import time
import random
import ast
from pydantic_settings import BaseSettings
from pathlib import Path
from loguru import logger
from helpers.lkh import run_lkh, write_par, write_tsplib, rotate_to_start, PAR_FILE, TSP_FILE, RESULT_DIR
from helpers.DMRequest_google import DMRequest
from helpers.local_search import local_search
from helpers.crossover import tox1, tox2
from helpers.mutations import sign_mutation, tour_mutation
from helpers.visualisation import visualize_route
from helpers.selection import tournament_selection
from helpers.population import partition_tsp_to_tspd, generate_initial_population_from_tac
from helpers.repair import repair
from helpers.fitness import evaluate_chromosome
from helpers.time_matrices import build_time_matrices_from_dm


class Settings(BaseSettings):
    api_key: str

    class Config:
        env_file = ".env"


settings = Settings()


def genetic_algorithm(places, drone_range, generations, population_size, mu_value, ItNI, truck_speed, drone_speed, dm_data):
    with open(f"{RESULT_DIR}/mutations.txt", "w", encoding="utf-8") as file:
        # init TSP with LKH
        tsp_file = write_tsplib(places, name="demo", fname=TSP_FILE)
        par_file = write_par(tsp_file, PAR_FILE, runs=1)
        lkh_tour = run_lkh(par_file, exe_path="LKH")  # in TSP/
        # logger.info(f"LKH tour: {lkh_tour}")
        tsp_tour = rotate_to_start(lkh_tour, start=0)
        # init TSP tour: [0, 5, 1, 7, 6, 9, 2, 3, 4, 8]
        file.write(f"init TSP tour: {tsp_tour}\n")

        feasible_pop = []
        infeasible_1_pop = []
        infeasible_2_pop = []

        # init TSPD with heuristics
        places = places[:]  # copy
        places.append(places[0])
        n = len(places) - 1
        logger.info(f"For {n} points.")
        logger.info(f"{places}")

        truck_time_matrix, drone_time_matrix = build_time_matrices_from_dm(places, truck_speed, drone_speed, dm_data)

        # form ω0
        omega0 = partition_tsp_to_tspd(tsp_tour, truck_time_matrix, drone_time_matrix, drone_range)
        file.write(f"omega: {omega0}\n")
        # generate subpopulations
        subpops = generate_initial_population_from_tac(omega0, mu_value, truck_time_matrix, drone_time_matrix,
                                                       drone_range)
        file.write(f"subpops: {subpops}\n")
        # merge subpopulations into one list
        population = [ch for lst in subpops.values() for ch, _ in lst]  # init population
        file.write(f"population: {population}\n")

        fitnesses = []
        best_fitness = float('inf')  # min makespan
        best_solution = None  # chromosome that gave the best result
        best_route = None  # list of actions (MT/LL) for the best chromosome
        improved = False
        best_total_time = 0
        no_improve_count = 0

        # Evaluate initial population
        for chrom in population:
            logger.debug(f"chrom: {chrom}")
            file.write(f"chrom: {chrom}\n")
            fit, feas, route, total_time = evaluate_chromosome(chrom, truck_time_matrix, drone_time_matrix, drone_range)
            fitnesses.append(fit)
            # set best fitness for the init population
            if feas == 0 and fit < best_fitness:
                best_fitness = fit
                best_solution = chrom
                best_route = route
                best_total_time = total_time
        file.write(f"init fitnesses: {str(fitnesses)}\n")

        # Generate and evaluate offsprings
        for g in range(generations):

            # improved = False  # ??here
            # tournament selection
            p1 = tournament_selection(population, fitnesses, truck_time_matrix, drone_time_matrix, drone_range)
            logger.info(f"first parent: {p1}")  # [3, -1, 2]
            p2 = tournament_selection(population, fitnesses, truck_time_matrix, drone_time_matrix, drone_range)
            while p1 == p2:
                p2 = tournament_selection(population, fitnesses, truck_time_matrix, drone_time_matrix, drone_range)
            logger.info(f"second parent: {p2}")  # [2, -1, 3]
            file.write(f"parent1: {str(p1)}\n")
            file.write(f"parent2: {str(p2)}\n")
            # if still p1==p2 ?

            # crossover -> new child
            child = tox1(p1, p2) if random.random() < 0.5 else tox2(p1, p2)  # nosec
            logger.debug(f"child: {child}")  # child: [-1, 2, -3]
            file.write(f"child after crossover: {str(child)}\n")
            # mutation
            if random.random() < 0.5:  # nosec
                child = sign_mutation(child)
            else:
                child = tour_mutation(child)
            logger.debug(f"child after mutation: {child}")  # child after mutation: [-1, 2, 3]
            file.write(f"child after mutation: {str(child)}\n")

            # evaluate child after all mutations
            fitness, feasible, route, total_time = evaluate_chromosome(child, truck_time_matrix, drone_time_matrix, drone_range)
            # if infeasible -> repair
            if feasible in [1, 2]:
                child = repair(child, truck_time_matrix, drone_time_matrix, drone_range, p_repair=0.5)
                fitness, feasible, route, total_time = evaluate_chromosome(child, truck_time_matrix, drone_time_matrix, drone_range)
                # if infeasible -> penalty
                if feasible in [1, 2]:
                    fitness += 99999  # todo adjust penalties
            # if feasible
            if feasible == 0:
                # local search only for feasible chrom
                child, fitness, total_time = local_search(child, truck_time_matrix, drone_time_matrix, drone_range)
                logger.debug(f"child after local search: {child}")
                file.write(f"child after local search: {str(child)}\n")
                fitness, feasible, route, total_time = evaluate_chromosome(child, truck_time_matrix, drone_time_matrix, drone_range)

                feasible_pop.append((child, fitness))
                logger.debug(f"fitness: {fitness}, route: {route}")
                # save the best solutions
                if feasible == 0 and fitness < best_fitness:
                    best_fitness = fitness
                    best_solution = child
                    best_route = route
                    improved = True
                    best_total_time = total_time

            # if infeasible
            if feasible == 1:
                infeasible_1_pop.append((child, fitness))
            if feasible == 2:
                infeasible_2_pop.append((child, fitness))

            # update population
            population.append(child)
            population = sorted(population,
                                key=lambda chrom: evaluate_chromosome(chrom, truck_time_matrix, drone_time_matrix, drone_range)[0])
            population = population[:population_size]  # keep best

            if not improved:
                no_improve_count += 1
            else:
                no_improve_count = 0
            if no_improve_count >= ItNI:
                break

    logger.debug(f"{best_solution}, {best_route}, {best_fitness}, {best_total_time}")
    return best_solution, best_route, best_fitness, best_total_time


def load_coordinates(file_path):
    text = Path(file_path).read_text(encoding="utf-8")
    coords = ast.literal_eval(text.split("=", 1)[1].strip())
    return coords


if __name__ == "__main__":
    start = time.time()

    truck_speed = 10  # m/s
    drone_speed = 2 * truck_speed
    drone_range = 1530  # s = 25,5 min

    # parameters:
    # mu_value - min size of each subpop = 15
    # lambda_value -  "offspring pool" (added on top of µ before "survivor selection") = 25
    # ItNI - number of iterations with no improvements for stopping the GA = 2500
    # generations - number of iterations in GA
    mu_value = 15
    lambda_value = 25
    population_size = mu_value + lambda_value
    ItNI = 100
    # controls the search depth of one GA run
    # how many times it will generate and select new generations in an attempt to improve solutions
    generations = 600

    BASE_DIR = Path(__file__).resolve().parent.parent
    coords_file = BASE_DIR / "real_coordinates.txt"
    places = load_coordinates(coords_file)
    n = len(places)  # without 0′
    logger.info(f"Calculation the optimal route for {n} locations with genetic algorithm.")
    dm = DMRequest(places, settings.api_key)
    dm_data = dm.get_response_data_ga()

    best_route = None
    best_fitness = float('inf')
    best_chrom = []
    list_of_fitnesses = []
    file_name = "opt_route_google_attempt=0.html"
    # used to start the GA multiple times to increase the chances of finding a good solution,
    # since the GA is stochastic (random) and with different initial populations it can come to different solutions
    with open("./results/resulting_values.txt", "w") as f:
        for i in range(0, 3):
            chrom, route, fitness, total_time = genetic_algorithm(places, drone_range, generations,
                                                  population_size, mu_value, ItNI,
                                                  truck_speed, drone_speed, dm_data)
            list_of_fitnesses.append(fitness)
            if fitness < best_fitness:
                best_fitness = fitness
                best_route = route
                best_chrom = chrom
                file_name = f"{RESULT_DIR}/opt_route_google_attempt={i}.html"
                visualize_route(places, best_route, best_fitness, dm_data, file_name)

            f.write(f"run={i}\nchrom: {best_chrom}\nroute: {best_route}\nmakespan: {best_fitness}\n")

    # convert total time to hours with minutes and seconds
    hours, remainder = divmod(best_fitness, 3600)
    minutes, seconds = divmod(remainder, 60)
    # hours, minutes – int; seconds not int
    time_str = f"{int(hours):02d}:{int(minutes):02d}"

    logger.debug(f"Best fitness: {best_fitness}, best route {best_route}, best time: {time_str}")
    logger.debug(f"list of fitness: {list_of_fitnesses}")
    logger.debug(f"Saved in {file_name}")
    end = time.time()
    elapsed = int(end - start)
    if elapsed < 60:
        logger.info(f"Running time: {elapsed}sec")
    else:
        minutes = elapsed // 60
        seconds = elapsed % 60
        logger.info(f"Running time: {minutes}min {seconds}sec")


