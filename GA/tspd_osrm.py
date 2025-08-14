"""
Main Genetic Algorithm pipeline for solving the TSPD.

Features:
- genetic_algorithm: runs GA with crossover, mutation, repair, and local search to optimize delivery routes.
- Evaluates population using travel time matrices (truck from OSRM, drone via haversine distance).
- Saves intermediate and final results, including the best routes and execution statistics.
"""


import time
import ast
import folium
import random
import math
from loguru import logger
from pathlib import Path
from folium.features import DivIcon
from branca.element import Template, MacroElement
from helpers.lkh import run_lkh, write_par, write_tsplib, rotate_to_start, PAR_FILE, TSP_FILE, RESULT_DIR
from helpers.DMRequest_osrm import DMRequest
from helpers.local_search import local_search
from helpers.crossover import tox1, tox2
from helpers.mutations import sign_mutation, tour_mutation
from helpers.selection import tournament_selection
from helpers.population import partition_tsp_to_tspd, generate_initial_population_from_tac
from helpers.repair import repair
from helpers.time_matrices import build_time_matrices_from_dm
from helpers.fitness import evaluate_chromosome


def join_algorithm(chromosome, truck_time, drone_time, drone_range):
    w1 = 2.0
    w2 = 2.0
    action_trace = {}  # i -> best action ('MT' or 'LL')
    n = len(chromosome)
    logger.debug(chromosome)
    full_seq = [0] + [abs(x) for x in chromosome] + [n + 1]  # virtual end node
    logger.debug(f"full_seq {full_seq}")
    pos = {node: idx for idx, node in enumerate(full_seq)}
    logger.debug(f"dict node:idx = {pos}")

    node_types = {abs(x): 'truck' if x >= 0 else 'drone' for x in chromosome}
    logger.debug(f"nodes_types {node_types}")
    all_nodes_to_serve = set(i for i in range(1, n + 1))
    logger.debug(all_nodes_to_serve)
    # truck nodes in order of succession in full_seq
    truck_nodes = [0]
    drone_nodes = []
    # for i in range(1, n + 1):  # n+1 virtual node -> 3=0
    #    if node_types.get(i) == "truck":
    #        truck_nodes.append(i)
    for node in full_seq[1:-1]:  # without 0 and (n+1)
        if node_types.get(node) == 'truck':
            truck_nodes.append(node)
        if node_types.get(node) == "drone":
            drone_nodes.append(node)
    truck_nodes.append(n + 1)  # add virtual end node e.g. (0')=(3)
    logger.debug(f"truck_nodes {truck_nodes}")
    logger.debug(f"drone_nodes {drone_nodes}")
    last_real_truck = truck_nodes[-2]  # penultimate element, [-1] == n+1 (0′)

    # cumulative time on truck route
    pos_truck = {node: idx for idx, node in enumerate(truck_nodes)}  # for each truck node: its position in truck_nodes
    logger.debug(f"pos truck: {pos_truck}")  # pos truck: {0: 0, 1: 1, 3: 2, 4: 3, 6: 4}
    prefix = [0.0]  # prefix[k] – total time from depot to truck_nodes[k]
    for p, q in zip(truck_nodes, truck_nodes[1:]):  # consecutive pairs
        prefix.append(prefix[-1] + truck_time[p][q])
        # truck_time[p][q] - time of direct movement along the matrix between neighbors
        # prefix[-1] - already accumulated time to node p
    logger.debug(f"prefix: {prefix}")

    def tau(a, b):  # a,b ∈ truck_nodes,  pos_truck[a] < pos_truck[b]
        """Returns the actual time of movement of the truck between nodes a and b in the already specified order.
        """
        return prefix[pos_truck[b]] - prefix[pos_truck[a]]

    def has_truck_between(a_idx, b_idx):
        return any(node_types.get(full_seq[t]) == 'truck'
                   for t in range(a_idx + 1, b_idx))

    # DP
    # C[i] — minimum time from truck node i to the end
    C = {}
    C[n + 1] = 0  # virtual end of the route
    C[truck_nodes[-1]] = 0  # C(end) = 0
    logger.debug(f"C init {C}")

    logger.debug(len(truck_nodes) - 1)
    logger.debug(range(len(truck_nodes) - 1))
    S = {}  # S[i] – the number of nodes served if the truck is now in i
    S[n + 1] = set()  # in the virtual 0' everything has already been served
    # move truck from i to j
    for idx in range(len(truck_nodes) - 2, -1, -1):
        best_mt = None
        best_ll = None
        served_MT = set()
        served_LL = set()

        logger.debug(f"idx {idx}")  # i_idx index of the current node in the truck_nodes
        i = truck_nodes[idx]  # the truck can start moving from truck_nodes[idx]
        logger.debug(f"truck_nodes[{idx}]={i}")
        CMT = float('inf')  # Move Truck
        # CLL = float('inf')  # Launch and Land

        # MT
        logger.info(f"Start MT")
        CMT_best = float('inf')
        # all truck nodes after i
        i_full_idx = full_seq.index(i)  # position of current truck node in full_seq
        logger.debug(f"current truck node in full seg: {i_full_idx}")
        d_idx = next((k for k in range(i_full_idx + 1, len(full_seq))
                      if node_types.get(full_seq[k]) == 'drone'),
                     len(full_seq))  # position d(i) or len==0′
        # T()
        T_set = [u for u in truck_nodes
                 if pos[i] < pos[u] < d_idx
                 and not has_truck_between(pos[i], pos[u])
                 ]
        logger.debug(f"Tset: {T_set}")
        for j in T_set:  # truck nodes to the right
            cand = S.get(j, set()).copy()
            cand.add(j)
            logger.debug(f"truck_nodes[{idx + 1:}]={j}")
            # j – truck node-candidate
            if j == n + 1 and truck_nodes[idx + 1:-1]:
                continue  # if there are unserviced nodes, 0′ forbidden

            # i, j - node numbers
            # t_time = truck_time[i][j]
            t_time = tau(i, j)  # truck travel time i→j
            logger.debug(f"time between {i} and {j} = {t_time}")
            logger.debug(f"C[{j}]={C.get(j, float('inf'))}")  # minimum time from j to the end of the route
            CMT = min(CMT, t_time + C.get(j, float('inf')))
            logger.debug(f"C_MT= {CMT}")

            if (CMT < CMT_best or
                    abs(t_time + C[j] - CMT_best) < 1e-9 and
                    len(cand) > len(served_MT)):
                CMT_best = CMT
                best_mt = ('MT', i, j, CMT)
                served_MT = cand

        # LL
        logger.info(f"Start LL")
        CLL_best_time = float('inf')
        CLL_best_action = None  # ('LL', i, deliver, k, cost)
        # find d(i)
        try:
            d_idx = next(j for j in range(i_full_idx + 1, len(full_seq))
                         if node_types.get(full_seq[j]) == 'drone')
        except StopIteration:
            # there is no drone nodes right from the i
            CLL_best_time = float('inf')
            CLL_best_action = None
            logger.debug("no drone after i → skip LL")
            d_idx = None

        # If there is at least one truck client between i and deliver,
        # LL from i is impossible - they must be served first
        if d_idx is not None and any(node_types.get(full_seq[t]) == "truck"
                                     for t in range(i_full_idx + 1, d_idx)):
            d_idx = None

        if d_idx is not None:
            deliver = full_seq[d_idx]
            logger.debug(f"d: {deliver}")

            # find d⁺(i) (next drone node after d(i))
            try:
                dplus_idx = next(j for j in range(d_idx + 1, len(full_seq))
                                 if node_types.get(full_seq[j]) == 'drone')
            except StopIteration:
                dplus_idx = len(full_seq) - 1  # 0′ in full_seq
            logger.debug(f"next d: {dplus_idx}")

            # form E⁺(i)
            candidate_k = [u for u in truck_nodes
                           if d_idx < pos[u] <= dplus_idx
                           and not has_truck_between(d_idx, pos[u])
                           and (u != n + 1 or i == last_real_truck)]
            logger.debug(f"E+: {candidate_k}")
            # loop for k ∈ E⁺(i)
            CLL = float('inf')
            for k in candidate_k:
                cand = S.get(k, set()).union({deliver})
                cand.add(k)
                drone_leg = drone_time[i][deliver]
                consec_penalty = 0.0
                cur_d = deliver
                # penalties
                # w1 if consecutive drone nodes
                while pos[cur_d] + 1 < pos[k] and node_types.get(full_seq[pos[cur_d] + 1]) == 'drone':
                    nxt = full_seq[pos[cur_d] + 1]
                    consec_penalty += w1 * drone_time[cur_d][nxt]
                    cur_d = nxt
                drone_leg += consec_penalty + drone_time[cur_d][k]
                # w2 if flight range exceeded
                drone_leg_pen = drone_leg + w2 * max(0.0, drone_leg - drone_range)

                # d_flight = (drone_time[i][deliver] + drone_time[deliver][k])
                t_drive = tau(i, k)
                logger.debug(f"C[{k}]={C.get(k)}")
                total = max(drone_leg_pen, t_drive) + C.get(k, float('inf'))
                logger.debug(f"total: {total}")
                CLL = min(CLL, total)  # save the pair of nodes and the min time
                logger.debug(f"CLL={CLL}")

                if cand and (total < CLL_best_time or
                             abs(total - CLL_best_time) < 1e-9 and
                             len(cand) > len(served_LL)):
                    CLL_best_time = total
                    CLL_best_action = ('LL', i, deliver, k, total)
                    served_LL = cand

        CLL = CLL_best_time
        logger.debug(f"best time for LL: {CLL_best_time}")
        logger.debug(f"best action for LL: {CLL_best_action}")
        best_ll = CLL_best_action

        logger.info(f"best values: {best_mt}, {best_ll}")  # ('MT', 0, 2, 28.5), ('LL', 0, 1, 3, 356.98)
        # C[i] = min(CMT, CLL)
        logger.debug(f"compare: {CMT} vs {CLL}")

        if best_ll and (CLL < CMT or
                        abs(CLL - CMT) < 1e-9 and
                        len(served_LL) > len(served_MT)):
            C[i] = CLL
            S[i] = served_LL
            action_trace[i] = best_ll
        elif best_mt:
            C[i] = CMT
            S[i] = served_MT
            action_trace[i] = best_mt
        else:
            # Type-1 infeasible
            C[i] = float('inf')
            continue  # next i

    # calculate the optimal route
    if 0 not in action_trace or math.isinf(C[0]):
        return [], float('inf'), 0  # Type-1 infeasible

    total_time = 0.0
    route = []  # actions ('MT', i, k, cost) / ('LL', i, d, k, cost)
    cur = 0  # start with depo
    while cur != n + 1:  # till depo
        act = action_trace[cur]
        route.append(act)
        if act[0] == 'MT':
            cur = act[2]
            total_time += act[3]
        else:
            cur = act[3]  # next truck node k
            total_time += act[4]

    makespan = C[0]  # best makespan

    logger.debug(f"optimal route: {route}")
    logger.debug(f"best_makespan: {makespan}")
    logger.debug(f"total time for the route: {total_time}")
    return route, makespan, total_time


def visualize_route(places, route, fitness, dm_data, file_name):

    places = places[:]  # copy
    places.append(places[0])
    # depo as centre
    m = folium.Map(location=places[0], zoom_start=14)
    n_last = len(places) - 1
    # marker for each node (as given at the beginning)
    for idx, (lat, lon) in enumerate(places):
        if idx == n_last:
            continue
        folium.Marker(
            [lat, lon],
            tooltip=f"node {idx}",
            icon=DivIcon(
                icon_size=(20, 20),
                icon_anchor=(10, 10),
                html=f"""
                            <div style="background:blue; 
                                       color:white; 
                                       text-align:center; 
                                       border-radius:10px; 
                                       width:20px; height:20px;
                                       line-height:20px;">
                                       {idx}
                            </div>"""
            )
        ).add_to(m)

    truck_nodes = [0]  # start at the depo
    for act in route:
        next_node = act[2] if act[0] == "MT" else act[3]  # MT: j  |  LL: k
        truck_nodes.append(next_node)

    # if the route does not explicitly go to the depo -> add route to the depo
    if truck_nodes[-1] != len(places) - 1:
        truck_nodes.append(len(places) - 1)

    geom_dict = dm_data['waypoints_geometries']

    for a, b in zip(truck_nodes, truck_nodes[1:]):
        key = frozenset([places[a], places[b]])
        path = geom_dict.get(key, [places[a], places[b]])
        folium.PolyLine(
            path,
            color="blue",
            weight=4,
            tooltip=f"Truck {a}→{b}"
        ).add_to(m)

    # drone route
    for action in route:
        if action[0] == "LL":
            _, launch, deliver, land, _ = action
            drone_points = [places[launch], places[deliver], places[land]]
            folium.PolyLine(
                drone_points,
                color="green",
                weight=2.5,
                dash_array="5,10",
                tooltip=f"Drone {launch}->{deliver}->{land}"
            ).add_to(m)

    # create legend with route
    # truck-route in chronological order
    truck_nodes = [0]
    for act in route:
        nxt = act[2] if act[0] == "MT" else act[3]  # MT: j  |  LL: k
        if nxt != truck_nodes[-1]:  # remove duplicates
            truck_nodes.append(nxt)
    depot_ids = {0, len(places) - 1}
    if truck_nodes[-1] not in depot_ids:
        truck_nodes.append(0)

    # drones: concatenate all "launch-deliver-land", remove consecutive-repetitions
    drone_nodes = []

    def _push(n):
        if not drone_nodes or drone_nodes[-1] != n:
            drone_nodes.append(n)

    for act in route:
        if act[0] == "LL":
            _, launch, deliver, land, _ = act
            _push(launch)
            _push(deliver)
            _push(land)
    # convert total time to hours with minutes and seconds
    hours, remainder = divmod(fitness, 3600)
    minutes, seconds = divmod(remainder, 60)
    # hours, minutes – int; seconds not int
    if hours > 0:
        time = f"{int(hours)}h:{int(minutes)}min"
    else:
        time = f"{int(minutes)}min"

    # HTML
    truck_str = " → ".join("0" if n == n_last else str(n) for n in truck_nodes)
    drone_str = " → ".join("0" if n == n_last else str(n) for n in drone_nodes)
    legend_html = f"""
        <div style="
             position: fixed;
             bottom: 30px; right: 30px;
             z-index: 9999;
             background: rgba(255,255,255,0.9);
             padding: 10px 14px;
             border: 2px solid #999;
             border-radius: 6px;
             box-shadow: 3px 3px 6px rgba(0,0,0,0.25);
             font-size: 14px; line-height: 1.5;">
          <b>Optimal route:&nbsp;</b><br>
          <span style="color:#0066ff; font-weight:600;">
            Truck route: &nbsp;{truck_str}
          </span><br>
          <span style="color:#008800; font-weight:600;">
            Drone route: &nbsp;{drone_str}
          </span>
          </span><br>
          <span style="color:#000000; font-weight:600;">
            Travel time: &nbsp;{time}
          </span>
        </div>"""

    macro = MacroElement()
    macro._template = Template(f"{{% macro html(this, kwargs) %}}{legend_html}{{% endmacro %}}")
    m.get_root().add_child(macro)

    m.save(file_name)
    return True


def genetic_algorithm(places, drone_range, generations, population_size, mu_value, ItNI, truck_speed, drone_speed, dm_data):
    with open("mutations.txt", "w", encoding="utf-8") as file:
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

        # init TSPD with heuristics -> needs to be exact partition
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
                if fitness < best_fitness:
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
    generations = 600

    BASE_DIR = Path(__file__).resolve().parent.parent
    coords_file = BASE_DIR / "real_coordinates.txt"
    places = load_coordinates(coords_file)
    n = len(places)  # without 0′
    logger.info(f"Calculation the optimal route for {n} locations with genetic algorithm.")
    dm = DMRequest(places)
    dm_data = dm.get_response_data_ga()

    best_route = None
    best_fitness = float('inf')
    best_chrom = []
    list_of_fitnesses = []
    file_name = "opt_route_osrm_attempt=0.html"
    # used to start the GA multiple times to increase the chances of finding a good solution,
    # since the GA is stochastic (random) and with different initial populations it can come to different solutions
    with open("./results/resulting_values_osrm.txt", "w") as f:
        for i in range(0, 3):
            chrom, route, fitness, total_time = genetic_algorithm(places, drone_range, generations,
                                                  population_size, mu_value, ItNI,
                                                  truck_speed, drone_speed, dm_data)
            list_of_fitnesses.append(fitness)
            if fitness < best_fitness:
                best_fitness = fitness
                best_route = route
                best_chrom = chrom
                file_name = f"{RESULT_DIR}/opt_route_osrm_attempt={i}.html"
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


