from loguru import logger
import math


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
