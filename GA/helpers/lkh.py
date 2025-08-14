"""
Wrapper for running the LKH TSP solver.

Functions:
- run_lkh: execute LKH with a .par file and return the resulting tour.
- read_tour: parse LKH .tour file into a Python list of node indices.
- write_par: generate a .par file with solver parameters.
- write_tsplib: create a TSPLIB .tsp file from coordinates.
- rotate_to_start: rotate tour so it starts from a given node.
- haversine: compute great-circle distance between two coordinates.
"""

from loguru import logger
import subprocess  # nosec
import pathlib
import math
from pathlib import Path


RESULT_DIR = Path("./results")
RESULT_DIR.mkdir(parents=True, exist_ok=True)
TOUR_FILE = RESULT_DIR / "result.tour"
PAR_FILE = RESULT_DIR / "demo.par"
TSP_FILE = RESULT_DIR / "demo.tsp"


def run_lkh(par_file, exe_path="./LKH"):
    """ Runs the LKH program.
        Returns the constructed tour."""

    try:
        proc = subprocess.run([exe_path, par_file],   # nosec B603
                              stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE,
                              text=True,
                              check=True,
                              timeout=300
                              )
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError(f"LKH timed out after 300s") from exc

    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"LKH failed with code {exc.returncode}: {exc.stderr}") from exc
    logger.info(proc.stdout)
    tour = read_tour(TOUR_FILE)
    return tour


def read_tour(tour_file):
    """
    Reads the path from the tour file created by LKH.
    In form:
    TOUR_SECTION
    1 4 3 2 5 6 0
    -1
    EOF
    """
    lines = pathlib.Path(tour_file).read_text().splitlines()
    start = lines.index("TOUR_SECTION") + 1
    seq = []
    for s in lines[start:]:
        v = int(s.split()[0])
        if v == -1: break
        seq.append(v - 1)  # LKH numbers nodes from 1, Python - from 0
    return seq


def write_par(tsp_file, par_file="problem.par", runs=10, time_limit=30):
    """ tsp_file: path to .tsp file to solve
        par_file: where to write the solution
        runs: how many times LKH will run local search (to diversify solutions)
        time_limit: time limit for solving (in seconds)"""

    txt = f"""PROBLEM_FILE = {tsp_file}
OUTPUT_TOUR_FILE = {TOUR_FILE}
RUNS = {runs}
TIME_LIMIT = {time_limit}
"""
    pathlib.Path(par_file).write_text(txt)
    return par_file


def write_tsplib(coords, name="demo", fname=TSP_FILE):
    """Generates .tsp file that contains the coordinates and the distance matrix between them"""
    n = len(coords)
    lines = [
        f"NAME : {name}",
        "TYPE : TSP",
        f"DIMENSION : {n}",
        "EDGE_WEIGHT_TYPE : EXPLICIT",
        "EDGE_WEIGHT_FORMAT : FULL_MATRIX",
        "EDGE_WEIGHT_SECTION"
    ]
    for i in range(n):
        lines.append(" ".join(str(haversine(coords[i], coords[j]))
                              for j in range(n)))
    lines.append("EOF")
    pathlib.Path(fname).write_text("\n".join(lines))
    return fname


def rotate_to_start(tour, start=0):
    k = tour.index(start)
    return tour[k:] + tour[:k]


def haversine(a, b):
    R = 6371000
    lat1, lon1 = map(math.radians, a)
    lat2, lon2 = map(math.radians, b)
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    return round(
        2 * R * math.asin(
            math.sqrt(
                math.sin(dlat / 2) ** 2 +
                math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
            )))

