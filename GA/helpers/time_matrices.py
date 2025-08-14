"""
Time matrix construction for TSP-D.

Functions:
- build_time_matrices_from_dm: builds truck and drone travel time matrices
using Google road distances for the truck and haversine distance for the drone.
- haversine_distance: computes great-circle distance between two coordinates in meters.
"""

import math


def build_time_matrices_from_dm(places, truck_speed, drone_speed, dm_data):
    """
    truck_time - from Google
    drone_time - direct flight
    """

    distance_dict = dm_data['waypoints_distances']
    n = len(places) - 1
    truck_time = [[0] * (n + 2) for _ in range(n + 2)]
    drone_time = [[0] * (n + 2) for _ in range(n + 2)]

    for i in range(n + 1):
        for j in range(n + 1):
            dist = haversine_distance(places[i], places[j])
            drone_time[i][j] = dist / drone_speed
            key = frozenset([places[i], places[j]])  # coordinates
            road_dist = distance_dict.get(key)  # meters
            if road_dist is not None:
                truck_time[i][j] = road_dist / truck_speed
            else:
                truck_time[i][j] = float('inf')

    return truck_time, drone_time


def haversine_distance(coord1, coord2):
    """
    Calculates the approximate haversine  distance between two coordinates (lat, lon) in meters.
    Uses simple approximation assuming flat Earth for small distances.
    """
    lat1, lon1 = map(float, coord1)
    lat2, lon2 = map(float, coord2)

    # Approximate conversions
    R = 6371000  # Earth radius in meters
    deg_to_rad = math.pi / 180

    dlat = (lat2 - lat1) * deg_to_rad
    dlon = (lon2 - lon1) * deg_to_rad
    lat1_rad = lat1 * deg_to_rad
    lat2_rad = lat2 * deg_to_rad

    # Approximate distance on Earth's surface (great-circle)
    a = math.sin(dlat / 2) ** 2 + math.cos(lat1_rad) * math.cos(lat2_rad) * math.sin(dlon / 2) ** 2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    distance = R * c
    return round(distance, 1)
