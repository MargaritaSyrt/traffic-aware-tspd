import folium
from folium.features import DivIcon
from branca.element import Template, MacroElement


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
        #folium.PolyLine(
        #    path,
        #    color="blue",
        #    weight=4,
        #    tooltip=f"Truck {a}→{b}"
        #).add_to(m)

        ratio = dm_data["waypoints_traffic"].get(key, 1.0)
        if ratio < 1.1:
            color = "green"  # green
        elif ratio < 1.5:
            color = "#FFC107"  # orange
        else:
            color = "#E74C3C"  # red
        folium.PolyLine(
            path,
            color=color,
            weight=4,
            tooltip=f"Truck {a}→{b}, traffic ratio: {ratio:.2f}"
        ).add_to(m)

    # drone route
    for action in route:
        if action[0] == "LL":
            _, launch, deliver, land, _ = action
            drone_points = [places[launch], places[deliver], places[land]]
            folium.PolyLine(
                drone_points,
                color="#1E90FF",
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
          <span style="color:#000000; font-weight:600;">
            Truck route: &nbsp;{truck_str}
          </span><br>
          <span style="color:#000000; font-weight:600;">
            Drone route: &nbsp;{drone_str}
          </span><br>
          <span style="color:#000000; font-weight:600;">
            Travel time: &nbsp;{time}
          </span>
        </div>"""

    macro = MacroElement()
    macro._template = Template(f"{{% macro html(this, kwargs) %}}{legend_html}{{% endmacro %}}")
    m.get_root().add_child(macro)

    # m.save("route_google.html")
    m.save(file_name)
    return True
