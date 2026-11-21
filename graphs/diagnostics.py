"""Osiągalność i odległości wejście–wyjście bez gęstej macierzy grafu."""
from collections import deque

import numpy as np


def distances(graph, starts):
    order = np.argsort(graph.src, kind="stable")
    targets = graph.dst[order]
    offsets = np.concatenate([[0], np.cumsum(graph.out_degree())])
    distance = np.full(graph.n, -1, dtype=np.int64)
    distance[starts] = 0
    queue = deque(int(i) for i in np.unique(starts))
    while queue:
        node = queue.popleft()
        for dst in targets[offsets[node]:offsets[node + 1]]:
            if distance[dst] < 0:
                distance[dst] = distance[node] + 1
                queue.append(int(dst))
    return distance


def graph_report(graph, inner_steps=8):
    graph.validate()
    report = {"n_nodes": graph.n, "n_edges": graph.n_edges, "sha256": graph.fingerprint(),
              "inhibitory_edge_fraction": graph.inhibitory_fraction(), "inner_steps": inner_steps,
              "isolated_nodes": int(((graph.in_degree() + graph.out_degree()) == 0).sum())}
    for role, starts in (("input", graph.input_idx), ("sensor", graph.sensor_idx)):
        d = distances(graph, starts)
        legs = []
        for ids in graph.motor_idx:
            ds = d[ids]
            reachable = ds[ds >= 0]
            legs.append({"n": len(ids), "reachable": len(reachable),
                         "within_inner_steps": int(((ds >= 0) & (ds < inner_steps)).sum()),
                         "min_updates": int(reachable.min()) + 1 if len(reachable) else None,
                         "max_shortest_updates": int(reachable.max()) + 1 if len(reachable) else None})
        report[role] = legs
    report["all_legs_receive_both_inputs"] = all(
        leg["within_inner_steps"] > 0 for role in ("input", "sensor") for leg in report[role])
    return report
