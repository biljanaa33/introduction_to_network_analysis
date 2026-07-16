import math
import random
from pathlib import Path
from statistics import mean, stdev
import networkx as nx
from cdlib import algorithms

methods = ["preferential", "adamic_adar", "community"]


def load_graph(path):
    path = Path(path)
    graph = nx.Graph(name=path.stem)

    with open(path, "r", encoding="utf-8") as file:
        file.readline()

        for line in file:
            if line.startswith("*"):
                break

            parts = line.split("\"")
            node_id = int(parts[0]) - 1
            label = parts[1]
            graph.add_node(node_id, label=label)

        for line in file:
            if not line.strip():
                continue

            u, v = (int(x) - 1 for x in line.split()[:2])
            if u != v:
                graph.add_edge(u, v)

    return graph


def sample_missing_edges(G, count):
    nodes = list(G.nodes())
    pairs = set()

    while len(pairs) < count:
        u, v = random.sample(nodes, 2)
        if u > v:
            u, v = v, u
        if not G.has_edge(u, v):
            pairs.add((u, v))

    return list(pairs)


def split_graph(G):
    count = G.number_of_edges() // 10

    LP = random.sample(list(G.edges()), count)
    LP = [(min(u, v), max(u, v)) for u, v in LP]
    LN = sample_missing_edges(G, count)

    G_train = G.copy()
    G_train.remove_edges_from(LP)

    return G_train, LP, LN, count


def preferential_scores(G, pairs):
    return {(u, v): G.degree[u] * G.degree[v] for u, v in pairs}


def adamic_adar_scores(G, pairs):
    scores = {}

    for u, v in pairs:
        score = 0
        common_neighbors = set(G.neighbors(u)) & set(G.neighbors(v))

        for x in common_neighbors:
            score += 1 / math.log(G.degree[x])

        scores[(u, v)] = score

    return scores


def get_communities(G):

    return algorithms.leiden(G).communities


def community_scores(G, pairs):
    communities = get_communities(G)
    community_of = {}

    for i, community in enumerate(communities):
        for node in community:
            community_of[node] = i

    internal_edges = [0] * len(communities)
    community_size = [len(c) for c in communities]

    for u, v in G.edges():
        if community_of[u] == community_of[v]:
            internal_edges[community_of[u]] += 1

    density = []
    for i in range(len(communities)):
        possible_edges = community_size[i] * (community_size[i] - 1) / 2
        if possible_edges == 0:
            density.append(0)
        else:
            density.append(internal_edges[i] / possible_edges)

    scores = {}
    for u, v in pairs:
        if community_of[u] == community_of[v]:
            scores[(u, v)] = density[community_of[u]]
        else:
            scores[(u, v)] = 0

    return scores


def auc(LP, LN, scores, count):
    larger = 0
    equal = 0

    for _ in range(count):
        lp = random.choice(LP)
        ln = random.choice(LN)

        if scores[lp] > scores[ln]:
            larger += 1
        elif scores[lp] == scores[ln]:
            equal += 1

    return (larger + equal / 2) / count


def evaluate(G):
    result = {method: [] for method in methods}

    for _ in range(10):
        G_train, LP, LN, count = split_graph(G)
        pairs = LP + LN

        scores = preferential_scores(G_train, pairs)
        result["preferential"].append(auc(LP, LN, scores, count))

        scores = adamic_adar_scores(G_train, pairs)
        result["adamic_adar"].append(auc(LP, LN, scores, count))

        scores = community_scores(G_train, pairs)
        result["community"].append(auc(LP, LN, scores, count))

    return result


random.seed(42)

graphs = {
    "erdos_renyi": nx.gnm_random_graph(25000, 25000 * 10 // 2, seed=42),
    "gnutella": load_graph("gnutella.net"),
    "facebook_circles": load_graph("circles.net"),
    "nec": load_graph("nec.net"),
}

for name, G in graphs.items():
    print(name)
    print("nodes:", G.number_of_nodes(), "edges:", G.number_of_edges())

    result = evaluate(G)

    for method in methods:
        values = result[method]
        print(method, "AUC:", round(mean(values) * 100, 2), "std:", round(stdev(values) * 100, 2))

    best = max(methods, key=lambda method: mean(result[method]))
    print("best:", best)
