from pathlib import Path
import math
import random
import matplotlib.pyplot as plt
import networkx as nx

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
            parts = line.split()
            if parts:
                i, j = (int(x) - 1 for x in parts[:2])
                graph.add_edge(i, j)

    return graph


def random_walk_sample(graph, fraction=0.15, seed=42):
    rng = random.Random(seed)
    nodes = list(graph.nodes())
    target_size = math.ceil(fraction * graph.number_of_nodes())

    current = rng.choice(nodes)
    visited = {current}

    while len(visited) < target_size:
        neighbors = list(graph.neighbors(current))
        current = rng.choice(neighbors) if neighbors else rng.choice(nodes)
        visited.add(current)

    return graph.subgraph(visited).copy()


def largest_component(graph):
    component = max(nx.connected_components(graph), key=len)
    return graph.subgraph(component).copy()


def degree_distribution(graph):
    distribution = {}
    for _, degree in graph.degree():
        distribution[degree] = distribution.get(degree, 0) + 1
    return dict(sorted(distribution.items()))


def plot_degree_distribution(graph, output_path, title):
    distribution = degree_distribution(graph)
    degrees = [degree for degree in distribution if degree > 0]
    probabilities = [distribution[degree] / graph.number_of_nodes() for degree in degrees]

    plt.figure(figsize=(6, 4))
    plt.loglog(degrees, probabilities, "o", color="#ff6b6b")
    plt.title(title)
    plt.xlabel("Degree k")
    plt.ylabel("P(k)")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.show()
    plt.close()



original = load_graph("social.net")
sampled = random_walk_sample(original)

networks = [
    ("Original network", original),
    ("Sampled network", sampled),
]

plot_degree_distribution(original, "social_degree_distribution.png", "Degree Distribution - Original Social Network")
plot_degree_distribution(sampled, "social_sampled_degree_distribution.png", "Degree Distribution - Sampled Social Network")

for name, graph in networks:
    n = graph.number_of_nodes()
    m = graph.number_of_edges()
    average_degree = 2 * m / n
    clustering = nx.average_clustering(graph)
    distance = nx.average_shortest_path_length(largest_component(graph))
    max_degree = max(degree for _, degree in graph.degree())
    top_degrees = sorted((degree for _, degree in graph.degree()), reverse=True)[:3]

    random_graph = nx.gnm_random_graph(n, m, seed=42)
    random_clustering = nx.average_clustering(random_graph)
    random_distance = nx.average_shortest_path_length(largest_component(random_graph))

    print(name)
    print("-" * len(name))
    print(f"Nodes: {n}")
    print(f"Edges: {m}")
    print(f"Average degree: {average_degree:.4f}")
    print(f"Clustering: {clustering:.4f}")
    print(f"Average distance: {distance:.4f}")
    print(f"Erdos-Renyi clustering: {random_clustering:.4f}")
    print(f"Erdos-Renyi average distance: {random_distance:.4f}")
    print(f"Maximum degree: {max_degree}")
    print(f"Top 3 degrees: {top_degrees}")
    print()

