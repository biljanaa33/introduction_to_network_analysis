import networkx as nx

def load_graph(path):
    graph = nx.Graph()

    with open(path, "r", encoding="utf-8") as file:
        file.readline()

        for line in file:
            if line.startswith("*"):
                break

            parts = line.strip().split("\"")
            node_id = int(parts[0]) - 1
            label = parts[1]
            graph.add_node(node_id, label=label)

        for line in file:
            i, j = (int(x) - 1 for x in line.split()[:2])
            graph.add_edge(i, j)

    return graph


def find_node(graph, label):
    for node, data in graph.nodes(data=True):
        if data["label"] == label:
            return node

def node_name(graph, node):
    return graph.nodes[node]["label"]


def top_nodes(graph, scores, n=5):
    ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    return [(node_name(graph, node), value) for node, value in ordered[:n]]



graph = load_graph("dolphins.net")
sn100 = find_node(graph, "SN100")

betweenness = nx.betweenness_centrality(graph)
closeness = nx.closeness_centrality(graph)



print("Dolphins network")
print(f"Nodes: {graph.number_of_nodes()}")
print(f"Edges: {graph.number_of_edges()}")
print()

print("Top 5 by betweenness centrality:")
print()
for label, value in top_nodes(graph, betweenness, n=5):
        print(f"{label}: {value:.6f}")
print()

print("Top 5 by closeness centrality:")

for label, value in top_nodes(graph, closeness, n=5):
    print(f"{label}: {value:.6f}")

