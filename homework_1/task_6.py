from collections import defaultdict
import networkx as nx


def read_graph(path):

    edges = []
    adj = defaultdict(set)
    out_degree = defaultdict(int)
    in_degree = defaultdict(int)
    G = nx.Graph()

    with open(path, "r", encoding="utf-8") as file:
        for line in file:
            if not line.strip() or line.startswith("#"):
                continue

            parts = line.split()
            if len(parts) < 2:
                continue

            u = int(parts[0])
            v = int(parts[1])

            edges.append((u, v))
            adj[u].add(v)
            adj[v].add(u)
            G.add_edge(u, v)
            out_degree[u] += 1
            in_degree[v] += 1

    return edges, adj, out_degree, in_degree, G


def count_reverse_pairs(edges):
    """count how many edges also appear in the reverse direction"""
    edge_set = set(edges)
    reverse_pairs = 0

    for u, v in edges:
        if (v, u) in edge_set:
            reverse_pairs += 1

    return reverse_pairs


def analyze_graph(path):
    """Compute and print graph statistics for each of the netwroks"""
    edges, adj, out_degree, in_degree, G = read_graph(path)

    nodes = list(adj.keys())
    n = len(nodes)
    m = len(edges)
    degrees = [len(adj[node]) for node in nodes]
    out_values = [out_degree[node] for node in nodes]
    in_values = [in_degree[node] for node in nodes]
    reverse_pairs = count_reverse_pairs(edges)

    print(path)
    print("nodes =", n)
    print("edges =", m)
    print("reverse pairs =", reverse_pairs)
    print("average degree =", sum(degrees) / n)
    print("density =", (2*m) / (n*(n - 1)))
    print("max degree =", max(degrees))
    print("average clustering =", nx.average_clustering(G))
    print("top 5 degrees =", sorted(degrees, reverse=True)[:5])
    print("top 5 out-degrees =", sorted(out_values, reverse=True)[:5])
    print("top 5 in-degrees =", sorted(in_values, reverse=True)[:5])


graph_paths = [
    r"C:\Users\Biljana\Desktop\NetworkAnalysis\nets1\network_1.adj",
    r"C:\Users\Biljana\Desktop\NetworkAnalysis\nets1\network_2.adj",
    r"C:\Users\Biljana\Desktop\NetworkAnalysis\nets1\network_3.adj",
    r"C:\Users\Biljana\Desktop\NetworkAnalysis\nets1\network_4.adj",
    r"C:\Users\Biljana\Desktop\NetworkAnalysis\nets1\network_5.adj",]


for graph_path in graph_paths:
    analyze_graph(graph_path)
