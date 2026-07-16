import math
from collections import Counter
import matplotlib.pyplot as plt
import networkx as nx
import networkx as nx


def read_graph(path):
    
    G = nx.DiGraph(name="lucene")
    with open(path, "r", encoding="utf-8") as file:
        file.readline()

        for line in file:
            if line.startswith("*"):
                break

            node = line.split('"')
            G.add_node(int(node[0]) - 1, label=node[1])

        for line in file:
            i, j = (int(x) - 1 for x in line.split()[:2])
            G.add_edge(i, j)

    return G



def degree_distribution(degrees):
    
    """ compute degree values and corresponing probabilites """
    counts = Counter(degrees)
    total = len(degrees)
    k_values = sorted(k for k in counts if k > 0)
    p_values = [counts[k] / total for k in k_values]
    return k_values, p_values


def mle_gamma(degrees, k_min):

    """ estimate gamma for distributions that follow power law"""
    tail = [k for k in degrees if k >= k_min]
    if len(tail) == 0:
        return float("nan"), 0

    log_sum = 0
    for k in tail:
        log_sum += math.log(k / (k_min-0.5))

    gamma = 1+len(tail)/log_sum

    return gamma, len(tail)


    
def plot_degree_distributions(k_total, p_total, k_in, p_in, k_out, p_out):
    
    """ plot total, in and out-degree distributions on log-log scale """
    plt.figure(figsize=(8, 6))
    plt.scatter(k_total, p_total, s=28, color="#315E70", alpha=0.85, label="total degree")
    plt.scatter(k_in, p_in, s=28, color="#2A9D8F", alpha=0.85, label="in-degree")
    plt.scatter(k_out, p_out, s=28, color="#EA8268", alpha=0.85, label="out-degree")
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("Degree k")
    plt.ylabel("Proabability pk")
    plt.legend()
    plt.grid(alpha=1.0)
    plt.tight_layout()
    plt.savefig("lucene_degree_distributions.pdf", dpi=200)
    plt.close()


def print_gamma_estimates(total_degrees, in_degrees, out_degrees, k_min_values):
    
    """ gamma estimates for different k_min values """
    for k_min in k_min_values:
        gamma_total, n_total = mle_gamma(total_degrees, k_min)
        gamma_in, n_in = mle_gamma(in_degrees, k_min)
        gamma_out, n_out = mle_gamma(out_degrees, k_min)

        print("k_min =", k_min)
        print("total degree: gamma =", gamma_total, ", n_tail =", n_total)
        print("in-degree: gamma =", gamma_in, ", n_tail =", n_in)
        print("out-degree: gamma =", gamma_out, ", n_tail =", n_out)


graph_path = r"C:\Users\Biljana\Desktop\NetworkAnalysis\nets2\lucene.net"

graph = read_graph(graph_path)

#   graph info
print("graph =", graph.name)
print("nodes =", graph.number_of_nodes())
print("unique directed edges =", graph.number_of_edges())
print("zero total degree =", sum(1 for _, degree in graph.degree() if degree == 0))
print("zero in-degree =", sum(1 for _, degree in graph.in_degree() if degree == 0))
print("zero out-degree =", sum(1 for _, degree in graph.out_degree() if degree == 0))
print("max total degree =", max(degree for _, degree in graph.degree()))
print("max in-degree =", max(degree for _, degree in graph.in_degree()))
print("max out-degree =", max(degree for _, degree in graph.out_degree()))

total_degrees = [degree for _, degree in graph.degree()]
in_degrees = [degree for _, degree in graph.in_degree()]
out_degrees = [degree for _, degree in graph.out_degree()]

# compute degree distributions 
k_total, p_total = degree_distribution(total_degrees)
k_in, p_in = degree_distribution(in_degrees)
k_out, p_out = degree_distribution(out_degrees)

plot_degree_distributions(k_total, p_total, k_in, p_in, k_out, p_out)
print_gamma_estimates(total_degrees, in_degrees, out_degrees, [3, 4, 5])
