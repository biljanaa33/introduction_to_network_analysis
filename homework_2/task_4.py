import random
from collections import defaultdict
from math import log2
from pathlib import Path
from statistics import mean
import matplotlib.pyplot as plt
import networkx as nx
from cdlib import NodeClustering
from cdlib.algorithms import infomap
from networkx.algorithms.community import (
    fast_label_propagation_communities,
    louvain_communities,
)


def girvan_newman_graph(mu):
    G = nx.Graph(name="girvan_newman")

    for i in range(24):
        G.add_node(i, cluster=1)
    for i in range(24, 48):
        G.add_node(i, cluster=2)
    for i in range(48, 72):
        G.add_node(i, cluster=3)

    within_cluster_prob = 20 / 23 * (1 - mu)
    between_cluster_prob = 20 / 48 * mu

    for i in range(71):
        for j in range(i + 1, 72):
            same_cluster = G.nodes[i]["cluster"] == G.nodes[j]["cluster"]
            probability = within_cluster_prob if same_cluster else between_cluster_prob

            if random.random() < probability:
                G.add_edge(i, j)

    return G


def load_lfr_net(path):
    G = nx.Graph()
    communities = defaultdict(list)
    mode = None

    with open(path, "r", encoding="utf-8") as file:
        for raw_line in file:
            line = raw_line.strip()

            if not line or line.startswith("#"):
                continue

            lower = line.lower()

            if lower.startswith("*vertices"):
                mode = "vertices"
                continue

            if lower.startswith("*edges") or lower.startswith("*arcs"):
                mode = "edges"
                continue

            if mode == "vertices":
                parts = line.split()
                node = int(parts[0]) - 1
                label = parts[1].strip('"')
                community_id = int(parts[-1])

                G.add_node(node, label=label, community=community_id)
                communities[community_id].append(node)

            elif mode == "edges":
                u, v = (int(x) - 1 for x in line.split()[:2])

                if u != v:
                    G.add_edge(u, v)

    return G, list(communities.values())


def lfr_files_for_mu(lfr_dir, mu_code):
    return sorted(
        lfr_dir.glob(f"LFR_{mu_code}_*.net"),
        key=lambda path: int(path.stem.split("_")[-1]),
    )


def run_louvain(G):
    communities = louvain_communities(G, seed=42)
    return [list(c) for c in communities]


def run_flpa(G):
    communities = fast_label_propagation_communities(nx.Graph(G), seed=42)
    return [list(c) for c in communities]


def run_infomap(G):
    result = infomap(G)
    return [list(c) for c in result.communities]


def complete_partition(G, partition):
    complete = [list(community) for community in partition if community]
    assigned_nodes = {node for community in complete for node in community}

    for node in G.nodes:
        if node not in assigned_nodes:
            complete.append([node])

    return complete


def compute_nmi(G, reference_partition, detected_partition):
    H = nx.Graph(G)
    reference = NodeClustering(reference_partition, H, method_name="reference")
    detected = NodeClustering(detected_partition, H, method_name="detected")
    return reference.normalized_mutual_information(detected).score


def compute_nvi(G, reference_partition, detected_partition):
    H = nx.Graph(G)
    reference = NodeClustering(reference_partition, H, method_name="reference")
    detected = NodeClustering(detected_partition, H, method_name="detected")
    vi = reference.variation_of_information(detected).score
    return vi / log2(H.number_of_nodes())


algorithms = {
    "louvain": run_louvain,
    "flpa": run_flpa,
    "infomap": run_infomap,
}

algorithm_colors = {
    "louvain": "#6A4C93",
    "flpa": "#F77F00",
    "infomap": "#2A9D8F",
}


mu_values = [0, 0.1, 0.2, 0.3, 0.4, 0.5]
num_runs = 25
girvan_partition = [
    list(range(0, 24)),
    list(range(24, 48)),
    list(range(48, 72)),
]
girvan_results = {name: [] for name in algorithms}

for mu in mu_values:
    scores = {name: [] for name in algorithms}

    for _ in range(num_runs):
        G = girvan_newman_graph(mu)

        for name, algorithm in algorithms.items():
            detected_partition = complete_partition(G, algorithm(G))
            scores[name].append(compute_nmi(G, girvan_partition, detected_partition))

    for name in algorithms:
        girvan_results[name].append(mean(scores[name]))

plt.figure(figsize=(8, 5))

for name, scores in girvan_results.items():
    plt.plot(mu_values, scores, marker="o", color=algorithm_colors[name], label=name)

plt.xlabel(r"Mixing parameter $\mu$")
plt.ylabel("Average NMI")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("girvan_newman_nmi.pdf", dpi=300, bbox_inches="tight")
plt.show()


mu_codes = ["00", "02", "04", "06", "08"]
mu_values_lfr = [int(code) / 10 for code in mu_codes]
lfr_dir = Path(__file__).with_name("LFR") / "LFR"
lfr_results = {name: [] for name in algorithms}

for mu_code in mu_codes:
    scores = {name: [] for name in algorithms}

    for path in lfr_files_for_mu(lfr_dir, mu_code):
        G, planted_partition = load_lfr_net(path)

        for name, algorithm in algorithms.items():
            detected_partition = complete_partition(G, algorithm(G))
            scores[name].append(compute_nmi(G, planted_partition, detected_partition))

    for name in algorithms:
        lfr_results[name].append(mean(scores[name]))

plt.figure(figsize=(8, 5))

for name, scores in lfr_results.items():
    plt.plot(mu_values_lfr, scores, marker="o", color=algorithm_colors[name], label=name)

plt.xlabel(r"Mixing parameter $\mu$")
plt.ylabel("Average NMI")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("lfr_nmi.pdf", dpi=300, bbox_inches="tight")
plt.show()


average_degrees = [8, 16, 24, 32, 40]
er_nodes = 1000
er_runs = 25
er_results = {name: [] for name in algorithms}

for average_degree in average_degrees:
    scores = {name: [] for name in algorithms}
    number_of_edges = er_nodes * average_degree // 2

    for run in range(er_runs):
        G = nx.gnm_random_graph(
            er_nodes,
            number_of_edges,
            seed=average_degree * 1000 + run,
        )
        connected_components = [list(component) for component in nx.connected_components(G)]

        for name, algorithm in algorithms.items():
            detected_partition = complete_partition(G, algorithm(G))
            scores[name].append(compute_nvi(G, connected_components, detected_partition))

    for name in algorithms:
        er_results[name].append(mean(scores[name]))

plt.figure(figsize=(8, 5))

for name, scores in er_results.items():
    plt.plot(average_degrees, scores, marker="o", color=algorithm_colors[name], label=name)

plt.xlabel("Average node degree")
plt.ylabel("Average NVI")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("erdos_renyi_nvi.pdf", dpi=300, bbox_inches="tight")
plt.show()
