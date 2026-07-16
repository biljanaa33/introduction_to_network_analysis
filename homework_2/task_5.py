from collections import Counter
from statistics import mean, stdev
import networkx as nx
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def load_graph(path):
    G = nx.DiGraph(name=path)

    with open(path, "r", encoding="utf-8") as file:
        n_vertices = int(file.readline().split()[1])

        for _ in range(n_vertices):
            line = file.readline().rstrip("\n")
            parts = line.split("\"")

            node = int(parts[0].strip()) - 1
            doi = parts[1]
            journal = int(parts[2].strip())
            year = int(doi.rsplit("-", 1)[1])

            G.add_node(node, doi=doi, journal=journal, year=year)

        file.readline()

        for line in file:
            if line.strip():
                u, v = (int(x) - 1 for x in line.split()[:2])
                G.add_edge(u, v)

    return G


def split_nodes(G, train_end_year, test_year):
    train_nodes = [node for node, data in G.nodes(data=True) if data["year"] <= train_end_year]
    test_nodes = [node for node, data in G.nodes(data=True) if data["year"] == test_year]
    return train_nodes, test_nodes


def distribution(G, nodes, attribute):
    return Counter(G.nodes[node][attribute] for node in nodes)


def print_distribution(title, counts):
    total = sum(counts.values())

    print(title)
    print("-" * len(title))
    for label in sorted(counts):
        percentage = 100 * counts[label] / total
        print(f"{label}: {counts[label]} ({percentage:.2f}%)")
    print()


def baseline_predictions(G, train_nodes, test_nodes):
    train_labels = {node: G.nodes[node]["journal"] for node in train_nodes}
    global_majority = Counter(train_labels.values()).most_common(1)[0][0]

    predictions = []
    for node in test_nodes:
        votes = Counter()

        for neighbor in G.successors(node):
            if neighbor in train_labels:
                votes[train_labels[neighbor]] += 1

        for neighbor in G.predecessors(node):
            if neighbor in train_labels:
                votes[train_labels[neighbor]] += 1

        predictions.append(votes.most_common(1)[0][0] if votes else global_majority)

    return predictions


def build_features(G, nodes, label_index, n_journals):
    X = np.zeros((len(nodes), 2 * n_journals + 5), dtype=float)

    for row, node in enumerate(nodes):
        journal_counts = np.zeros(n_journals, dtype=float)
        labeled_neighbors = 0

        for neighbor in G.successors(node):
            journal_index = label_index[neighbor]
            if journal_index >= 0:
                journal_counts[journal_index] += 1
                labeled_neighbors += 1

        for neighbor in G.predecessors(node):
            journal_index = label_index[neighbor]
            if journal_index >= 0:
                journal_counts[journal_index] += 1
                labeled_neighbors += 1

        total_degree = G.degree(node)
        offset = 2 * n_journals

        X[row, 0:n_journals] = journal_counts
        X[row, n_journals:offset] = journal_counts / max(labeled_neighbors, 1)
        X[row, offset] = G.out_degree(node)
        X[row, offset + 1] = G.in_degree(node)
        X[row, offset + 2] = total_degree
        X[row, offset + 3] = np.count_nonzero(journal_counts)
        X[row, offset + 4] = labeled_neighbors / max(total_degree, 1)

    return X


def logistic_regression_scores(X_train, X_test, y_train, y_test, runs):
    model = make_pipeline(
        StandardScaler(with_mean=False),
        LogisticRegression(max_iter=2000),
    )

    scores = []
    for _ in range(runs):
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        scores.append(accuracy_score(y_test, predictions))

    return scores


G = load_graph("aps_2008_2013.net")
train_nodes, test_nodes = split_nodes(G, 2012, 2013)

journals = sorted({G.nodes[node]["journal"] for node in train_nodes})
journal_to_index = {journal: index for index, journal in enumerate(journals)}

label_index = np.full(G.number_of_nodes(), -1, dtype=int)
for node in train_nodes:
    label_index[node] = journal_to_index[G.nodes[node]["journal"]]

X_train = build_features(G, train_nodes, label_index, len(journals))
X_test = build_features(G, test_nodes, label_index, len(journals))

y_train = np.array([journal_to_index[G.nodes[node]["journal"]] for node in train_nodes])
y_test = np.array([journal_to_index[G.nodes[node]["journal"]] for node in test_nodes])
y_test_journals = [G.nodes[node]["journal"] for node in test_nodes]

baseline_accuracy = accuracy_score(
    y_test_journals,
    baseline_predictions(G, train_nodes, test_nodes),
)
lr_scores = logistic_regression_scores(X_train, X_test, y_train, y_test, runs=10)

print("Nodes:", G.number_of_nodes())
print("Edges:", G.number_of_edges())
print("Training papers:", len(train_nodes))
print("Test papers:", len(test_nodes))
print("Features:", X_train.shape[1])
print()

print_distribution("Papers per year", distribution(G, list(G.nodes), "year"))
print_distribution("Journals in full dataset", distribution(G, list(G.nodes), "journal"))
print_distribution("Journals in training set", distribution(G, train_nodes, "journal"))
print_distribution("Journals in test set", distribution(G, test_nodes, "journal"))

print("Baseline accuracy:", round(baseline_accuracy * 100, 2))
print("Logistic regression accuracy:", round(mean(lr_scores) * 100, 2))
print("Standard deviation:", round(stdev(lr_scores) * 100, 4))
print("Improvement:", round((mean(lr_scores) - baseline_accuracy) * 100, 2))
print("Run accuracies:", [round(score * 100, 2) for score in lr_scores])
