import networkx as nx


def read_graph(path):
    
    G = nx.DiGraph(name="enron")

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


def make_adjacency_lists(G):

    """
      for each node build adjacency lists for outgoing and ingoing connections
    """
    n = G.number_of_nodes()
    outgoing_adj_list = [[] for _ in range(n)]
    ingoing_adj_list = [[] for _ in range(n)]

    for u, v in G.edges():
        outgoing_adj_list[u].append(v) # nodes reachable from u
        ingoing_adj_list[v].append(u) # nodes that point out to v

    return outgoing_adj_list, ingoing_adj_list


def find_strongly_connected_components(outgoing_adj_list, ingoing_adj_list):

    """
       find strongly connected components by exploring nodes reachable
       from the current node in both forward and backward directions
    """

    remaining_nodes = set(range(len(outgoing_adj_list)))
    sccs_components = []

    while len(remaining_nodes) > 0:
        start = next(iter(remaining_nodes)) # selected one of the remaining unvisited nodes

        stack = [start] 
        forward_step = {start}

        # forward step - DFS
        while len(stack) > 0:
            node = stack.pop()
            for neighbor in outgoing_adj_list[node]:
                # add all unvisited neighbtors to the current node
                if neighbor in remaining_nodes and neighbor not in forward_step:
                    forward_step.add(neighbor)
                    stack.append(neighbor)

        stack = [start]
        backward_step = {start}

        # backward step - reverse DFS
        while len(stack) > 0:

            node = stack.pop()
            for neighbor in ingoing_adj_list[node]:
                # add all unvisited neighbors reachable from the current node
                if neighbor in remaining_nodes and neighbor not in backward_step:
                    backward_step.add(neighbor)
                    stack.append(neighbor)

        # form scc by nodes present in both dfs searches
        component = []
        for node in forward_step:
            if node in backward_step:
                component.append(node)

        sccs_components.append(component)

        # remove the nodes from furter exploration
        for node in component:
            remaining_nodes.remove(node)

    return sccs_components


graph_path = r"C:\Users\Biljana\Desktop\NetworkAnalysis\nets\enron.net"
graph = read_graph(graph_path)

print("number of nodes =", graph.number_of_nodes())
print("number of directed edges =", graph.number_of_edges())

outgoing_adj_list, ingoing_adj_list = make_adjacency_lists(graph)
sccs_components = find_strongly_connected_components(outgoing_adj_list, ingoing_adj_list)

print("number of strongly connected components =", len(sccs_components))
print("size of largest strongly connected component =", max(len(component) for component in sccs_components))
