import streamlit as st
import pandas as pd
import math
from collections import defaultdict
from io import StringIO

st.set_page_config(page_title="SCA Graph Lab: Shortest Path + MST", layout="wide")

# -----------------------------
# Build graph
# -----------------------------
def build_graph_from_df(df: pd.DataFrame, weight_col: str, directed: bool):
    graph = defaultdict(list)
    nodes = set()
    clean_edges = []  # list of (u, v, w)

    for _, row in df.iterrows():
        u = str(row.get("from", "")).strip()
        v = str(row.get("to", "")).strip()
        w = row.get(weight_col)

        if u == "" or v == "" or pd.isna(w):
            continue
        try:
            w = float(w)
        except:
            raise ValueError(f"{weight_col} must be numeric. Problem at edge {u}->{v}")

        nodes.add(u); nodes.add(v)
        graph[u].append((v, w))
        if not directed:
            graph[v].append((u, w))

        clean_edges.append((u, v, w))

    return graph, sorted(nodes), clean_edges


def make_edge_lookup(df, weight_col, directed):
    lookup = {}
    for _, row in df.iterrows():
        u = str(row.get("from", "")).strip()
        v = str(row.get("to", "")).strip()
        w = row.get(weight_col)
        if u == "" or v == "" or pd.isna(w):
            continue
        w = float(w)
        lookup[(u, v)] = w
        if not directed:
            lookup[(v, u)] = w
    return lookup


def reconstruct_path(parent, src, dst):
    if dst not in parent and dst != src:
        return None
    path = [dst]
    cur = dst
    while cur != src:
        cur = parent.get(cur)
        if cur is None:
            return None
        path.append(cur)
    path.reverse()
    return path


def path_breakdown(path, edge_cost_lookup):
    rows = []
    total = 0.0
    for i in range(len(path) - 1):
        u, v = path[i], path[i + 1]
        w = edge_cost_lookup.get((u, v))
        if w is None:
            w = edge_cost_lookup.get((v, u))
        rows.append({"step": i + 1, "from": u, "to": v, "weight": float(w)})
        total += float(w)
    return pd.DataFrame(rows), total


def df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


# -----------------------------
# Shortest path algorithms
# -----------------------------
def dijkstra(graph, nodes, src):
    import heapq
    dist = {n: math.inf for n in nodes}
    parent = {}
    dist[src] = 0.0
    pq = [(0.0, src)]

    while pq:
        d, u = heapq.heappop(pq)
        if d != dist[u]:
            continue
        for v, w in graph[u]:
            if w < 0:
                raise ValueError("Dijkstra cannot be used with negative edge weights.")
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                parent[v] = u
                heapq.heappush(pq, (nd, v))
    return dist, parent


def bellman_ford(edges, nodes, src):
    dist = {n: math.inf for n in nodes}
    parent = {}
    dist[src] = 0.0

    for _ in range(len(nodes) - 1):
        changed = False
        for (u, v, w) in edges:
            if dist[u] != math.inf and dist[u] + w < dist[v]:
                dist[v] = dist[u] + w
                parent[v] = u
                changed = True
        if not changed:
            break

    for (u, v, w) in edges:
        if dist[u] != math.inf and dist[u] + w < dist[v]:
            raise ValueError("Negative weight cycle detected (reachable from source).")
    return dist, parent


def floyd_warshall(df, nodes, directed, weight_col):
    idx = {n: i for i, n in enumerate(nodes)}
    n = len(nodes)

    dist = [[math.inf] * n for _ in range(n)]
    nxt = [[None] * n for _ in range(n)]

    for i in range(n):
        dist[i][i] = 0.0
        nxt[i][i] = nodes[i]

    for _, row in df.iterrows():
        u = str(row.get("from", "")).strip()
        v = str(row.get("to", "")).strip()
        w = row.get(weight_col)
        if u == "" or v == "" or pd.isna(w):
            continue
        w = float(w)

        i, j = idx[u], idx[v]
        if w < dist[i][j]:
            dist[i][j] = w
            nxt[i][j] = v

        if not directed:
            if w < dist[j][i]:
                dist[j][i] = w
                nxt[j][i] = u

    for k in range(n):
        for i in range(n):
            dik = dist[i][k]
            if dik == math.inf:
                continue
            for j in range(n):
                alt = dik + dist[k][j]
                if alt < dist[i][j]:
                    dist[i][j] = alt
                    nxt[i][j] = nxt[i][k]

    for i in range(n):
        if dist[i][i] < 0:
            raise ValueError("Negative cycle detected (Floyd–Warshall).")
    return dist, nxt


def fw_path(nxt, nodes, src, dst):
    idx = {n: i for i, n in enumerate(nodes)}
    i, j = idx[src], idx[dst]
    if nxt[i][j] is None:
        return None
    path = [src]
    while src != dst:
        src = nxt[idx[src]][j]
        if src is None:
            return None
        path.append(src)
    return path


# -----------------------------
# MST algorithms (undirected)
# -----------------------------
def prim_mst(graph, nodes, start):
    import heapq
    visited = set([start])
    pq = []
    mst_edges = []
    total = 0.0

    for v, w in graph[start]:
        heapq.heappush(pq, (w, start, v))

    while pq and len(visited) < len(nodes):
        w, u, v = heapq.heappop(pq)
        if v in visited:
            continue
        visited.add(v)
        mst_edges.append((u, v, w))
        total += w
        for nv, nw in graph[v]:
            if nv not in visited:
                heapq.heappush(pq, (nw, v, nv))

    if len(visited) != len(nodes):
        raise ValueError("Graph is disconnected. MST cannot span all nodes.")
    return mst_edges, total


class DSU:
    def __init__(self, items):
        self.parent = {x: x for x in items}
        self.rank = {x: 0 for x in items}

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.rank[ra] < self.rank[rb]:
            self.parent[ra] = rb
        elif self.rank[ra] > self.rank[rb]:
            self.parent[rb] = ra
        else:
            self.parent[rb] = ra
            self.rank[ra] += 1
        return True


def kruskal_mst(undirected_edges, nodes):
    best = {}
    for u, v, w in undirected_edges:
        if u == v:
            continue
        a, b = sorted([u, v])
        best[(a, b)] = min(best.get((a, b), math.inf), w)

    edges = [(a, b, w) for (a, b), w in best.items()]
    edges.sort(key=lambda x: x[2])

    dsu = DSU(nodes)
    mst_edges = []
    total = 0.0

    for u, v, w in edges:
        if dsu.union(u, v):
            mst_edges.append((u, v, w))
            total += w
        if len(mst_edges) == len(nodes) - 1:
            break

    if len(mst_edges) != len(nodes) - 1:
        raise ValueError("Graph is disconnected. MST cannot span all nodes.")
    return mst_edges, total


# -----------------------------
# UI
# -----------------------------
st.title("🚚 Supply Chain Graph Lab: Shortest Path + MST (+ CSV Export)")

# Weight column selection
st.subheader("1) Choose what the edge weight means")
weight_mode = st.radio("Weight type", ["Distance", "Cost", "Time"], horizontal=True)

weight_map = {"Distance": "distance", "Cost": "cost", "Time": "time"}
weight_col = weight_map[weight_mode]

# Task selection
colL, colR = st.columns([1, 2])

with colL:
    task = st.radio("2) Choose task", ["Shortest Path", "Minimum Spanning Tree (MST)"])

    if task == "Shortest Path":
        algo = st.radio("Algorithm", ["Dijkstra", "Bellman-Ford", "Floyd–Warshall"])
        directed = st.toggle("Directed graph?", value=True)
    else:
        algo = st.radio("Algorithm", ["Prim's", "Kruskal's"])
        directed = st.toggle("Directed graph?", value=False)
        st.caption("MST needs UNDIRECTED graph.")

with colR:
    st.subheader("3) Enter edges (with distance/cost/time)")
    default = pd.DataFrame(
        {
            "from": ["A", "A", "B", "C", "B"],
            "to":   ["B", "C", "C", "D", "D"],
            "distance":[4, 2, 5, 3, 10],
            "cost":    [40, 25, 55, 30, 95],
            "time":    [12, 6, 15, 9, 25],
        }
    )

    edges_df = st.data_editor(default, num_rows="dynamic", use_container_width=True)

# Build graph
try:
    graph, nodes, clean_edges = build_graph_from_df(edges_df, weight_col=weight_col, directed=directed)
    if len(nodes) == 0:
        st.warning("Add at least 1 valid edge to begin.")
        st.stop()
except Exception as e:
    st.error(str(e))
    st.stop()

# Inputs for run
if task == "Shortest Path":
    c1, c2 = st.columns(2)
    with c1:
        src = st.selectbox("Source node", nodes, index=0)
    with c2:
        dst = st.selectbox("Destination node", nodes, index=min(1, len(nodes)-1))
else:
    src = st.selectbox("Start node (Prim's only)", nodes, index=0) if algo == "Prim's" else None
    dst = None

run = st.button("▶ Run", type="primary")

# Storage for export
result_df = None
matrix_df = None
export_name = None

if run:
    edge_lookup = make_edge_lookup(edges_df, weight_col=weight_col, directed=directed)

    try:
        if task == "Shortest Path":
            if algo == "Dijkstra":
                dist, parent = dijkstra(graph, nodes, src)
                best = dist[dst]
                if best == math.inf:
                    st.error("No path exists between source and destination.")
                else:
                    path = reconstruct_path(parent, src, dst)
                    st.success(f"{weight_mode} shortest value: **{best:.4f}**")
                    st.write("**Path:**", " → ".join(path))

                    bd, total = path_breakdown(path, edge_lookup)
                    bd = bd.rename(columns={"weight": weight_mode.lower()})
                    st.write("**Path-wise breakdown**")
                    st.dataframe(bd, use_container_width=True)

                    result_df = bd
                    export_name = f"shortest_path_{algo.lower().replace('–','-').replace(' ', '_')}_{weight_mode.lower()}.csv"

            elif algo == "Bellman-Ford":
                edges = []
                for u, v, w in clean_edges:
                    edges.append((u, v, w))
                    if not directed:
                        edges.append((v, u, w))

                dist, parent = bellman_ford(edges, nodes, src)
                best = dist[dst]
                if best == math.inf:
                    st.error("No path exists between source and destination.")
                else:
                    path = reconstruct_path(parent, src, dst)
                    st.success(f"{weight_mode} shortest value: **{best:.4f}**")
                    st.write("**Path:**", " → ".join(path))

                    bd, total = path_breakdown(path, edge_lookup)
                    bd = bd.rename(columns={"weight": weight_mode.lower()})
                    st.write("**Path-wise breakdown**")
                    st.dataframe(bd, use_container_width=True)

                    result_df = bd
                    export_name = f"shortest_path_{algo.lower().replace('–','-').replace(' ', '_')}_{weight_mode.lower()}.csv"

            else:  # Floyd–Warshall
                dist_matrix, nxt = floyd_warshall(edges_df, nodes, directed=directed, weight_col=weight_col)
                path = fw_path(nxt, nodes, src, dst)

                if path is None:
                    st.error("No path exists between source and destination.")
                else:
                    best = dist_matrix[nodes.index(src)][nodes.index(dst)]
                    st.success(f"{weight_mode} shortest value: **{best:.4f}**")
                    st.write("**Path:**", " → ".join(path))

                    bd, _ = path_breakdown(path, edge_lookup)
                    bd = bd.rename(columns={"weight": weight_mode.lower()})
                    st.write("**Path-wise breakdown**")
                    st.dataframe(bd, use_container_width=True)

                    result_df = bd
                    export_name = f"shortest_path_floyd_warshall_{weight_mode.lower()}.csv"

                st.divider()
                st.subheader(f"All-pairs {weight_mode.lower()} matrix")
                matrix_df = pd.DataFrame(dist_matrix, index=nodes, columns=nodes)
                st.dataframe(matrix_df, use_container_width=True)

        else:
            if directed:
                st.error("MST requires UNDIRECTED graph. Turn off 'Directed graph?'.")
                st.stop()

            if algo == "Prim's":
                mst_edges, total = prim_mst(graph, nodes, src)
            else:
                mst_edges, total = kruskal_mst(clean_edges, nodes)

            st.success(f"MST total {weight_mode.lower()}: **{total:.4f}**")

            mst_df = pd.DataFrame(mst_edges, columns=["u", "v", weight_mode.lower()])
            st.write("**MST edges**")
            st.dataframe(mst_df, use_container_width=True)

            result_df = mst_df
            clean_algo = algo.lower().replace(" ", "_").replace("'", "")
            export_name = f"mst_{clean_algo}_{weight_mode.lower()}.csv"


    except Exception as e:
        st.error(f"Error: {e}")

# -----------------------------
# Export buttons (appear after run)
# -----------------------------
st.divider()
st.subheader("4) Export results")

if result_df is None:
    st.info("Run an algorithm to enable exports.")
else:
    st.download_button(
        label="⬇ Download result as CSV",
        data=df_to_csv_bytes(result_df),
        file_name=export_name or "result.csv",
        mime="text/csv",
    )

    if matrix_df is not None:
        st.download_button(
            label="⬇ Download Floyd–Warshall matrix as CSV",
            data=matrix_df.to_csv(index=True).encode("utf-8"),
            file_name=f"all_pairs_matrix_{weight_mode.lower()}.csv",
            mime="text/csv",
        )
