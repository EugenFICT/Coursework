"""Розділ 1: побудова топологій, метрики, відмовостійкість, графіки."""
import math, random, itertools, csv
from collections import deque
import networkx as nx
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def chord_steps(n):
    """Множина кроків {2^k : 2^k <= n//2}, k >= 0 (k = 0 -- базове кільце)."""
    s, k = [], 0
    while 2 ** k <= n // 2:
        s.append(2 ** k); k += 1
    return s

def build_chordal_ring(n):
    g = nx.Graph(); g.add_nodes_from(range(n))
    for i in range(n):
        for s in chord_steps(n):
            g.add_edge(i, (i + s) % n)
            g.add_edge(i, (i - s) % n)
    return g

def best_factor(n):
    a = int(math.isqrt(n))
    while n % a: a -= 1
    return a, n // a

def build_torus(n):
    a, b = best_factor(n)
    g = nx.Graph(); g.add_nodes_from(range(n))
    idx = lambda r, c: (r % a) * b + (c % b)
    for r in range(a):
        for c in range(b):
            for u in (idx(r + 1, c), idx(r - 1, c), idx(r, c + 1), idx(r, c - 1)):
                if u != idx(r, c): g.add_edge(idx(r, c), u)
    return g

def build_hypercube(d):
    n = 1 << d
    g = nx.Graph(); g.add_nodes_from(range(n))
    for i in range(n):
        for k in range(d): g.add_edge(i, i ^ (1 << k))
    return g

def bfs_from_zero(g):
    """Усі розглянуті графи вершинно-транзитивні -> достатньо BFS з вузла 0."""
    dist = {0: 0}; q = deque([0])
    while q:
        u = q.popleft()
        for v in g[u]:
            if v not in dist: dist[v] = dist[u] + 1; q.append(v)
    n = g.number_of_nodes()
    return max(dist.values()), sum(dist.values()) / (n - 1)

def metrics(g, kappa=False):
    diam, aspl = bfs_from_zero(g)
    degs = [d for _, d in g.degree()]
    r = dict(n=g.number_of_nodes(), edges=g.number_of_edges(), deg_min=min(degs),
             deg_max=max(degs), diameter=diam, aspl=round(aspl, 3))
    if kappa: r["kappa"] = nx.node_connectivity(g)
    return r

def survival(g, p, trials=300, seed=1):
    """Частка випробувань, де після видалення round(p*n) випадкових вузлів граф лишається зв'язним."""
    rnd = random.Random(seed); n = g.number_of_nodes(); m = max(1, round(p * n)); ok = 0
    for _ in range(trials):
        dead = set(rnd.sample(range(n), m))
        h = g.subgraph([v for v in g if v not in dead])
        ok += nx.is_connected(h)
    return ok / trials

if __name__ == "__main__":
    # перевірка вершинної транзитивності: BFS з 0 == повний підрахунок
    for n in (16, 50, 64):
        g = build_chordal_ring(n)
        assert nx.diameter(g) == bfs_from_zero(g)[0]
        assert abs(nx.average_shortest_path_length(g) - bfs_from_zero(g)[1]) < 1e-9
    # гіперкуб є підграфом хордового кільця при N = 2^d
    for d in range(3, 10):
        n = 1 << d
        gc, gh = build_chordal_ring(n), build_hypercube(d)
        assert all(gc.has_edge(u, v) for u, v in gh.edges())
    print("перевірки OK")

    rows = []
    for d in range(3, 10):
        n = 1 << d
        for name, g in (("ChordalRing", build_chordal_ring(n)), ("Hypercube", build_hypercube(d)), ("Torus", build_torus(n))):
            m = metrics(g, kappa=(n <= 128)); m["topology"] = name; rows.append(m)
    for r in rows: print(r)

    print("--- довільні N")
    other = []
    for n in (10, 20, 50, 100, 200, 500, 999):
        for name, g in (("ChordalRing", build_chordal_ring(n)), ("Torus", build_torus(n))):
            m = metrics(g); m["topology"] = name; other.append(m); print(m, best_factor(n) if name=="Torus" else chord_steps(n))

    print("--- виживання (N=64, 256)")
    surv = {}
    for n, d in ((64, 6), (256, 8)):
        for name, g in (("ChordalRing", build_chordal_ring(n)), ("Hypercube", build_hypercube(d)), ("Torus", build_torus(n))):
            surv[(n, name)] = [survival(g, p) for p in (0.05, 0.1, 0.2, 0.3, 0.4)]
            print(n, name, surv[(n, name)])

    # графіки
    ns = [1 << d for d in range(3, 10)]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for name in ("ChordalRing", "Hypercube", "Torus"):
        sel = [r for r in rows if r["topology"] == name]
        ax[0].plot(ns, [r["diameter"] for r in sel], "o-", label=name)
        ax[1].plot(ns, [r["aspl"] for r in sel], "o-", label=name)
        ax[2].plot(ns, [r["deg_max"] for r in sel], "o-", label=name)
    for a, t in zip(ax, ("Діаметр", "Середня довжина найкоротшого шляху", "Максимальний степінь вершини")):
        a.set_xscale("log", base=2); a.set_xlabel("N"); a.set_title(t); a.grid(alpha=.3); a.legend()
    plt.tight_layout(); plt.savefig("fig_metrics.png", dpi=200); plt.close()

    ps = (0.05, 0.1, 0.2, 0.3, 0.4)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for a, n in zip(ax, (64, 256)):
        for name in ("ChordalRing", "Hypercube", "Torus"):
            a.plot([p * 100 for p in ps], surv[(n, name)], "o-", label=name)
        a.set_title(f"N = {n}"); a.set_xlabel("Частка відмовивших вузлів, %"); a.grid(alpha=.3); a.legend()
    ax[0].set_ylabel("Ймовірність зв'язності")
    plt.tight_layout(); plt.savefig("fig_survival.png", dpi=200); plt.close()

    g = build_chordal_ring(16)
    pos = {i: (math.cos(2 * math.pi * i / 16), math.sin(2 * math.pi * i / 16)) for i in g}
    fig, a = plt.subplots(figsize=(6, 6))
    ring = [(i, (i + 1) % 16) for i in range(16)]
    ch = [e for e in g.edges() if e not in ring and (e[1], e[0]) not in ring]
    nx.draw_networkx_edges(g, pos, edgelist=ch, edge_color="tab:red", alpha=.45, ax=a)
    nx.draw_networkx_edges(g, pos, edgelist=ring, width=2, ax=a)
    nx.draw_networkx_nodes(g, pos, node_color="white", edgecolors="black", node_size=420, ax=a)
    nx.draw_networkx_labels(g, pos, font_size=9, ax=a); a.axis("off")
    plt.tight_layout(); plt.savefig("fig_n16.png", dpi=200); plt.close()
