import random, statistics as st
import networkx as nx
from topology_analysis import build_chordal_ring
from routing import *

rnd = random.Random(11)
# 1) валідність маршрутів: кожен перехід -- ребро, жодного несправного вузла/ребра
bad = 0
for n in (16, 64, 100, 256):
    g0 = build_chordal_ring(n); E = list(g0.edges())
    for _ in range(300):
        bn = set(rnd.sample(range(n), rnd.randint(0, n // 3)))
        be = {frozenset(e) for e in rnd.sample(E, rnd.randint(0, len(E) // 5))}
        R = Ring(n, bn, be); alive = [v for v in range(n) if v not in bn]
        s, t = rnd.sample(alive, 2); r = one_to_one(R, s, t)
        g = g0.copy(); g.remove_nodes_from(bn); g.remove_edges_from([tuple(e) for e in be])
        if r is None:
            assert not nx.has_path(g, s, t), "пропущено досяжну ціль"
        else:
            p = r['path']; assert p[0] == s and p[-1] == t and len(set(p)) == len(p)
            assert all(g0.has_edge(a, b) and R.link_ok(a, b) for a, b in zip(p, p[1:]))
print("ONE-TO-ONE: валідність і повнота OK (1200 випадків)")

# 2) ONE-TO-ALL з відмовами ребер
n = 64; print("== ONE-TO-ALL, відмови ребер, N=64")
g0 = build_chordal_ring(n); E = list(g0.edges())
for p in (0.05, .1, .2, .3):
    cov, rd, bp, fl = [], [], [], []
    for _ in range(60):
        be = {frozenset(e) for e in rnd.sample(E, round(p * len(E)))}
        R = Ring(n, (), be); g = g0.copy(); g.remove_edges_from([tuple(e) for e in be])
        r = one_to_all(R, rnd.randrange(n)); comp = nx.node_connected_component(g, 0)
        cov.append(len(r['informed']) / n); rd.append(r['rounds']); bp.append(r['bypass']); fl.append(r['fill_rounds'])
    print(f"p={p:.2f} покриття {st.mean(cov):.4f} раундів {st.mean(rd):.2f} (макс {max(rd)}) обходів {st.mean(bp):.2f} фаза2 {st.mean(fl):.2f}")

# 3) ALL-TO-ALL з відмовами ребер
print("== ALL-TO-ALL, відмови ребер, N=64")
for p in (0.05, .1, .2):
    dl, rd, byp, rr = [], [], [], []
    for _ in range(6):
        be = {frozenset(e) for e in rnd.sample(E, round(p * len(E)))}
        R = Ring(n, (), be); r = all_to_all(R)
        dl.append(r['delivered'] / r['expected']); rd.append(r['rounds']); byp.append(r['bypass']); rr.append(r['reroutes'])
    print(f"p={p:.2f} доставлено {st.mean(dl):.4f} раундів {st.mean(rd):.2f} обходів {st.mean(byp):.1f} перенапр. {st.mean(rr):.0f}")

# 4) масштаб ONE-TO-ONE: N=512, 20% вузлів
n = 512; bn = set(rnd.sample(range(n), 100)); R = Ring(n, bn); alive = [v for v in range(n) if v not in bn]
hs = [one_to_one(R, *rnd.sample(alive, 2)) for _ in range(500)]
print("N=512, 20%% відмов: доставлено %d/500, сер. переходів %.2f, відкатів %d" % (sum(h is not None for h in hs), st.mean(h['hops'] for h in hs if h), sum(h['backtracks'] for h in hs if h)))
