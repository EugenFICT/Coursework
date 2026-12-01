import random, statistics as st
import networkx as nx
from topology_analysis import build_chordal_ring
from routing import *

def surviving(n, bn, be):
    g = build_chordal_ring(n); g.remove_nodes_from(bn); g.remove_edges_from(be); return g

def exp1(ns=(16, 64, 100, 256, 500)):
    print("== E1: безвідмовний ONE-TO-ONE vs BFS")
    for n in ns:
        R = Ring(n); g = build_chordal_ring(n)
        dist = nx.single_source_shortest_path_length(g, 0)
        ex = [one_to_one(R, 0, t)['hops'] - dist[t] for t in range(1, n)]
        print(n, "оптимальних %.1f%%" % (100 * sum(e == 0 for e in ex) / len(ex)),
              "сер.надлишок %.3f" % st.mean(ex), "макс %d" % max(ex), "сер.hops %.3f" % st.mean(
              [one_to_one(R, 0, t)['hops'] for t in range(1, n)]), "BFS L %.3f" % st.mean(list(dist.values())[1:]))

def exp2(n=64, fracs=(0.05, .1, .2, .3, .4), mode="node", trials=40, pairs=60, seed=3):
    print(f"== E2: ONE-TO-ONE з відмовами {mode}, N={n}")
    rnd = random.Random(seed)
    for p in fracs:
        succ = tot = 0; stretch = []; back = []; reach = 0
        for _ in range(trials):
            if mode == "node":
                bn = set(rnd.sample(range(n), round(p * n))); be = set()
            else:
                g0 = build_chordal_ring(n); E = list(g0.edges()); bn = set()
                be = {frozenset(e) for e in rnd.sample(E, round(p * len(E)))}
            R = Ring(n, bn, be); g = surviving(n, bn, [tuple(e) for e in be])
            alive = [v for v in range(n) if v not in bn]
            for _ in range(pairs):
                s, t = rnd.sample(alive, 2); tot += 1
                connected = nx.has_path(g, s, t); reach += connected
                r = one_to_one(R, s, t)
                if r:
                    succ += 1; opt = nx.shortest_path_length(g, s, t)
                    stretch.append(r['hops'] / opt); back.append(r['backtracks'])
        print(f"p={p:.2f} доставлено {succ/tot:.4f} (досяжних {reach/tot:.4f}) stretch {st.mean(stretch):.3f} "
              f"макс {max(stretch):.2f} відкатів/маршрут {st.mean(back):.3f}")

def exp3(n=64, fracs=(0, .05, .1, .2, .3, .4), trials=60, seed=5):
    print(f"== E3: ONE-TO-ALL, N={n}")
    rnd = random.Random(seed)
    for p in fracs:
        cov = []; rounds = []; fill = []; byp = []
        for _ in range(trials):
            bn = set(rnd.sample(range(n), round(p * n)))
            R = Ring(n, bn); g = surviving(n, bn, [])
            src = rnd.choice([v for v in range(n) if v not in bn])
            r = one_to_all(R, src); comp = nx.node_connected_component(g, src)
            cov.append(len(r['informed']) / len(comp)); rounds.append(r['rounds']); fill.append(r['fill_rounds']); byp.append(r['bypass'])
        print(f"p={p:.2f} покриття {st.mean(cov):.4f} раундів {st.mean(rounds):.2f} (макс {max(rounds)}) фаза2 {st.mean(fill):.2f} обходів {st.mean(byp):.2f}")
    for m in (100, 500, 999):
        R = Ring(m); r = one_to_all(R, 7); print("безвідмовно N=%d: охоплено %d/%d, раундів %d (фаза2 %d), повідомлень %d" % (m, len(r['informed']), m, r['rounds'], r['fill_rounds'], r['msgs']))

def exp4(n=64, fracs=(0, .05, .1, .2, .3), trials=8, seed=7):
    print(f"== E4: ALL-TO-ALL, N={n}")
    rnd = random.Random(seed)
    for p in fracs:
        dl = []; rd = []; mh = []; rr = []; mhb = []; dlb = []
        for _ in range(trials):
            bn = set(rnd.sample(range(n), round(p * n)))
            R = Ring(n, bn); r = all_to_all(R); b = all_to_all_direct(R)
            dl.append(r['delivered'] / r['expected']); rd.append(r['rounds']); mh.append(r['msg_hops']); rr.append(r['reroutes'])
            dlb.append(b['delivered'] / b['expected']); mhb.append(b['msg_hops'])
            if p == 0: assert r['delivered'] == r['expected']
        print(f"p={p:.2f} A: доставлено {st.mean(dl):.4f} раундів {st.mean(rd):.2f} msg-hops {st.mean(mh):.0f} перенапр. {st.mean(rr):.0f} | B: доставлено {st.mean(dlb):.4f} msg-hops {st.mean(mhb):.0f}")

if __name__ == "__main__":
    exp1(); exp2(mode="node"); exp2(mode="edge", fracs=(0.05, .1, .2, .3)); exp3(); exp4()
