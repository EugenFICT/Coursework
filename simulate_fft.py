"""Розділ 3: симуляція паралельного ШПФ на P вузлах з відмовами каналів за потоком Пуассона.
Запуск:  python3 simulate_fft.py          (потрібні topology_analysis.py, routing.py поруч)
Усі часові величини -- умовні одиниці моделі (t_s, t_w, t_c), а не вимірювання на реальному обладнанні."""
import math, random, statistics as st, sys
import numpy as np
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from topology_analysis import build_chordal_ring, build_torus, build_hypercube, best_factor
from routing import Ring, one_to_one, one_to_all, all_to_all

PARAMS = dict(n=1 << 16, ts=20.0, tw=0.1, tc=0.02)   # n точок; t_s -- старт, t_w -- час слова, t_c -- час на точку/етап
T0 = 1000.0                                           # номінальний горизонт для задання інтенсивності відмов


# ------------------------------------------------------------------ 1. Чисельне паралельне ШПФ (бінарний обмін)
def bitrev(x, bits):
    return int(format(x, f"0{bits}b")[::-1], 2) if bits else 0

def parallel_fft(x, P):
    """DIF-ШПФ з розподілом по P вузлах: d етапів обміну блоками з партнером p XOR 2^(d-1-t), далі локальні ШПФ."""
    n, m, d = len(x), len(x) // P, P.bit_length() - 1
    a = np.asarray(x, dtype=complex).copy()
    for t in range(d):
        bit, half = d - 1 - t, n >> (t + 1)
        new = a.copy()
        for p in range(P):
            idx = np.arange(p * m, (p + 1) * m)
            if ((p >> bit) & 1) == 0:                     # вузол тримає "верхню" половину пари, отримує b від партнера
                new[idx] = a[idx] + a[idx + half]
            else:                                         # вузол тримає b, отримує a від партнера
                k = idx % half
                new[idx] = (a[idx - half] - a[idx]) * np.exp(-2j * np.pi * k / (2 * half))
        a = new
    out = np.empty(n, dtype=complex)
    for p in range(P):                                    # локальні ШПФ розміру m; частоти X[bitrev(p) + P*j]
        out[bitrev(p, d) + P * np.arange(m)] = np.fft.fft(a[p * m:(p + 1) * m])
    return out

def stage_pairs(P, t):
    bit = P.bit_length() - 2 - t
    return [(p, p ^ (1 << bit)) for p in range(P)]


# ------------------------------------------------------------------ 2. Топології та маршрутизація
def ft_route(src, dst, neighbors, est, ok):
    """Універсальний відмовостійкий маршрут (евристичний DFS з відкатом) для базових топологій."""
    visited, path = {src}, [src]
    def cands(u):
        c = sorted((est(v, dst), v) for v in neighbors(u) if v not in visited and ok(u, v))
        return [v for _, v in c]
    stack = [cands(src)]
    while stack:
        nxt = None
        while stack[-1]:
            v = stack[-1].pop(0)
            if v not in visited:
                nxt = v; break
        if nxt is None:
            stack.pop(); path.pop()
            if not path:
                return None
            continue
        visited.add(nxt); path.append(nxt)
        if nxt == dst:
            return path
        stack.append(cands(nxt))
    return None

class Topo:
    def __init__(self, name, P):
        self.name, self.P = name, P
        self.g = {"ring": lambda: nx.cycle_graph(P), "torus": lambda: build_torus(P),
                  "cube": lambda: build_hypercube(P.bit_length() - 1), "chord": lambda: build_chordal_ring(P)}[name.split("_")[0]]()
        self.edges = [frozenset(e) for e in self.g.edges()]
        self.ft = name.endswith("_ft") or name == "chord"
        if name.startswith("torus"):
            self.R, self.C = best_factor(P)               # R <= C
    def _ok(self, bad):
        return lambda u, v: frozenset((u, v)) not in bad
    def route(self, s, t, bad):
        P, kind = self.P, self.name.split("_")[0]
        if s == t:
            return [s]
        if kind == "chord":
            r = one_to_one(Ring(P, (), bad), s, t); return r["path"] if r else None
        if kind == "cube":
            if self.ft:
                return ft_route(s, t, lambda u: [u ^ (1 << k) for k in range(P.bit_length() - 1)],
                                lambda v, d: bin(v ^ d).count("1"), self._ok(bad))
            path, cur = [s], s                            # e-cube: виправлення бітів від молодшого до старшого
            for k in range(P.bit_length() - 1):
                if (cur ^ t) >> k & 1:
                    cur ^= 1 << k; path.append(cur)
            return path if all(frozenset(e) not in bad for e in zip(path, path[1:])) else None
        if kind == "ring":
            fw = (t - s) % P; step = 1 if fw <= P - fw else -1
            path = [s]
            while path[-1] != t:
                path.append((path[-1] + step) % P)
            return path if all(frozenset(e) not in bad for e in zip(path, path[1:])) else None
        R, C = self.R, self.C                             # тор R x C
        pos = lambda i: divmod(i, C)
        if self.ft:
            def nb(u):
                r, c = pos(u); out = []
                for v in (((r + 1) % R) * C + c, ((r - 1) % R) * C + c, r * C + (c + 1) % C, r * C + (c - 1) % C):
                    if v != u and v not in out: out.append(v)
                return out
            def est(v, d):
                (r1, c1), (r2, c2) = pos(v), pos(d)
                return min(abs(r1 - r2), R - abs(r1 - r2)) + min(abs(c1 - c2), C - abs(c1 - c2))
            return ft_route(s, t, nb, est, self._ok(bad))
        (r1, c1), (r2, c2) = pos(s), pos(t); path, r, c = [s], r1, c1   # XY-маршрутизація (спочатку по колонках)
        dc = (c2 - c1) % C; sc = 1 if dc <= C - dc else -1
        while c != c2:
            c = (c + sc) % C; path.append(r * C + c)
        dr = (r2 - r1) % R; sr = 1 if dr <= R - dr else -1
        while r != r2:
            r = (r + sr) % R; path.append(r * C + c)
        return path if all(frozenset(e) not in bad for e in zip(path, path[1:])) else None


# ------------------------------------------------------------------ 3. Подієва модель виконання ШПФ
def run_fft(top, P, fail_times, par=PARAMS):
    """Етапи синхронні (бар'єр). Повідомлення резервують канали (FIFO, store-and-forward), час кожного
    переходу t_s + t_w*m. Відмови, що сталися до початку етапу, відомі маршрутизатору (припущення)."""
    n, ts, tw, tc = par["n"], par["ts"], par["tw"], par["tc"]
    m, d = n // P, P.bit_length() - 1
    t, comm, hops, extra, undelivered, msgs = 0.0, 0.0, 0, 0, 0, 0
    for st_i in range(d):
        bad = {e for e, tf in fail_times.items() if tf <= t}
        free, done, t0 = {}, t, t
        for s, q in stage_pairs(P, st_i):
            msgs += 1
            path = top.route(s, q, bad)
            if path is None:
                undelivered += 1; continue
            base = top.route(s, q, set())
            tt = t0
            for a, b in zip(path, path[1:]):
                start = max(tt, free.get((a, b), 0.0)); tt = start + ts + tw * m; free[(a, b)] = tt
            hops += len(path) - 1; extra += len(path) > len(base); done = max(done, tt)
        if undelivered:
            return dict(ok=False, undelivered=undelivered, msgs=msgs, time=None, hops=hops, extra=extra)
        comm += done - t0; t = done + tc * m                 # локальна комп. частина етапу
    t += tc * m * (int(math.log2(n)) - d)                    # локальні етапи
    return dict(ok=True, undelivered=0, msgs=msgs, time=t, comm=comm, hops=hops, extra=extra)

def poisson_failures(top, f, rng):
    """Час першої відмови кожного каналу ~ Exp(lambda), lambda = -ln(1-f)/T0: частка f каналів відмовляє до T0."""
    lam = -math.log(1 - f) / T0 if f > 0 else 0.0
    return {e: rng.expovariate(lam) for e in top.edges} if lam else {}


CONFIGS = ["ring", "torus", "torus_ft", "cube", "cube_ft", "chord"]
LABEL = {"ring": "Кільце", "torus": "Тор (XY)", "torus_ft": "Тор + FT", "cube": "Гіперкуб (e-cube)",
         "cube_ft": "Гіперкуб + FT", "chord": "Хордове кільце + FT (запропоноване)"}

def experiment_fault_free(Ps=(16, 64, 256)):
    print("== F1: безвідмовне виконання, n=2^16")
    for P in Ps:
        for c in CONFIGS:
            r = run_fft(Topo(c, P), P, {})
            print(f"P={P:4d} {LABEL[c]:38s} T={r['time']:9.1f} comm={r['comm']:8.1f} hops={r['hops']}")

def experiment_poisson(P=64, fs=(0.005, 0.01, 0.02, 0.05, 0.10), runs=300, seed=2024):
    print(f"== F2: ШПФ з відмовами каналів (Пуассон), P={P}, {runs} прогонів")
    rows = {}
    base = {c: run_fft(Topo(c, P), P, {})["time"] for c in CONFIGS}
    tops = {c: Topo(c, P) for c in CONFIGS}
    for f in fs:
        for c in CONFIGS:
            rng = random.Random(seed + int(f * 1e4)); ok = 0; times = []; extra = []; und = []
            for _ in range(runs):
                r = run_fft(tops[c], P, poisson_failures(tops[c], f, rng))
                ok += r["ok"]; extra.append(r["extra"]); und.append(r["undelivered"])
                if r["ok"]: times.append(r["time"])
            rows[(f, c)] = (ok / runs, (st.mean(times) / base[c]) if times else float("nan"), st.mean(extra))
            print(f"f={f:.3f} {LABEL[c]:38s} завершено {ok/runs:.3f} T/T0 {rows[(f,c)][1]:.3f} обходів/прогін {st.mean(extra):.2f}")
    return rows

def experiment_collectives(N=64, fs=(0.02, 0.05, 0.10, 0.20), trials=30, seed=77):
    print(f"== F3: колективні операції з відмовами вузлів і каналів (Пуассон), N={N}")
    d = N.bit_length() - 1; rng = random.Random(seed); out = {}
    for f in fs:
        lam = -math.log(1 - f) / T0
        co = dict(ch_cov=[], hc_cov=[], ch_a2a=[], hc_a2a=[], ch_rounds=[], ch_byp=[])
        for _ in range(trials):
            bn = {v for v in range(N) if rng.expovariate(lam) <= T0}
            alive = [v for v in range(N) if v not in bn]
            if len(alive) < 2: continue
            gc, gh = build_chordal_ring(N), build_hypercube(d)
            bec = {frozenset(e) for e in gc.edges() if rng.expovariate(lam) <= T0}
            beh = {frozenset(e) for e in gh.edges() if rng.expovariate(lam) <= T0}
            src = rng.choice(alive)
            # ONE-TO-ALL
            R = Ring(N, bn, bec); r = one_to_all(R, src)
            h = gc.copy(); h.remove_nodes_from(bn); h.remove_edges_from([tuple(e) for e in bec])
            co["ch_cov"].append(len(r["informed"]) / len(nx.node_connected_component(h, src))); co["ch_rounds"].append(r["rounds"]); co["ch_byp"].append(r["bypass"])
            inf = {src}                                    # статична розсилка гіперкубом (без обходів)
            for k in range(d):
                for v in list(inf):
                    w = v ^ (1 << k)
                    if w not in bn and frozenset((v, w)) not in beh: inf.add(w)
            h2 = gh.copy(); h2.remove_nodes_from(bn); h2.remove_edges_from([tuple(e) for e in beh])
            co["hc_cov"].append(len(inf) / len(nx.node_connected_component(h2, src)))
            # ALL-TO-ALL
            a = all_to_all(R); co["ch_a2a"].append(a["delivered"] / a["expected"]); 
            ok = tot = 0
            for s in alive:
                for t in alive:
                    if s == t: continue
                    tot += 1; cur = s; good = True
                    for k in range(d):
                        if (cur ^ t) >> k & 1:
                            w = cur ^ (1 << k)
                            if w in bn or frozenset((cur, w)) in beh: good = False; break
                            cur = w
                    ok += good
            co["hc_a2a"].append(ok / tot)
        out[f] = {k: st.mean(v) for k, v in co.items()}
        print(f"f={f:.2f}", {k: round(v, 4) for k, v in out[f].items()})
    return out


if __name__ == "__main__":
    # перевірка коректності чисельного ШПФ
    rng = np.random.default_rng(1)
    for P in (4, 16, 64):
        x = rng.standard_normal(1 << 12) + 1j * rng.standard_normal(1 << 12)
        err = np.max(np.abs(parallel_fft(x, P) - np.fft.fft(x)))
        print(f"перевірка ШПФ: n=4096, P={P}: max|X_par - X_numpy| = {err:.2e}")
        assert err < 1e-8
    experiment_fault_free()
    rows = experiment_poisson()
    col = experiment_collectives()
    fs = sorted({k[0] for k in rows})
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for c in CONFIGS:
        ax[0].plot([f * 100 for f in fs], [rows[(f, c)][0] for f in fs], "o-", label=LABEL[c])
        ax[1].plot([f * 100 for f in fs], [rows[(f, c)][2] for f in fs], "o-", label=LABEL[c])
    ax[0].set_ylabel("Частка завершених прогонів ШПФ"); ax[1].set_ylabel("Маршрутів-обходів за прогін")
    for a in ax: a.set_xlabel("Частка відмовивших каналів до T0, %"); a.grid(alpha=.3)
    ax[0].legend(fontsize=7)
    plt.tight_layout(); plt.savefig("fig_sim.png", dpi=200)
