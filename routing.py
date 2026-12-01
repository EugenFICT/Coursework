"""Розділ 2: топологічно-орієнтована маршрутизація в хордовому кільці C_N(1,2,4,...).
Алгоритми НЕ використовують Дейкстру/BFS: наступний вузол обчислюється арифметично за індексами.
networkx застосовується лише в експериментах (еталон оптимальності), не в алгоритмах."""
from topology_analysis import chord_steps


class Ring:
    """Хордове кільце з множиною несправних вузлів і ребер."""

    def __init__(self, n, bad_nodes=(), bad_edges=()):
        self.n = n
        self.steps = chord_steps(n)
        self.sset = set(self.steps)
        self.d = n.bit_length() - 1                      # floor(log2 n)
        self.bad_nodes = set(bad_nodes)
        self.bad_edges = {frozenset(e) for e in bad_edges}
        self._nb = {}

    def signed(self, r):
        """Зведення різниці індексів до діапазону (-n/2, n/2]."""
        r %= self.n
        return r if r <= self.n // 2 else r - self.n

    def neighbors(self, i):
        if i not in self._nb:
            out = []
            for s in self.steps:                         # порядок: кільце, потім хорди зростаючого кроку
                for v in ((i + s) % self.n, (i - s) % self.n):
                    if v not in out:
                        out.append(v)
            self._nb[i] = out
        return self._nb[i]

    def link_ok(self, u, v):
        return v not in self.bad_nodes and frozenset((u, v)) not in self.bad_edges

    def est(self, r):
        """Оцінка кількості переходів до цілі за відстанню r = (dst - cur) mod n:
        жадібне наближення до найближчого степеня двійки (зсув у знаковому двійковому поданні)."""
        r = abs(self.signed(r)); h = 0
        while r:
            lo = 1 << (r.bit_length() - 1)               # lo <= r, lo належить S
            hi = lo << 1
            s = hi if (hi in self.sset and hi - r < r - lo) else lo
            r = abs(r - s); h += 1
        return h


# ---------------------------------------------------------------- ONE-TO-ONE
def one_to_one(R, src, dst):
    """Маршрут src -> dst. Повертає dict(path, hops, backtracks) або None.
    1) Кандидати -- сусіди поточного вузла (i +- 2^k), що не відмовили і ще не відвідані.
    2) Ранжування кандидатів за est((dst - v) mod n): спочатку ті, що наближають до цілі.
    3) Якщо кращі кандидати недоступні, береться наступний за рангом (обхід відмови);
       у глухому куті -- відкат на попередній вузол (visited передається в заголовку)."""
    if src in R.bad_nodes or dst in R.bad_nodes:
        return None
    if src == dst:
        return dict(path=[src], hops=0, backtracks=0)
    visited, path = {src}, [src]

    def candidates(u):
        c = [(R.est(dst - v), abs(R.signed(dst - v)), v) for v in R.neighbors(u)
             if v not in visited and R.link_ok(u, v)]
        c.sort()
        return [v for *_, v in c]

    stack, hops, back = [candidates(src)], 0, 0
    while stack:
        lst, nxt = stack[-1], None
        while lst:
            v = lst.pop(0)
            if v not in visited:
                nxt = v; break
        if nxt is None:                                   # глухий кут: відкат
            stack.pop(); path.pop()
            if not path:
                return None
            hops += 1; back += 1
            continue
        visited.add(nxt); path.append(nxt); hops += 1
        if nxt == dst:
            return dict(path=path, hops=hops, backtracks=back)
        stack.append(candidates(nxt))
    return None


# ---------------------------------------------------------------- ONE-TO-ALL
def _relay(R, v, w):
    """2-переходовий обхід v -> x -> w через справного спільного сусіда."""
    nw = set(R.neighbors(w))
    for x in R.neighbors(v):
        if x in nw and x not in R.bad_nodes and R.link_ok(v, x) and R.link_ok(x, w):
            return x
    return None


def one_to_all(R, src):
    """Розсилка з src. Фаза 1: гіперкубна розсилка за d кроків у відносних мітках u=(v-src) mod n
    (партнер u XOR 2^k -- завжди сусід по хорді 2^k), з 2-переходовим обходом несправного ребра.
    Фаза 2 (відновлення): незаінформовані справні вузли отримують повідомлення від заінформованих сусідів
    (модель одного порту: відправник надсилає не більше одного повідомлення за раунд)."""
    n, d = R.n, R.d
    if src in R.bad_nodes:
        return None
    inf, rounds, msgs, bypass = {src}, 0, 0, 0
    for k in range(d):
        new, extra = set(), 0
        for v in list(inf):
            u = (v - src) % n
            if u >= 1 << d:
                continue
            w = (src + (u ^ (1 << k))) % n
            if w in inf or w in R.bad_nodes:
                continue
            if R.link_ok(v, w):
                new.add(w); msgs += 1
            else:
                x = _relay(R, v, w)
                if x is not None:
                    new.update((w, x)); msgs += 2; bypass += 1; extra = 1
        inf |= new
        rounds += 1 + extra
    fill = 0
    while True:
        used, got = set(), []
        for w in range(n):
            if w in inf or w in R.bad_nodes:
                continue
            for v in R.neighbors(w):
                if v in inf and v not in used and R.link_ok(v, w):
                    used.add(v); got.append(w); break
        if not got:
            break
        inf.update(got); msgs += len(got); rounds += 1; fill += 1
    return dict(informed=inf, rounds=rounds, msgs=msgs, bypass=bypass, fill_rounds=fill)


# ---------------------------------------------------------------- ALL-TO-ALL (personalized), n = 2^d
def all_to_all(R):
    """Рекурсивний обмін по вимірах k = 0..d-1: вузол v передає партнеру v XOR 2^k усі повідомлення,
    адресат яких відрізняється від v у біті k (пакет із N/2 повідомлень). Відмови:
    ребро -- обхід через спільного сусіда (+1 раунд); вузол-партнер -- повідомлення пересилаються
    окремо алгоритмом ONE-TO-ONE безпосередньо до адресата."""
    n, d = R.n, R.d
    assert n == 1 << d, "реалізовано для N = 2^d"
    alive = [v for v in range(n) if v not in R.bad_nodes]
    hold = {v: {(v, t) for t in alive if t != v} for v in alive}
    delivered, lost = set(), 0
    rounds = hopcount = reroutes = bypass = 0

    def reroute(v, msgs):
        nonlocal hopcount, reroutes, lost
        longest = 0
        for m in msgs:
            r = one_to_one(R, v, m[1])
            if r:
                hopcount += r['hops']; reroutes += 1; delivered.add(m); longest = max(longest, r['hops'])
            else:
                lost += 1
        return longest

    for k in range(d):
        moves, step = [], 1
        for v in alive:
            bundle = [m for m in hold[v] if ((m[1] >> k) & 1) != ((v >> k) & 1)]
            if not bundle:
                continue
            w = v ^ (1 << k)
            if w not in R.bad_nodes and R.link_ok(v, w):
                moves.append((v, w, bundle)); hopcount += len(bundle); continue
            x = None if w in R.bad_nodes else _relay(R, v, w)
            if x is not None:
                moves.append((v, w, bundle)); hopcount += 2 * len(bundle); bypass += 1; step = max(step, 2)
            else:
                hold[v] -= set(bundle); step = max(step, reroute(v, bundle))
        for v, w, b in moves:
            hold[v] -= set(b); hold[w] |= set(b)
        rounds += step
    for v in alive:
        delivered |= {m for m in hold[v] if m[1] == v}
    return dict(delivered=len(delivered), expected=len(alive) * (len(alive) - 1), rounds=rounds,
                msg_hops=hopcount, reroutes=reroutes, bypass=bypass, lost=lost)


def all_to_all_direct(R):
    """Варіант B (для порівняння): кожне повідомлення маршрутизується окремо алгоритмом ONE-TO-ONE."""
    alive = [v for v in range(R.n) if v not in R.bad_nodes]
    ok = hops = 0
    for s in alive:
        for t in alive:
            if s != t:
                r = one_to_one(R, s, t)
                if r:
                    ok += 1; hops += r['hops']
    return dict(delivered=ok, expected=len(alive) * (len(alive) - 1), msg_hops=hops)
