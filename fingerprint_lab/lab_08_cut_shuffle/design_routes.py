"""design_routes.py — lab_07 (user 2026-11-19: "design a random strong fixed connection such that most differs between
each and every kernel"): fixed routings for n_net networks x H hidden neurons x k strong inputs (of 80), designed so that
  * coverage is balanced: within each network every input is strong floor/ceil(H k / 80) times, and over all networks
    every input is strong equally often (+-1);
  * the strong sets overlap as little as possible between ALL neurons of ALL networks (pairwise shared inputs).
Method: random greedy (least-used inputs first, then least overlap with the sets already chosen), then random swap
search that lowers the sum over pairs of overlap^2 without breaking the coverage counts. Seeded, data-free.

  python design_routes.py TAG N_NET [H 24] [k 8] [seed 0]  -> results/routes_<TAG><n>.npy (80 x H, 1 = strong), n = 0..N_NET-1
      (used by wta_screen.py init=routes<TAG><n>; the weak level stays 0.05)
"""
import itertools
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
N_IN = 80


def overlap_stats(sets):
    S = np.zeros((len(sets), N_IN), np.int32)
    for a, s in enumerate(sets):
        S[a, list(s)] = 1
    O = S @ S.T
    iu = np.triu_indices(len(sets), 1)
    o = O[iu]
    return dict(mean=float(o.mean()), max=int(o.max()), hist=np.bincount(o, minlength=4)[:6].tolist())


def design(n_net, H, k, seed):
    rng = np.random.default_rng(seed)
    use_all = np.zeros(N_IN)
    sets, net_of = [], []
    for n in range(n_net):
        use_net = np.zeros(N_IN)
        for j in range(H):
            S = np.zeros((len(sets), N_IN))
            for a, s in enumerate(sets):
                S[a, list(s)] = 1
            chosen = []
            for _ in range(k):
                ov = S[:, :].T @ (S[:, chosen].sum(1) if chosen else np.zeros(len(sets))) if sets else np.zeros(N_IN)
                score = use_net * 1000 + use_all * 10 + ov + rng.random(N_IN) * 0.5
                score[chosen] = np.inf
                i = int(np.argmin(score))
                chosen.append(i)
            sets.append(set(chosen)); net_of.append(n)
            use_net[chosen] += 1; use_all[chosen] += 1
    # swap search: exchange one input between two sets of the SAME network (keeps every coverage count)
    M = np.zeros((len(sets), N_IN), np.int32)
    for a, s in enumerate(sets):
        M[a, list(s)] = 1
    O = M @ M.T
    np.fill_diagonal(O, 0)
    by_net = [np.where(np.array(net_of) == n)[0] for n in range(n_net)]
    for it in range(200000):
        n = rng.integers(n_net)
        a, b = rng.choice(by_net[n], 2, replace=False)
        ia = rng.choice(np.where((M[a] == 1) & (M[b] == 0))[0]) if ((M[a] == 1) & (M[b] == 0)).any() else None
        ib = rng.choice(np.where((M[b] == 1) & (M[a] == 0))[0]) if ((M[b] == 1) & (M[a] == 0)).any() else None
        if ia is None or ib is None:
            continue
        # a: ia -> ib, b: ib -> ia ; change in sum of overlap^2 over pairs touching a or b
        da = M[:, ib] - M[:, ia]          # overlap change with every set c for set a
        db = M[:, ia] - M[:, ib]
        da[a] = db[b] = 0
        da[b] = 0; db[a] = 0
        new_ab = O[a, b]                  # a and b swap one each way: their mutual overlap is unchanged
        delta = ((O[a] + da) ** 2 - O[a] ** 2).sum() + ((O[b] + db) ** 2 - O[b] ** 2).sum()
        delta -= ((O[a, b] + da[b]) ** 2 - O[a, b] ** 2) + ((O[b, a] + db[a]) ** 2 - O[b, a] ** 2)
        if delta < 0:
            M[a, ia], M[a, ib], M[b, ib], M[b, ia] = 0, 1, 0, 1
            O[a] += da; O[:, a] += da; O[b] += db; O[:, b] += db
            O[a, b] = O[b, a] = new_ab
            np.fill_diagonal(O, 0)
    return [set(np.where(M[a])[0]) for a in range(len(sets))], net_of


def random_sets(n_net, H, k):
    from snnfp.fullwta import sparse_start
    out = []
    for s in range(n_net):
        w = sparse_start(H, k=k, seed=s).reshape(N_IN, H)
        out += [set(np.where(w[:, j] == 1.0)[0]) for j in range(H)]
    return out


if __name__ == "__main__":
    sys.path.insert(0, HERE)
    tag, n_net = sys.argv[1], int(sys.argv[2])
    H, k, seed = (int(sys.argv[i]) if len(sys.argv) > i else d for i, d in ((3, 24), (4, 8), (5, 0)))
    sets, net_of = design(n_net, H, k, seed)
    for n in range(n_net):
        m = np.zeros((N_IN, H))
        for j, a in enumerate([a for a in range(len(sets)) if net_of[a] == n]):
            m[list(sets[a]), j] = 1
        assert (m.sum(0) == k).all()
        np.save(os.path.join(HERE, "results", f"routes_{tag}{n}.npy"), m)
    cov_net = [np.bincount([i for a in range(len(sets)) if net_of[a] == n for i in sets[a]], minlength=N_IN) for n in range(n_net)]
    cov = np.bincount([i for s in sets for i in s], minlength=N_IN)
    rnd = random_sets(n_net, H, k)
    cov_r = np.bincount([i for s in rnd for i in s], minlength=N_IN)
    info = dict(tag=tag, n_net=n_net, H=H, k=k, seed=seed,
                designed=dict(overlap=overlap_stats(sets), coverage_all=[int(cov.min()), int(cov.max())],
                              coverage_per_net=[int(min(c.min() for c in cov_net)), int(max(c.max() for c in cov_net))]),
                random_seeds=dict(overlap=overlap_stats(rnd), coverage_all=[int(cov_r.min()), int(cov_r.max())]))
    json.dump(info, open(os.path.join(HERE, "results", f"routes_{tag}_info.json"), "w"), indent=1)
    print(json.dumps(info, indent=1))
