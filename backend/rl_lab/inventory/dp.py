import itertools

import numpy as np
from scipy import stats

from rl_lab.inventory.env import InventoryParams


def poisson_moments(lam, cap):
    k = np.arange(cap + 1)
    pmf = stats.poisson.pmf(k, lam)
    sf = stats.poisson.sf(k - 1, lam)
    cum_kp = np.concatenate([[0.0], np.cumsum(k * pmf)])[: cap + 1]
    e_sold = cum_kp + k * sf
    e_left = k - e_sold
    e_unmet = lam - e_sold
    return pmf, sf, e_sold, e_left, e_unmet


def generic_moments(pmf_full, cap):
    pmf_full = np.asarray(pmf_full, dtype=np.float64)
    K = len(pmf_full)
    d = np.arange(K)
    y = np.arange(cap + 1)[:, None]
    sold = np.minimum(y, d[None, :])
    e_sold = (sold * pmf_full[None, :]).sum(axis=1)
    e_left = ((y - sold) * pmf_full[None, :]).sum(axis=1)
    e_unmet = ((d[None, :] - sold) * pmf_full[None, :]).sum(axis=1)
    pmf = np.zeros(cap + 1)
    pmf[: min(K, cap + 1)] = pmf_full[: cap + 1]
    sf = np.array([pmf_full[j:].sum() for j in range(cap + 1)])
    return pmf, sf, e_sold, e_left, e_unmet


def expected_next(V_next, pmf, sf, cap):
    out = np.empty(cap + 1)
    for y in range(cap + 1):
        out[y] = np.dot(pmf[:y], V_next[y:0:-1]) + sf[y] * V_next[0]
    return out


def solve(params: InventoryParams, start_weekday=0, pmf_fn=None, tol=1e-9, pmf_seq=None):
    p = params
    T, C = p.horizon, p.capacity
    acts = np.arange(p.max_order // p.order_step + 1)
    qty = acts * p.order_step
    inv = np.arange(C + 1)
    y = np.minimum(inv[:, None] + qty[None, :], C)
    received = y - inv[:, None]
    V = np.zeros((T + 1, C + 1))
    Q = np.zeros((T, C + 1, len(acts)))
    policy = np.zeros((T, C + 1), dtype=np.int64)
    for t in range(T - 1, -1, -1):
        w = (start_weekday + t) % 7
        lam = p.lambdas[w]
        if pmf_seq is not None:
            pmf, sf, e_sold, e_left, e_unmet = generic_moments(pmf_seq[t], C)
        elif pmf_fn is None:
            pmf, sf, e_sold, e_left, e_unmet = poisson_moments(lam, C)
        else:
            pmf, sf, e_sold, e_left, e_unmet = generic_moments(pmf_fn(w), C)
        last = t == T - 1
        G = p.price * e_sold - p.holding_cost * e_left - p.stockout_penalty * e_unmet
        if last:
            G = G + p.salvage_value * e_left
        G = G + expected_next(V[t + 1], pmf, sf, C)
        q = G[y] - p.unit_cost * received - np.where(received > 0, p.order_cost, 0.0)
        Q[t] = q
        best = q.max(axis=1, keepdims=True)
        policy[t] = np.argmax(q >= best - tol, axis=1)
        V[t] = q[np.arange(C + 1), policy[t]]
    return {"V": V, "Q": Q, "policy": policy, "start_weekday": start_weekday}


def expected_optimal(params: InventoryParams, sol):
    inits = np.arange(params.initial_min, params.initial_max + 1)
    return float(sol["V"][0, inits].mean())


def evaluate_policy_exact(params, table, start_weekday=0, pmf_fn=None):
    p = params
    T, C = p.horizon, p.capacity
    V = np.zeros((T + 1, C + 1))
    inv = np.arange(C + 1)
    for t in range(T - 1, -1, -1):
        w = (start_weekday + t) % 7
        if pmf_fn is None:
            pmf, sf, e_sold, e_left, e_unmet = poisson_moments(p.lambdas[w], C)
        else:
            pmf, sf, e_sold, e_left, e_unmet = generic_moments(pmf_fn(w), C)
        G = p.price * e_sold - p.holding_cost * e_left - p.stockout_penalty * e_unmet
        if t == T - 1:
            G = G + p.salvage_value * e_left
        G = G + expected_next(V[t + 1], pmf, sf, C)
        q = table[t] * p.order_step
        y = np.minimum(inv + q, C)
        rec = y - inv
        V[t] = G[y] - p.unit_cost * rec - np.where(rec > 0, p.order_cost, 0.0)
    return V


def brute_force_markov(params: InventoryParams, pmf_full, start_weekday=0):
    p = params
    T, C = p.horizon, p.capacity
    acts = list(range(p.max_order // p.order_step + 1))
    states = list(range(C + 1))
    best_val, best_pol = -np.inf, None
    per_t = list(itertools.product(acts, repeat=len(states)))
    for pol in itertools.product(per_t, repeat=T):
        table = np.array(pol)
        V = evaluate_by_enumeration(params, table, pmf_full)
        val = np.mean([V[i] for i in range(p.initial_min, p.initial_max + 1)])
        if val > best_val + 1e-12:
            best_val, best_pol = val, table
    return best_val, best_pol


def evaluate_by_enumeration(params, table, pmf_full):
    p = params
    T, C = p.horizon, p.capacity
    support = [(d, float(pr)) for d, pr in enumerate(pmf_full) if pr > 0]
    memo = {}

    def rec(t, i):
        if (t, i) in memo:
            return memo[(t, i)]
        if t == T:
            return 0.0
        q = int(table[t][i]) * p.order_step
        received = min(q, C - i)
        stock = i + received
        total = 0.0
        for d, pr in support:
            sold = min(stock, d)
            unmet = d - sold
            end = stock - sold
            r = (p.price * sold - p.unit_cost * received - (p.order_cost if received > 0 else 0.0)
                 - p.holding_cost * end - p.stockout_penalty * unmet + (p.salvage_value * end if t == T - 1 else 0.0))
            total += pr * (r + rec(t + 1, end))
        memo[(t, i)] = total
        return total

    return {i: rec(0, i) for i in range(C + 1)}
