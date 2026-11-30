"""Exact MILP of the UTDRP-DP as stated in Section 3 of the manuscript, with parcel-specific payloads.

Revised version: loaded-flight power and reload weights belong to the parcel actually carried. On a loaded arc,
the drone carries the parcel of the next customer it serves; the variables pi[i,d] (loaded-power increment of the
carried parcel) and om[i,d] (its weight) are propagated along loaded arcs and fixed at the served customer, and
their products with the binary loaded-arc and reload indicators are linearized exactly (McCormick, binary factor).
With payload='standardized', the model of the previous version (common parcel weight q_bar) is obtained.

The model is built with the OR-Tools linear-solver wrapper (pywraplp) and can be solved with SCIP or
exported in MPS format for other solvers. Node 0 is the depot departure copy 0+, node n+1 the depot
return copy 0-, and nodes 1..n are customers.
"""
ROOT = __import__('pathlib').Path(__import__('os').environ.get('UTDRP_ROOT', __import__('os').getcwd()))
HERE_DIR = __import__('os').path.dirname(__import__('os').path.abspath(__file__))
import math
import sys
from dataclasses import dataclass, field
from typing import Dict, Tuple

REPO = str(ROOT)
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from ortools.linear_solver import pywraplp  # noqa: E402

from src.distance_utils import euclidean_distance, manhattan_distance  # noqa: E402
from src.heuristics.nils import _eligible_customer_ids  # noqa: E402
from src.drone_state import parcel_power_per_min, parcel_weight  # noqa: E402


@dataclass
class Milp:
    solver: object
    var: Dict[str, Dict]
    data: Dict[str, object]
    counts: Dict[str, int] = field(default_factory=dict)


def instance_data(instance, beta=None):
    n = instance.num_customers
    S, E = 0, n + 1
    C = list(range(1, n + 1))
    K = list(instance.truck_ids())
    D = list(instance.drone_ids())
    xy = dict(instance.coordinate_map())
    xy[E] = xy[0]
    A = [(S, j) for j in C] + [(i, j) for i in C for j in C if i != j] + [(i, E) for i in C]
    cmap = instance.customer_map()
    trucks = {k: instance.trucks[k - 1] for k in K}
    drones = {d: instance.drones[d - 1] for d in D}
    qbar = {d: float(drones[d].parcel_weight_kg) for d in D}
    assert len(set(qbar.values())) == 1, 'common parcel weight expected'
    return dict(
        n=n, S=S, E=E, C=C, K=K, D=D, A=A, xy=xy, cmap=cmap, trucks=trucks, drones=drones,
        qbar=next(iter(qbar.values())), chi={i: (1 if i in _eligible_customer_ids(instance) else 0) for i in C},
        beta=float(instance.metadata.get('battery_slack_ratio', 0.10) if beta is None else beta),
        Tmax=float(instance.constants.max_shift_minutes),
        th=instance.constants.handling_time_s / 60.0, trel=instance.constants.reload_time_s / 60.0,
        tswap=instance.constants.swap_time_s / 60.0,
        pi={i: float(instance.priority_penalties[cmap[i].priority]) for i in C},
        dK={(i, j): manhattan_distance(xy[i], xy[j]) for (i, j) in A},
        dD={(i, j): euclidean_distance(xy[i], xy[j]) for (i, j) in A},
    )


def build(instance, backend='SCIP', beta=None, mtz=True, payload='customer'):
    g = instance_data(instance, beta)
    g['payload'] = payload
    S, E, C, K, D, A = g['S'], g['E'], g['C'], g['K'], g['D'], g['A']
    n, Tmax, cmap = g['n'], g['Tmax'], g['cmap']
    s = pywraplp.Solver.CreateSolver(backend)
    if s is None:
        raise RuntimeError(f'backend {backend} unavailable')
    inf = s.infinity()
    V = [S] + C + [E]
    into = {j: [i for (i, jj) in A if jj == j] for j in V}
    outof = {i: [j for (ii, j) in A if ii == i] for i in V}
    tK = {(i, j, k): g['dK'][(i, j)] / g['trucks'][k].speed_kmph * 60.0 for (i, j) in A for k in K}
    tD = {(i, j, d): g['dD'][(i, j)] / g['drones'][d].speed_kmph * 60.0 for (i, j) in A for d in D}
    srv = {i: float(cmap[i].service_time_min) for i in C}

    x = {(i, j, k): s.BoolVar(f'x_{i}_{j}_{k}') for (i, j) in A for k in K}
    y = {(i, j, d): s.BoolVar(f'y_{i}_{j}_{d}') for (i, j) in A for d in D}
    lam = {(i, j, d): s.BoolVar(f'lam_{i}_{j}_{d}') for (i, j) in A for d in D}
    sK = {(i, k): s.BoolVar(f'sK_{i}_{k}') for i in C for k in K}
    sD = {(i, d): s.BoolVar(f'sD_{i}_{d}') for i in C for d in D}
    rho = {(i, d, k): s.BoolVar(f'rho_{i}_{d}_{k}') for i in C for d in D for k in K}
    sig = {(i, d, k): s.BoolVar(f'sig_{i}_{d}_{k}') for i in C for d in D for k in K}
    u = {(i, d, k): s.BoolVar(f'u_{i}_{d}_{k}') for i in C for d in D for k in K}
    w = {(i, k): s.NumVar(0.0, g['trucks'][k].capacity_kg, f'w_{i}_{k}') for i in [S] + C for k in K}
    B = {d: float(g['drones'][d].max_battery_wh) for d in D}
    barr = {(i, d): s.NumVar(0.0, B[d], f'barr_{i}_{d}') for i in C + [E] for d in D}
    bdep = {(i, d): s.NumVar(0.0, B[d], f'bdep_{i}_{d}') for i in [S] + C for d in D}
    aK = {(i, k): s.NumVar(0.0, Tmax, f'aK_{i}_{k}') for i in V for k in K}
    lK = {(i, k): s.NumVar(0.0, Tmax, f'lK_{i}_{k}') for i in V for k in K}
    aD = {(i, d): s.NumVar(0.0, Tmax, f'aD_{i}_{d}') for i in V for d in D}
    lD = {(i, d): s.NumVar(0.0, Tmax, f'lD_{i}_{d}') for i in V for d in D}
    rK = {(i, k): s.NumVar(0.0, Tmax, f'rK_{i}_{k}') for i in C for k in K}
    rD = {(i, d): s.NumVar(0.0, Tmax, f'rD_{i}_{d}') for i in C for d in D}
    Mw = Tmax
    omK = {(i, d, k): s.NumVar(0.0, Mw, f'omK_{i}_{d}_{k}') for i in C for d in D for k in K}
    omD = {(i, d, k): s.NumVar(0.0, Mw, f'omD_{i}_{d}_{k}') for i in C for d in D for k in K}
    zK = {(i, k): s.NumVar(0.0, Tmax, f'zetaK_{i}_{k}') for i in C for k in K}
    zD = {(i, d): s.NumVar(0.0, Tmax, f'zetaD_{i}_{d}') for i in C for d in D}
    L = {i: s.NumVar(0.0, inf, f'L_{i}') for i in C}
    Th = {i: s.NumVar(0.0, inf, f'Theta_{i}') for i in C}

    def vin_x(i, k):
        return sum(x[(h, i, k)] for h in into[i])

    def vin_y(i, d):
        return sum(y[(h, i, d)] for h in into[i])

    # (7)-(8): depot departure and return, at most one route per vehicle
    for k in K:
        s.Add(sum(x[(S, j, k)] for j in C) == sum(x[(i, E, k)] for i in C))
        s.Add(sum(x[(S, j, k)] for j in C) <= 1)
    for d in D:
        s.Add(sum(y[(S, j, d)] for j in C) == sum(y[(i, E, d)] for i in C))
        s.Add(sum(y[(S, j, d)] for j in C) <= 1)
    # (9)-(10): flow conservation
    for j in C:
        for k in K:
            s.Add(vin_x(j, k) == sum(x[(j, h, k)] for h in outof[j]))
        for d in D:
            s.Add(vin_y(j, d) == sum(y[(j, h, d)] for h in outof[j]))
    # (11): exclusive service; (12)-(13) service-visit links; (14) payload; (15) eligibility
    for i in C:
        s.Add(sum(sK[(i, k)] for k in K) + sum(sD[(i, d)] for d in D) == 1)
        for k in K:
            s.Add(sK[(i, k)] <= vin_x(i, k))
        for d in D:
            s.Add(sD[(i, d)] <= vin_y(i, d))
            if cmap[i].demand_kg > g['drones'][d].capacity_kg:
                s.Add(sD[(i, d)] == 0)
            if not g['chi'][i]:
                s.Add(sD[(i, d)] == 0)
        # (16) one truck per customer node; (17) one visit per drone and node
        s.Add(sum(vin_x(i, k) for k in K) <= 1)
        for d in D:
            s.Add(vin_y(i, d) <= 1)
    # (18)-(22): parcel state
    for (i, j) in A:
        for d in D:
            s.Add(lam[(i, j, d)] <= y[(i, j, d)])
    for i in C:
        for d in D:
            lam_in = sum(lam[(h, i, d)] for h in into[i])
            lam_out = sum(lam[(i, h, d)] for h in outof[i])
            s.Add(sD[(i, d)] <= lam_in)
            s.Add(lam_out == lam_in - sD[(i, d)] + sum(rho[(i, d, k)] for k in K))
            s.Add(sum(rho[(i, d, k)] for k in K) <= 1)
    for d in D:
        s.Add(sum(lam[(i, E, d)] for i in C) == 0)
    # parcel identity: loaded-power increment pi and weight om of the parcel carried when departing a node
    elig = [i for i in C if g['chi'][i] and any(cmap[i].demand_kg <= g['drones'][d].capacity_kg for d in D)]
    hetero = payload == 'customer' and bool(elig)
    if hetero:
        rinc = {(i, d): parcel_power_per_min(instance, d, i) - float(g['drones'][d].energy_per_min_when_empty)
                for i in elig for d in D}
        wq = {(i, d): parcel_weight(instance, d, i) for i in elig for d in D}
        rlo = {d: min(rinc[(i, d)] for i in elig) for d in D}
        rhi = {d: max(rinc[(i, d)] for i in elig) for d in D}
        qlo = {d: min(wq[(i, d)] for i in elig) for d in D}
        qhi = {d: max(wq[(i, d)] for i in elig) for d in D}
        pi_ = {(i, d): s.NumVar(rlo[d], rhi[d], f'pi_{i}_{d}') for i in [S] + C for d in D}
        om = {(i, d): s.NumVar(qlo[d], qhi[d], f'om_{i}_{d}') for i in [S] + C for d in D}
        mu = {(i, j, d): s.NumVar(0.0, max(0.0, rhi[d]), f'mu_{i}_{j}_{d}') for (i, j) in A for d in D}
        nu = {(i, d, k): s.NumVar(0.0, qhi[d], f'nu_{i}_{d}_{k}') for i in C for d in D for k in K}
        for d in D:
            dr_, dq_ = rhi[d] - rlo[d], qhi[d] - qlo[d]
            for (i, j) in A:
                # mu = pi[i,d] * lam[i,j,d] (exact for binary lam)
                s.Add(mu[(i, j, d)] <= rhi[d] * lam[(i, j, d)])
                s.Add(mu[(i, j, d)] >= rlo[d] * lam[(i, j, d)])
                s.Add(mu[(i, j, d)] <= pi_[(i, d)] - rlo[d] * (1 - lam[(i, j, d)]))
                s.Add(mu[(i, j, d)] >= pi_[(i, d)] - rhi[d] * (1 - lam[(i, j, d)]))
                if j == E:
                    continue
                if j in elig:
                    # loaded arc into a customer served by d: the carried parcel is that customer's
                    s.Add(pi_[(i, d)] >= rinc[(j, d)] - dr_ * (2 - lam[(i, j, d)] - sD[(j, d)]))
                    s.Add(pi_[(i, d)] <= rinc[(j, d)] + dr_ * (2 - lam[(i, j, d)] - sD[(j, d)]))
                    s.Add(om[(i, d)] >= wq[(j, d)] - dq_ * (2 - lam[(i, j, d)] - sD[(j, d)]))
                    s.Add(om[(i, d)] <= wq[(j, d)] + dq_ * (2 - lam[(i, j, d)] - sD[(j, d)]))
                # loaded arc into a node not served by d: the same parcel continues
                s.Add(pi_[(j, d)] >= pi_[(i, d)] - dr_ * (1 - lam[(i, j, d)] + sD[(j, d)]))
                s.Add(pi_[(j, d)] <= pi_[(i, d)] + dr_ * (1 - lam[(i, j, d)] + sD[(j, d)]))
                s.Add(om[(j, d)] >= om[(i, d)] - dq_ * (1 - lam[(i, j, d)] + sD[(j, d)]))
                s.Add(om[(j, d)] <= om[(i, d)] + dq_ * (1 - lam[(i, j, d)] + sD[(j, d)]))
            for i in C:
                for k in K:
                    # nu = om[i,d] * rho[i,d,k]: weight of the parcel reloaded at i from truck k
                    s.Add(nu[(i, d, k)] <= qhi[d] * rho[(i, d, k)])
                    s.Add(nu[(i, d, k)] >= qlo[d] * rho[(i, d, k)])
                    s.Add(nu[(i, d, k)] <= om[(i, d)] - qlo[d] * (1 - rho[(i, d, k)]))
                    s.Add(nu[(i, d, k)] >= om[(i, d)] - qhi[d] * (1 - rho[(i, d, k)]))
    # (23)-(26): truck load
    for k in K:
        Q = g['trucks'][k].capacity_kg
        s.Add(w[(S, k)] <= Q * sum(x[(S, j, k)] for j in C))
        qmax = max([g['qbar']] + ([qhi[d] for d in D] if hetero else []))
        for (i, j) in A:
            if j == E:
                continue
            Mload = Q + cmap[j].demand_kg + len(D) * qmax
            if hetero:
                change = cmap[j].demand_kg * sK[(j, k)] + sum(nu[(j, d, k)] for d in D)
            else:
                change = cmap[j].demand_kg * sK[(j, k)] + g['qbar'] * sum(rho[(j, d, k)] for d in D)
            s.Add(w[(j, k)] <= w[(i, k)] - change + Mload * (1 - x[(i, j, k)]))
            s.Add(w[(j, k)] >= w[(i, k)] - change - Mload * (1 - x[(i, j, k)]))
    # (27)-(38): drone energy
    for d in D:
        dr = g['drones'][d]
        eE, eL = float(dr.energy_per_min_when_empty), float(dr.energy_per_min_when_loaded)
        zd = sum(y[(S, j, d)] for j in C)
        s.Add(bdep[(S, d)] == B[d] * zd)
        for (i, j) in A:
            if hetero:
                energy = tD[(i, j, d)] * (eE * y[(i, j, d)] + mu[(i, j, d)])
            else:
                energy = tD[(i, j, d)] * (eE * y[(i, j, d)] + (eL - eE) * lam[(i, j, d)])
            s.Add(barr[(j, d)] <= bdep[(i, d)] - energy + B[d] * (1 - y[(i, j, d)]))
            s.Add(barr[(j, d)] >= bdep[(i, d)] - energy - B[d] * (1 - y[(i, j, d)]))
        for i in C:
            Sid = sum(sig[(i, d, k)] for k in K)
            s.Add(Sid <= 1)
            s.Add(bdep[(i, d)] - barr[(i, d)] <= B[d] * Sid)
            s.Add(barr[(i, d)] - bdep[(i, d)] <= B[d] * Sid)
            s.Add(bdep[(i, d)] >= B[d] * Sid)
            s.Add(barr[(i, d)] >= g['beta'] * B[d] * vin_y(i, d))
        s.Add(barr[(E, d)] >= g['beta'] * B[d] * zd)
    # (39)-(42): travel times (lower bounds at customers, equality at the terminal depot)
    for (i, j) in A:
        for k in K:
            s.Add(aK[(j, k)] >= lK[(i, k)] + tK[(i, j, k)] - (Tmax + tK[(i, j, k)]) * (1 - x[(i, j, k)]))
            if j == E:
                s.Add(aK[(E, k)] <= lK[(i, k)] + tK[(i, E, k)] + Tmax * (1 - x[(i, E, k)]))
        for d in D:
            s.Add(aD[(j, d)] >= lD[(i, d)] + tD[(i, j, d)] - (Tmax + tD[(i, j, d)]) * (1 - y[(i, j, d)]))
            if j == E:
                s.Add(aD[(E, d)] <= lD[(i, d)] + tD[(i, E, d)] + Tmax * (1 - y[(i, E, d)]))
    # (43)-(54): support links and rendezvous
    for i in C:
        for d in D:
            for k in K:
                vx, vy = vin_x(i, k), vin_y(i, d)
                for var in (rho, sig, u):
                    s.Add(var[(i, d, k)] <= vx)
                    s.Add(var[(i, d, k)] <= vy)
                s.Add(u[(i, d, k)] >= vx + vy - 1)
                s.Add(rho[(i, d, k)] <= u[(i, d, k)])
                s.Add(sig[(i, d, k)] <= u[(i, d, k)])
    # (55)-(63): handling, readiness, waiting, departures
    Mt = Tmax + max(srv.values())
    for i in C:
        for k in K:
            s.Add(rK[(i, k)] == aK[(i, k)] + srv[i] * sK[(i, k)])
        for d in D:
            s.Add(rD[(i, d)] == aD[(i, d)] + srv[i] * sD[(i, d)])
        for d in D:
            for k in K:
                H = 2.0 * g['th'] * u[(i, d, k)] + g['trel'] * rho[(i, d, k)] + g['tswap'] * sig[(i, d, k)]
                s.Add(omK[(i, d, k)] >= rD[(i, d)] - rK[(i, k)] - Mt * (1 - u[(i, d, k)]))
                s.Add(omD[(i, d, k)] >= rK[(i, k)] - rD[(i, d)] - Mt * (1 - u[(i, d, k)]))
                s.Add(omK[(i, d, k)] <= Mw * u[(i, d, k)])
                s.Add(omD[(i, d, k)] <= Mw * u[(i, d, k)])
                s.Add(lK[(i, k)] >= rK[(i, k)] + H + omK[(i, d, k)])
        for d in D:
            s.Add(lD[(i, d)] >= rD[(i, d)] + sum(
                2.0 * g['th'] * u[(i, d, k)] + g['trel'] * rho[(i, d, k)] + g['tswap'] * sig[(i, d, k)] + omD[(i, d, k)]
                for k in K))
    # (64)-(69): window lower bounds, start times, shift limits
    for i in C:
        e = float(cmap[i].lb)
        for k in K:
            s.Add(aK[(i, k)] >= e - e * (1 - sK[(i, k)]))
        for d in D:
            s.Add(aD[(i, d)] >= e - e * (1 - sD[(i, d)]))
    for k in K:
        s.Add(lK[(S, k)] == 0.0)
        s.Add(aK[(E, k)] <= Tmax)
    for d in D:
        s.Add(lD[(S, d)] == 0.0)
        s.Add(aD[(E, d)] <= Tmax)
    # (70)-(71): subtour elimination (MTZ ordering; redundant with the time constraints)
    if mtz:
        oK = {(i, k): s.NumVar(1.0, float(n), f'oK_{i}_{k}') for i in C for k in K}
        oD = {(i, d): s.NumVar(1.0, float(n), f'oD_{i}_{d}') for i in C for d in D}
        for i in C:
            for j in C:
                if i == j:
                    continue
                for k in K:
                    s.Add(oK[(j, k)] >= oK[(i, k)] + 1 - n * (1 - x[(i, j, k)]))
                for d in D:
                    s.Add(oD[(j, d)] >= oD[(i, d)] + 1 - n * (1 - y[(i, j, d)]))
    # (4) delivery time with McCormick linearization (Appendix A.1) and (5)-(6) tardiness
    for i in C:
        for k in K:
            s.Add(zK[(i, k)] <= aK[(i, k)])
            s.Add(zK[(i, k)] <= Tmax * sK[(i, k)])
            s.Add(zK[(i, k)] >= aK[(i, k)] - Tmax * (1 - sK[(i, k)]))
        for d in D:
            s.Add(zD[(i, d)] <= aD[(i, d)])
            s.Add(zD[(i, d)] <= Tmax * sD[(i, d)])
            s.Add(zD[(i, d)] >= aD[(i, d)] - Tmax * (1 - sD[(i, d)]))
        s.Add(L[i] == sum(zK[(i, k)] for k in K) + sum(zD[(i, d)] for d in D))
        s.Add(Th[i] >= L[i] - float(cmap[i].ub))
    # (1)-(3), (6): objective
    ZK = sum((g['trucks'][k].cost_per_km * g['dK'][(i, j)] + g['trucks'][k].energy_cost_per_min * tK[(i, j, k)])
             * x[(i, j, k)] for (i, j) in A for k in K)
    ZD = sum(g['drones'][d].cost_per_km * g['dD'][(i, j)] * y[(i, j, d)] for (i, j) in A for d in D)
    gammaD = {d: float(g['drones'][d].energy_cost_per_min) for d in D}
    if any(v != 0.0 for v in gammaD.values()):
        assert not hetero, 'drone energy cost with parcel-specific power is not implemented'
        ZD += sum(gammaD[d] * tD[(i, j, d)] * (float(g['drones'][d].energy_per_min_when_empty) * y[(i, j, d)]
                  + float(g['drones'][d].energy_per_min_when_loaded - g['drones'][d].energy_per_min_when_empty)
                  * lam[(i, j, d)]) for (i, j) in A for d in D)
    ZT = sum(g['pi'][i] * Th[i] for i in C)
    s.Minimize(ZK + ZD + ZT)
    var = dict(x=x, y=y, lam=lam, sK=sK, sD=sD, rho=rho, sig=sig, u=u, w=w, barr=barr, bdep=bdep, aK=aK, lK=lK,
               aD=aD, lD=lD, rK=rK, rD=rD, omK=omK, omD=omD, L=L, Th=Th)
    if hetero:
        var.update(pi=pi_, om=om, mu=mu, nu=nu)
    g['tK'], g['tD'] = tK, tD
    m = Milp(solver=s, var=var, data=g)
    m.counts = dict(variables=s.NumVariables(), constraints=s.NumConstraints(),
                    binaries=sum(len(var[k]) for k in ('x', 'y', 'lam', 'sK', 'sD', 'rho', 'sig', 'u')))
    return m


def fix_plan(m, plan):
    """Fix all binary decisions to those of a given plan (dict of sets of active index tuples)."""
    for name in ('x', 'y', 'lam', 'sK', 'sD', 'rho', 'sig', 'u'):
        active = plan[name]
        for key, v in m.var[name].items():
            val = 1.0 if key in active else 0.0
            v.SetBounds(val, val)


def solution_plan(m):
    """Active binary decisions of the incumbent."""
    out = {}
    for name in ('x', 'y', 'lam', 'sK', 'sD', 'rho', 'sig', 'u'):
        out[name] = {key for key, v in m.var[name].items() if v.solution_value() > 0.5}
    return out


def routes_from_arcs(arcs, vehicles, S, E):
    routes = {}
    for v in vehicles:
        nxt = {i: j for (i, j, vv) in arcs if vv == v}
        if S not in nxt:
            routes[v] = [0, 0]
            continue
        route, node = [0], S
        guard = 0
        while node in nxt and guard < 10000:
            node = nxt[node]
            route.append(0 if node == E else node)
            guard += 1
        routes[v] = route
    return routes
