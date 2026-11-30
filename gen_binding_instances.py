"""Predetermined exact-test instances with binding service commitments and drone opportunities.

The rule below was fixed before any method was run on these instances, and every generated instance that passes
the property screen is used. Instance properties only, never method results, determine inclusion.

  * sizes n = 4, 5, 6; two instances per size; seeds 1, 2, ... in increasing order;
  * depot at the origin; customers uniform on [-8, 8]^2 km; demands uniform on [0.5, 4.5] kg (all drone-eligible);
  * fleet: two trucks (500 kg, 35 km/h, 0.80 per km) and two drones with the parameters of design instance
    S0001_R01 (5-kg payload, 43.75 km/h, 840 Wh, curb 3 kg, standardized parcel 2 kg, 0.30 per km,
    aerodynamic empty and loaded power), service time 1 minute, handling, reload, and swap 30 seconds each,
    route-duration limit 480 minutes, battery reserve 10%, class penalties (100, 20, 1);
  * priorities: three high-priority customers, then one medium, then low (customers in random order);
  * windows: e_i = 0; ell_i equals the direct truck travel time from the depot for high-priority customers,
    120 minutes for medium and 240 minutes for low priority. Because service takes time, a truck can meet at most
    one high-priority window, so with two trucks and three high-priority customers at least one high-priority
    commitment cannot be met by trucks alone (binding by construction);
  * screen: every high-priority customer must be reachable by a drone from the depot and back (loaded outbound
    with its own parcel, empty return) within the usable battery (1 - 0.10) * 840 Wh.

Usage: python3 -I gen_binding_instances.py OUTDIR
"""
ROOT = __import__('pathlib').Path(__import__('os').environ.get('UTDRP_ROOT', __import__('os').getcwd()))
HERE_DIR = __import__('os').path.dirname(__import__('os').path.abspath(__file__))
import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(ROOT))
from src.energy import aerodynamic_power_w, power_w_to_energy_wh_per_min  # noqa: E402

TEMPLATE = str(ROOT / 'outputs' / 'full_m3_m4_m5_alns_720_frozen_20261106' / 'raw' / 'S0001_R01.json')


def make(n, seed, drone):
    rng = random.Random(1000 * n + seed)
    pts = [(rng.uniform(-8, 8), rng.uniform(-8, 8)) for _ in range(n)]
    dem = [rng.uniform(0.5, 4.5) for _ in range(n)]
    order = list(range(n))
    rng.shuffle(order)
    prio = {}
    for rank, idx in enumerate(order):
        prio[idx] = 'high' if rank < 3 else ('medium' if rank == 3 else 'low')
    customers = []
    for i in range(n):
        x, y = pts[i]
        direct = (abs(x) + abs(y)) / 35.0 * 60.0
        ub = direct if prio[i] == 'high' else (120.0 if prio[i] == 'medium' else 240.0)
        customers.append({'node_id': i + 1, 'x': x, 'y': y, 'demand_kg': dem[i], 'priority': prio[i], 'lb': 0.0,
                          'ub': ub, 'service_time_min': 1.0})
    trucks = [{'truck_id': k, 'capacity_kg': 500.0, 'speed_kmph': 35.0, 'cost_per_km': 0.8, 'energy_cost_per_min': 0.0}
              for k in (1, 2)]
    drones = [dict(drone, drone_id=d) for d in (1, 2)]
    return {
        'name': f'binding_{n}_{seed:02d}', 'seed': 1000 * n + seed, 'region': 'binding_test',
        'constants': {'swap_time_s': 30.0, 'reload_time_s': 30.0, 'handling_time_s': 30.0, 'max_shift_minutes': 480.0,
                      'big_m': 10000.0},
        'priority_penalties': {'high': 100.0, 'medium': 20.0, 'low': 1.0},
        'customers': customers, 'trucks': trucks, 'drones': drones,
        'metadata': {'drone_eligible_customers': [c['node_id'] for c in customers], 'battery_slack_ratio': 0.10,
                     'scenario_id': f'binding_{n}', 'generator': 'gen_binding_instances.py'},
    }


def passes(inst):
    d = inst['drones'][0]
    usable = 0.9 * d['max_battery_wh']
    p0 = aerodynamic_power_w(d['speed_kmph'], d['curb_weight_kg'])
    pbar = aerodynamic_power_w(d['speed_kmph'], d['curb_weight_kg'] + d['parcel_weight_kg'])
    for c in inst['customers']:
        if c['priority'] != 'high':
            continue
        q = c['demand_kg']
        rate = d['energy_per_min_when_empty'] + (d['energy_per_min_when_loaded'] - d['energy_per_min_when_empty']) * (
            aerodynamic_power_w(d['speed_kmph'], d['curb_weight_kg'] + q) - p0) / (pbar - p0)
        minutes = math.hypot(c['x'], c['y']) / d['speed_kmph'] * 60.0
        if minutes * (rate + d['energy_per_min_when_empty']) > usable:
            return False
    return True


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    drone = json.load(open(TEMPLATE))['drones'][0]
    drone = {k: drone[k] for k in ('capacity_kg', 'speed_kmph', 'max_battery_wh', 'energy_per_min_when_empty',
                                   'energy_per_min_when_loaded', 'cost_per_km', 'energy_cost_per_min',
                                   'curb_weight_kg', 'parcel_weight_kg')}
    log = []
    for n in (4, 5, 6):
        kept, seed = 0, 0
        while kept < 2:
            seed += 1
            inst = make(n, seed, drone)
            ok = passes(inst)
            log.append((inst['name'], ok))
            if ok:
                (out / f"{inst['name']}.json").write_text(json.dumps(inst, indent=1))
                kept += 1
    print(log)


if __name__ == '__main__':
    main()
