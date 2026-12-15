import heapq

import numpy as np
import pandas as pd

from Utils import Utils


def generate_workload(gen, populations, horizon, mu2, prediction_sigma=0.75):
    """Draw one Poisson arrival stream per population and attach both service times to each job.

    populations maps a name to (arrival rate, mean test duration), in seconds.
    The duration estimate is a noisy proxy for information available at scheduling time.
    """
    groups = []
    for population, (rate, mean_service) in populations.items():
        # Conditional on the Poisson count, arrival times are uniform on the interval.
        n = gen.poisson(rate * horizon)
        service1 = gen.exponential(mean_service, n)
        groups.append(pd.DataFrame({
            'population': population,
            't_push': gen.uniform(0, horizon, n),
            'service1': service1,
            'service2': gen.exponential(1 / mu2, n),
            'estimate1': service1 * np.exp(gen.normal(0, prediction_sigma, n)),
        }))
    workload = pd.concat(groups).sort_values('t_push', kind='stable', ignore_index=True)
    workload.index.name = 'agent'
    return workload


class channels_and_dams_simulation_1:
    """Two populations share K test servers and a FIFO front server.

    With tb > 0, ING waits outside file 1 during the first tb seconds of each 1.5 * tb cycle.
    A closure leaves PREPA admissions and services already in progress unchanged.
    policy='sjf' gives priority to the shortest estimated test among eligible jobs, without preemption.
    ks and kf are total capacities, including servers. File 1 is unbounded under SJF.
    """

    def __init__(self, K, workload, tb=0, policy='fifo', ks=np.inf, kf=np.inf):
        if K < 1 or ks < K or kf < 1:
            raise ValueError('Capacities must include every server')
        if not np.isfinite(tb) or tb < 0:
            raise ValueError('tb must be finite and non-negative')
        if policy not in ('fifo', 'sjf') or (policy == 'sjf' and ks != np.inf):
            raise ValueError('Use fifo or sjf with an unbounded file 1')

        self.K = K
        self.workload = workload
        self.tb = tb
        self.policy = policy
        self.ks = ks
        self.kf = kf
        self.tops1 = None
        self.tops2 = None
        self.tops = None

    def run(self):
        """Simulate both files from the same workload and keep one row per push."""
        jobs = self.workload
        admissions = jobs['t_push'].copy()
        if self.tb:
            ing = jobs['population'] == 'ING'
            cycle = 1.5 * self.tb
            opening = np.floor(admissions[ing] / cycle) * cycle + self.tb
            admissions.loc[ing] = np.maximum(admissions[ing], opening)

        if self.policy == 'sjf':
            self.tops1 = self._run_sjf(admissions)
        else:
            self.tops1 = Utils.simulate_queue(
                None, admissions, None, self.K, self.ks - self.K, service_times=jobs['service1']
            )
        self.tops2 = Utils.simulate_queue(
            None, self.tops1['t_depart_sys'], None, 1, self.kf - 1, service_times=jobs['service2']
        )

        self.tops = Utils.join_files(self.tops1, self.tops2).join(jobs[['population', 't_push']])
        self.tops['t_gate'] = self.tops['t_arval_queue1'] - self.tops['t_push']
        self.tops['t_sojourn'] += self.tops['t_gate']
        self.tops['t_waiting'] += self.tops['t_gate']

    def _run_sjf(self, admissions):
        admissions = admissions.sort_values(kind='stable')
        times = admissions.to_numpy()
        services = self.workload.loc[admissions.index, 'service1'].to_numpy()
        estimates = self.workload.loc[admissions.index, 'estimate1'].to_numpy()
        starts = np.empty(len(times))
        departures = np.empty(len(times))
        free_at = [0.0] * self.K
        waiting = []
        i, now = 0, 0.0

        while i < len(times) or waiting:
            now = max(now, free_at[0])
            if not waiting:
                now = max(now, times[i])
            while i < len(times) and times[i] <= now:
                heapq.heappush(waiting, (estimates[i], i))
                i += 1
            _, job = heapq.heappop(waiting)
            starts[job] = now
            departures[job] = now + services[job]
            heapq.heapreplace(free_at, departures[job])

        return Utils.queue_tops(admissions, starts, departures)

    def stats(self, populations=('ING', 'PREPA')):
        """Return durations among delivered results and losses among all pushes, by population."""
        if self.tops is None:
            raise RuntimeError('call run() first')

        groups = {name: self.tops[self.tops['population'] == name] for name in populations}
        groups['Ensemble'] = self.tops
        rows = {}
        for name, tops in groups.items():
            rejected = tops['t_depart_sys1'].isna()
            blank = ~rejected & tops['t_depart_sys2'].isna()
            delivered = tops.dropna(subset=['t_depart_sys2'])
            rows[name] = {
                **Utils.duration_stats(delivered, variance=True),
                'mean_gate_time': delivered['t_gate'].mean(),
                'mean_waiting1_time': delivered['t_waiting1'].mean(),
                'mean_waiting2_time': delivered['t_waiting2'].mean(),
                'p95_sojourn_time': delivered['t_sojourn'].quantile(0.95),
                'arrivals': len(tops),
                'delivered': len(delivered),
                'refusal_rate': rejected.mean(),
                'blank_rate': blank.mean(),
            }
        return pd.DataFrame.from_dict(rows, orient='index').rename_axis('population')


def replicate(scenarios, populations, horizon, mu2, seeds):
    """Pair the scenarios within each seed by reusing arrivals, services and predictions by job."""
    results = {}
    for seed in seeds:
        workload = generate_workload(np.random.default_rng(seed), populations, horizon, mu2)
        for name, config in scenarios.items():
            simulation = channels_and_dams_simulation_1(workload=workload, **config)
            simulation.run()
            results[name, seed] = simulation.stats(populations)
    return pd.concat(results, names=['scenario', 'seed', 'population'])
