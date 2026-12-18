import numpy as np
import pandas as pd

from Utils import Utils


def generate_workload(gen, populations, n_pushes, mu2):
    """Draw a Poisson workload with class-specific service times and independent back-up draws."""
    rates, mean_services = np.asarray(list(populations.values())).T
    total_rate = rates.sum()
    arrivals = Utils.poisson_arrivals(gen, total_rate, n_pushes)
    # Independently labelling each arrival splits the total Poisson stream into two streams.
    classes = gen.choice(len(rates), size=n_pushes, p=rates / total_rate)
    workload = pd.DataFrame({
        'population': np.asarray(list(populations))[classes],
        't_push': arrivals,
        'service1': gen.exponential(mean_services[classes]),
        'service2': gen.exponential(1 / mu2, n_pushes),
        'backup_draw': gen.random(n_pushes),
    })
    workload.index.name = 'agent'
    return workload


class channels_and_dams_simulation_1:
    """Two populations share a Waterfall 3 tandem with finite FIFO queues and a front back-up.

    With tb > 0, ING waits outside file 1 during the first tb seconds of each 1.5 * tb cycle.
    A closure leaves PREPA admissions and services already in progress unchanged.
    ks and kf are total capacities, including servers. A result finding file 2 full waits
    in the infinite back-up if it was saved with probability p, or is lost otherwise.
    """

    def __init__(self, K, workload, tb=0, ks=60, kf=3, p=0.6):
        if K < 1 or ks < K or kf < 1:
            raise ValueError('Capacities must include every server')
        if not np.isfinite(tb) or tb < 0:
            raise ValueError('tb must be finite and non-negative')
        if not 0 <= p <= 1:
            raise ValueError('p must be between 0 and 1')

        self.K = K
        self.workload = workload
        self.tb = tb
        self.ks = ks
        self.kf = kf
        self.p = p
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

        self.tops1 = Utils.simulate_queue(
            None, admissions, None, self.K, self.ks - self.K, service_times=jobs['service1']
        )
        self.tops2 = Utils.simulate_queue(
            None, self.tops1['t_depart_sys'], None, 1, self.kf - 1, p_backup=self.p,
            service_times=jobs['service2'], backup_draws=jobs['backup_draw'],
        )
        if self.p == 0:
            self.tops2['backed_up'] = False
            self.tops2['rescued'] = False

        self.tops = Utils.join_files(self.tops1, self.tops2).join(jobs[['population', 't_push']])
        self.tops['t_gate'] = self.tops['t_arval_queue1'] - self.tops['t_push']
        self.tops['t_sojourn'] += self.tops['t_gate']
        self.tops['t_waiting'] += self.tops['t_gate']

    def counts(self, time_steps):
        """Return the number waiting at the gate, in each queue and in the back-up."""
        if self.tops is None:
            raise RuntimeError('call run() first')

        tops = self.tops
        tests = self.tops1.dropna(subset=['t_depart_sys'])
        front = self.tops2.dropna(subset=['t_depart_sys'])
        gate = Utils.count_between(tops['t_push'], tops['t_arval_queue1'], time_steps)
        waiting1 = Utils.count_between(tests['t_arval_queue'], tests['t_arval_srv'], time_steps)
        waiting2 = Utils.count_between(front['t_arval_queue'], front['t_arval_srv'], time_steps)
        return pd.DataFrame({
            'gate': gate,
            'test_queue': waiting1,
            'front_queue': np.minimum(waiting2, self.kf - 1),
            'backup': np.maximum(waiting2 - (self.kf - 1), 0),
        }, index=pd.Index(time_steps, name='time'))

    def stats(self, populations=('ING', 'PREPA')):
        """Return durations, test waiting among admitted pushes and losses, by population."""
        if self.tops is None:
            raise RuntimeError('call run() first')

        groups = {name: self.tops[self.tops['population'] == name] for name in populations}
        groups['Ensemble'] = self.tops
        rows = {}
        for name, tops in groups.items():
            rejected = tops['t_depart_sys1'].isna()
            blank = ~rejected & tops['t_depart_sys2'].isna()
            delivered = tops.dropna(subset=['t_depart_sys2'])
            rescued = tops['rescued'].eq(True)
            rows[name] = {
                **Utils.duration_stats(delivered, variance=True),
                'mean_gate_time': delivered['t_gate'].mean(),
                'mean_waiting1_time': delivered['t_waiting1'].mean(),
                'mean_waiting1_admitted': tops['t_waiting1'].mean(),
                'mean_waiting2_time': delivered['t_waiting2'].mean(),
                'p95_sojourn_time': delivered['t_sojourn'].quantile(0.95),
                'arrivals': len(tops),
                'refused': rejected.sum(),
                'blank': blank.sum(),
                'rescued': rescued.sum(),
                'delivered': len(delivered),
                'refusal_rate': rejected.mean(),
                'blank_rate': blank.mean(),
                'blank_rate_after_test': blank[~rejected].mean(),
                'rescued_rate': rescued.mean(),
            }
        return pd.DataFrame.from_dict(rows, orient='index').rename_axis('population')


def replicate(scenarios, populations, n_pushes, mu2, seeds):
    """Pair the scenarios within each seed by reusing arrivals, services and back-up draws."""
    results = {}
    for seed in seeds:
        workload = generate_workload(np.random.default_rng(seed), populations, n_pushes, mu2)
        for name, config in scenarios.items():
            simulation = channels_and_dams_simulation_1(workload=workload, **config)
            simulation.run()
            results[name, seed] = simulation.stats(populations)
    return pd.concat(results, names=['scenario', 'seed', 'population'])


def replicate_front(cases, populations, n_pushes, K, ks, kf, seeds, *, trace_cases=()):
    """Compare front configurations with the same FIFO test departures in each replication.

    cases and trace_cases contain (mu2, p) pairs. Back-up sizes are measured before the
    last push, while results and waiting times include the final drain.
    """
    cases = tuple(cases)
    if n_pushes < 1 or K < 1 or ks < K or kf < 1:
        raise ValueError('Provide a positive workload and capacities that include all servers')
    if any(mu2 <= 0 or not 0 <= p <= 1 for mu2, p in cases):
        raise ValueError('Front rates must be positive and probabilities must be in [0, 1]')

    fractions = np.linspace(0, 1, 101)
    traces = {case: [] for case in trace_cases}
    rows = []
    for seed in seeds:
        jobs = generate_workload(np.random.default_rng(seed), populations, n_pushes, mu2=1)
        tests = Utils.simulate_queue(None, jobs['t_push'], None, K, ks - K,
                                     service_times=jobs['service1'])
        front_arrivals = tests['t_depart_sys'].dropna()
        cutoff = jobs['t_push'].iloc[-1]
        for mu2, p in cases:
            front = Utils.simulate_queue(
                None, front_arrivals, None, 1, kf - 1, p_backup=p,
                service_times=jobs['service2'] / mu2, backup_draws=jobs['backup_draw'],
            )
            delivered = front.dropna(subset=['t_depart_sys'])
            arrivals = delivered['t_arval_queue']
            service_starts = delivered['t_arval_srv']
            waiting_at_cutoff = ((arrivals <= cutoff) & (cutoff < service_starts)).sum()
            rows.append({
                'mu2': mu2,
                'p': p,
                'seed': seed,
                'tests': len(front),
                'blank': len(front) - len(delivered),
                'blank_rate': front['t_depart_sys'].isna().mean(),
                'mean_waiting2_time': delivered['t_waiting'].mean(),
                'backup_at_cutoff': max(waiting_at_cutoff - (kf - 1), 0),
            })
            if (mu2, p) in traces:
                waiting = Utils.count_between(arrivals, service_starts, fractions * cutoff)
                traces[mu2, p].append(np.maximum(waiting - (kf - 1), 0))

    results = pd.DataFrame(rows).set_index(['mu2', 'p', 'seed'])
    mean_traces = pd.DataFrame(
        {case: np.mean(samples, axis=0) for case, samples in traces.items() if samples},
        index=pd.Index(fractions, name='fraction'),
    )
    return results, mean_traces


def test_sizing_stats(runs):
    """Summarize test-stage waiting per replication and pool refusal counts across seeds."""
    waiting = runs['mean_waiting1_admitted'].unstack('seed').T
    counts = runs[['arrivals', 'refused']].groupby(level=waiting.columns.names).sum()
    mean = waiting.mean()
    half_width = Utils.student_half_width(waiting)
    return pd.DataFrame({
        'waiting_mean': mean,
        'waiting_half_width': half_width,
        'waiting_upper': mean + half_width,
        'refusal_rate': counts['refused'] / counts['arrivals'],
    })
