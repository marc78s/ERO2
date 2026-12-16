import numpy as np
import pandas as pd

from Utils import Utils


def generate_workload(gen, populations, n_pushes, mu2):
    """Draw a Poisson workload with class-specific service times and independent back-up draws."""
    rates = np.asarray([rate for rate, _ in populations.values()])
    total_rate = rates.sum()
    arrivals = Utils.poisson_arrivals(gen, total_rate, n_pushes)
    # Independently labelling each arrival splits the total Poisson stream into two streams.
    classes = gen.choice(len(rates), size=n_pushes, p=rates / total_rate)
    return _attach_services(gen, populations, arrivals, classes, mu2)


def _attach_services(gen, populations, arrivals, classes, mu2):
    mean_services = np.asarray([mean for _, mean in populations.values()])
    n_pushes = len(arrivals)
    workload = pd.DataFrame({
        'population': np.asarray(list(populations))[classes],
        't_push': arrivals,
        'service1': gen.exponential(mean_services[classes]),
        'service2': gen.exponential(1 / mu2, n_pushes),
        'backup_draw': gen.random(n_pushes),
    })
    workload.index.name = 'agent'
    return workload


def generate_peak_workload(gen, populations, mu2, peak_population, peak_count,
                           peak_start, peak_duration, horizon):
    """Replace one population's usual arrivals in a time window with the observed count.

    Draw uniform times conditional on that count. Both populations keep their usual
    independent Poisson arrivals outside the peak window.
    """
    peak_end = peak_start + peak_duration
    if not 0 <= peak_start < peak_end <= horizon or peak_count < 0:
        raise ValueError('The peak requires a valid time window and a non-negative count')
    peak_class = list(populations).index(peak_population)
    rates = np.asarray([rate for rate, _ in populations.values()])
    total_rate = rates.sum()
    n_background = gen.poisson(total_rate * horizon)
    arrivals = gen.uniform(0, horizon, n_background)
    classes = gen.choice(len(rates), size=n_background, p=rates / total_rate)
    replaced = (classes == peak_class) & (arrivals >= peak_start) & (arrivals < peak_end)
    peak_arrivals = gen.uniform(peak_start, peak_end, peak_count)
    arrivals = np.concatenate([arrivals[~replaced], peak_arrivals])
    classes = np.concatenate([classes[~replaced], np.full(peak_count, peak_class, dtype=int)])
    order = np.argsort(arrivals, kind='stable')
    return _attach_services(gen, populations, arrivals[order], classes[order], mu2)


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

    def stats(self, populations=('ING', 'PREPA'), *, pushed_between=None):
        """Return durations and losses, optionally for pushes in a half-open time window."""
        if self.tops is None:
            raise RuntimeError('call run() first')

        pushes = self.tops
        if pushed_between is not None:
            pushes = pushes[pushes['t_push'].between(*pushed_between, inclusive='left')]
        groups = {name: pushes[pushes['population'] == name] for name in populations}
        groups['Ensemble'] = pushes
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


def replicate_peak(scenarios, populations, mu2, seeds, peak_population, peak_count, duration,
                   *, warmup=900, recovery=900):
    """Pair scenarios around a finite peak and measure the cohort that pushed during it."""
    results = {}
    longest_cycle = 1.5 * max(config.get('tb', 0) for config in scenarios.values())
    for seed in seeds:
        gen = np.random.default_rng(seed)
        start = warmup + gen.uniform(0, longest_cycle)
        end = start + duration
        workload = generate_peak_workload(
            gen, populations, mu2, peak_population, peak_count, start, duration, end + recovery
        )
        for name, config in scenarios.items():
            simulation = channels_and_dams_simulation_1(workload=workload, **config)
            simulation.run()
            results[name, seed] = simulation.stats(populations, pushed_between=(start, end))
    return pd.concat(results, names=['scenario', 'seed', 'population'])
