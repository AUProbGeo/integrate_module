"""
Run integrate_cases.py for all case studies, or for some of them.

Each case is run as its own process, with the environment variable ``CASE``
set. The output is shown and also written to ``CASE_<case>/integrate_cases.log``.
A case that fails does not stop the other cases. A summary is printed at the end.

In Jupyter or an editor with ``# %%`` cells, set ``cases``, ``N`` and ``show``
in the first cell and run the cells.

From a shell::

    python run_all_cases.py                          # all cases
    python run_all_cases.py HALD OERUM               # some cases
    python run_all_cases.py --N 50000                # all cases, 50 000 prior realizations
    python run_all_cases.py --show                   # show the figures (each window blocks)

The case folders are made in the current folder.
"""
# %%
import os
import subprocess
import sys
import time
from pathlib import Path

CASES = ['DAUGAARD', 'ESBJERG', 'GRUSGRAV', 'FANGEL', 'HALD', 'OERUM', 'HJOELLUND',
         'HADERUP', 'SOENDER_FELDING']

cases = CASES  # or e.g. cases = ['HALD', 'OERUM']
N = None       # number of prior realizations; None: as set in integrate_cases.py
show = False   # True: show the figures; False: only write them to files

# %% From a shell, the settings above can be given on the command line
try:
    get_ipython  # defined in Jupyter and IPython
    in_notebook = True
except NameError:
    in_notebook = False

if not in_notebook:
    import argparse
    parser = argparse.ArgumentParser(description='Run integrate_cases.py for each case.')
    parser.add_argument('cases', nargs='*', default=cases,
                        help='cases to run (default: all): ' + ' '.join(CASES))
    parser.add_argument('--N', type=int, default=N,
                        help='number of prior realizations (default: as set in integrate_cases.py)')
    parser.add_argument('--show', action='store_true', default=show,
                        help='show the figures; by default they are only written to files')
    args = parser.parse_args()
    cases, N, show = args.cases, args.N, args.show

unknown = [case for case in cases if case not in CASES]
if unknown:
    raise ValueError('unknown case(s): %s. Known cases: %s' % (' '.join(unknown), ' '.join(CASES)))

# integrate_cases.py is in the folder of this script (in Jupyter: the current folder)
try:
    script = Path(__file__).resolve().parent / 'integrate_cases.py'
except NameError:
    script = Path.cwd() / 'integrate_cases.py'
if not script.exists():
    raise FileNotFoundError('%s not found. Run this from the folder of integrate_cases.py, '
                            'or set script to its path.' % script)

# %% Run the cases
summary = []
for case in cases:
    env = dict(os.environ, CASE=case)
    if N is not None:
        env['N_PRIOR'] = str(N)
    if not show:
        env['MPLBACKEND'] = 'agg'  # plt.show() does not block

    os.makedirs('CASE_%s' % case, exist_ok=True)
    f_log = os.path.join('CASE_%s' % case, 'integrate_cases.log')
    print('=== %s: %s (log: %s)' % (case, script.name, f_log), flush=True)

    t0 = time.time()
    with open(f_log, 'w') as log:
        p = subprocess.Popen([sys.executable, '-u', str(script)], env=env,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            sys.stdout.write(line)
            log.write(line)
        p.wait()
    dt = time.time() - t0

    status = 'OK' if p.returncode == 0 else 'FAILED (exit code %d)' % p.returncode
    print('=== %s: %s in %.0f s' % (case, status, dt), flush=True)
    summary.append((case, status, dt))

# %% Summary
print('\nSummary')
for case, status, dt in summary:
    print('  %-16s %-22s %7.0f s' % (case, status, dt))

n_failed = sum(status != 'OK' for _, status, _ in summary)
if n_failed:
    print('%d of %d case(s) failed; see the logs in CASE_<case>/integrate_cases.log'
          % (n_failed, len(summary)))
if not in_notebook:
    sys.exit(1 if n_failed else 0)
