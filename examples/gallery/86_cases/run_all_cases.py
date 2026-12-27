"""
Run integrate_cases.py for all case studies, or for some of them.

Each case is run as its own process, with the environment variable ``CASE``
set. The output is shown and also written to ``CASE_<case>/integrate_cases_<label>.log``,
with the label e.g. ``AVG``, ``RAW``, ``RAW_NDATA20`` or ``RAW_OUTLIER3_NDATA20_NOISE2``.
A case that fails does not stop the other cases. A summary is printed at the end,
with the compute time of the prior models, the prior data, the inversion and the
whole run. integrate_cases.py also adds these to ``TIMING_integrate_cases.csv``.

In Jupyter or an editor with ``# %%`` cells, set ``cases``, ``N``, ``data_type``,
``NDATA_min``, ``NOISE_INFLATE``, ``OUTLIER_STD`` and ``show`` in the first cell and run
the cells.

From a shell::

    python run_all_cases.py                          # all cases
    python run_all_cases.py HALD OERUM               # some cases
    python run_all_cases.py --N 50000                # all cases, 50 000 prior realizations
    python run_all_cases.py DAUGAARD HALD --data RAW # the RAW data (default: AVG)
    python run_all_cases.py HALD --ndata_min 20      # only soundings with at least 20 data
    python run_all_cases.py HALD --noise_inflate 2   # noise std 2 times the std of the data
    python run_all_cases.py HALD --outlier_std 3     # remove spikes of more than 3 times the noise std
    python run_all_cases.py --show                   # show the figures (each window blocks)

The case folders are made in the current folder.
"""
# %%
import codecs
import csv
import os
import subprocess
import sys
import time
from pathlib import Path

CASES = ['DAUGAARD', 'ESBJERG', 'GRUSGRAV', 'FANGEL', 'HALD', 'OERUM', 'HJOELLUND',
         'HADERUP', 'SOENDER_FELDING']

cases = CASES  # or e.g. cases = ['HALD', 'OERUM']
N = None       # number of prior realizations; None: as set in integrate_cases.py
data_type = 'AVG'  # 'AVG' or 'RAW' data (no RAW data for ESBJERG, GRUSGRAV, SOENDER_FELDING)
NDATA_min = None  # None: all soundings; e.g. 20: only the soundings with at least 20 data
NOISE_INFLATE = None  # None or 1: the noise of the data as it is; e.g. 2: noise std = 2 * the std of the data
OUTLIER_STD = None  # None: no outlier filter; e.g. 3: remove spikes of more than 3 times the noise std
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
    parser.add_argument('--data', choices=['AVG', 'RAW'], default=data_type,
                        help='use the averaged (AVG, default) or the raw (RAW) data')
    parser.add_argument('--ndata_min', '--NDATA_MIN', dest='ndata_min', type=int, default=NDATA_min,
                        help='use only the soundings with at least this many data (default: all)')
    parser.add_argument('--noise_inflate', '--NOISE_INFLATE', dest='noise_inflate', type=float,
                        default=NOISE_INFLATE,
                        help='multiply the noise std of the data by this factor (default: None or 1, no change)')
    parser.add_argument('--outlier_std', '--OUTLIER_STD', dest='outlier_std', type=float,
                        default=OUTLIER_STD,
                        help='remove single data values that stick out from both neighbouring soundings '
                             'by more than this many noise std (default: no outlier filter)')
    parser.add_argument('--show', action='store_true', default=show,
                        help='show the figures; by default they are only written to files')
    args = parser.parse_args()
    cases, N, data_type, NDATA_min, NOISE_INFLATE, OUTLIER_STD, show = (
        args.cases, args.N, args.data, args.ndata_min, args.noise_inflate, args.outlier_std, args.show)

if NOISE_INFLATE is not None and NOISE_INFLATE <= 0:
    raise ValueError('NOISE_INFLATE must be positive, not %g' % NOISE_INFLATE)
if NOISE_INFLATE == 1:
    NOISE_INFLATE = None
if OUTLIER_STD is not None and OUTLIER_STD <= 0:
    raise ValueError('OUTLIER_STD must be positive, not %g' % OUTLIER_STD)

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
data_label = data_type
if OUTLIER_STD is not None:
    data_label += '_OUTLIER%g' % OUTLIER_STD
if NDATA_min is not None:
    data_label += '_NDATA%d' % NDATA_min
if NOISE_INFLATE is not None:
    data_label += '_NOISE%g' % NOISE_INFLATE
summary = []
for case in cases:
    env = dict(os.environ, CASE=case, DATA_TYPE=data_type)
    if N is not None:
        env['N_PRIOR'] = str(N)
    if NDATA_min is not None:
        env['NDATA_MIN'] = str(NDATA_min)
    else:
        env.pop('NDATA_MIN', None)  # not one set in the shell
    if NOISE_INFLATE is not None:
        env['NOISE_INFLATE'] = str(NOISE_INFLATE)
    else:
        env.pop('NOISE_INFLATE', None)  # not one set in the shell
    if OUTLIER_STD is not None:
        env['OUTLIER_STD'] = str(OUTLIER_STD)
    else:
        env.pop('OUTLIER_STD', None)
    if not show:
        env['MPLBACKEND'] = 'agg'  # plt.show() does not block

    os.makedirs('CASE_%s' % case, exist_ok=True)
    f_log = os.path.join('CASE_%s' % case, 'integrate_cases_%s.log' % data_label)
    print('=== %s, %s data: %s (log: %s)' % (case, data_label, script.name, f_log), flush=True)

    t0 = time.time()
    with open(f_log, 'w') as log:
        # Read bytes and pass the output on as it comes, with the carriage returns of the
        # progress bars (tqdm) as they are: in text mode, Python turns each '\r' into a new
        # line, so every update of a bar would be a line of its own. The log gets only the
        # last state of each bar.
        p = subprocess.Popen([sys.executable, '-u', str(script)], env=env,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        decoder = codecs.getincrementaldecoder('utf-8')(errors='replace')
        pending = ''
        while True:
            chunk = os.read(p.stdout.fileno(), 65536)
            if not chunk:
                break
            text = decoder.decode(chunk)
            sys.stdout.write(text)
            sys.stdout.flush()
            *lines, pending = (pending + text).split('\n')
            for line in lines:
                parts = [part for part in line.split('\r') if part.strip()]
                log.write((parts[-1] if parts else '') + '\n')
        parts = [part for part in pending.split('\r') if part.strip()]
        log.write(parts[-1] if parts else '')
        p.wait()
    dt = time.time() - t0

    status = 'OK' if p.returncode == 0 else 'FAILED (exit code %d)' % p.returncode
    print('=== %s: %s in %.0f s' % (case, status, dt), flush=True)

    # The compute times this run added to TIMING_integrate_cases.csv
    timing = None
    if p.returncode == 0 and os.path.exists('TIMING_integrate_cases.csv'):
        with open('TIMING_integrate_cases.csv') as f:
            rows = [row for row in csv.DictReader(f) if row['case'] == case
                    and row.get('data_type') in (data_type, None)
                    and (row.get('ndata_min') or None) == (None if NDATA_min is None else str(NDATA_min))
                    and (row.get('noise_inflate') or None) == (None if NOISE_INFLATE is None
                                                               else '%g' % NOISE_INFLATE)
                    and (row.get('outlier_std') or None) == (None if OUTLIER_STD is None
                                                             else '%g' % OUTLIER_STD)]
        timing = rows[-1] if rows else None
    summary.append((case, status, dt, timing))

# %% Summary: compute time in seconds
print('\nSummary, %s data (compute time in s; r: reused an existing file)' % data_label)
print('  %-16s %-22s %9s %9s %9s %9s %9s' % ('case', 'status', 'N', 'prior', 'prior data',
                                             'inversion', 'total'))
for case, status, dt, t in summary:
    if t is None:
        print('  %-16s %-22s %9s %9s %9s %9s %9.1f' % (case, status, '', '', '', '', dt))
    else:
        print('  %-16s %-22s %9s %8.1f%s %8.1f%s %9.1f %9.1f' % (
            case, status, t['N'],
            float(t['t_prior']), 'r' if t['prior_reused'] == '1' else ' ',
            float(t['t_prior_data']), 'r' if t['prior_data_reused'] == '1' else ' ',
            float(t['t_inversion']), float(t['t_total'])))

n_failed = sum(status != 'OK' for _, status, _, _ in summary)
if n_failed:
    print('%d of %d case(s) failed; see the logs in CASE_<case>/integrate_cases_%s.log'
          % (n_failed, len(summary), data_label))
if not in_notebook:
    sys.exit(1 if n_failed else 0)
