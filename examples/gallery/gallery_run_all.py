"""
Execute every example in the gallery and report which ones run and which fail.

The examples are executed the way the documentation does it: one ``sphinx-build``
per example, with ``GALLERY_FILE`` set (see ``doc/conf.py``), so that sphinx-gallery
runs the example and stores its figures and output in ``doc/auto_examples``. One
build per example makes a failing example, a hanging example and a slow example
easy to tell apart. When all examples have been tried, the documentation is built
once more without executing anything (``GALLERY_TIER=none``), so that
``doc/_build/html`` has the pages of all the examples that ran. This needs
``sphinx``, ``sphinx-gallery`` and ``furo`` (``pip install -r doc/requirements.txt``).

Use ``--direct`` to only run each example with Python (no sphinx needed, nothing is
made for the documentation).

The result is written to ``gallery_run_all_report.md`` and the output of each example
to ``gallery_run_all_logs/<section>/<example>.log``, both in the folder of this script
(not tracked by git).

From a shell, in the environment where INTEGRATE is installed::

    python gallery_run_all.py                    # all examples
    python gallery_run_all.py 60_query synthetic # the examples whose path contains one of these
    python gallery_run_all.py --list             # only list the examples
    python gallery_run_all.py --timeout 600      # at most 600 s per example (default: 3600)
    python gallery_run_all.py --use-cache        # do not re-run examples that did not change
    python gallery_run_all.py --skip 85_rawmaterial   # leave out the slow ones
    python gallery_run_all.py --direct           # run with Python only, not sphinx-gallery
    python gallery_run_all.py --no-final-build   # do not build the html at the end

The examples take long to run in total (the raw-material examples use N up to 5e6).
The exit code is 1 if any example failed.
"""
# %%
import argparse
import codecs
import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent          # examples/gallery
DOC = HERE.parent.parent / 'doc'
GALLERY_DIR_NAME = 'auto_examples'              # gallery_dirs in doc/conf.py
LOG_DIR = HERE / 'gallery_run_all_logs'
REPORT = HERE / 'gallery_run_all_report.md'

# Files that are in the gallery folders but are not examples (as 'ignore_pattern' in doc/conf.py)
IGNORE = {'integrate_rawmaterial_utils.py', 'run_all_cases.py', 'gallery_run_all.py'}


# %% Find the examples
def find_examples():
    """The examples sphinx-gallery makes pages of: the .py files directly in a
    section folder (a folder with a GALLERY_HEADER.rst), in the order of the gallery."""
    examples = []
    for section in sorted(p for p in HERE.iterdir() if p.is_dir() and (p / 'GALLERY_HEADER.rst').exists()):
        for f in sorted(section.glob('*.py')):
            if f.name not in IGNORE:
                examples.append(f)
    return examples


def match(f, patterns):
    rel = f.relative_to(HERE).as_posix()
    return any(p in rel for p in patterns)


# %% Run one example
def run_command(cmd, env, cwd, f_log, timeout):
    """Run cmd and log its output. Returns (return code or None if it timed out, output).

    The output is read as bytes: in text mode Python turns each carriage return of a progress
    bar (tqdm) into a new line, so the log would get a line for every update. The log gets
    only the last state of each bar."""
    out = []
    p = subprocess.Popen(cmd, env=env, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         start_new_session=True)
    timed_out = threading.Event()

    def kill():  # kill the process group (sphinx and the example, worker processes)
        timed_out.set()
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    timer = threading.Timer(timeout, kill) if timeout else None
    if timer:
        timer.start()

    def last_state(line):
        parts = [part for part in line.split('\r') if part.strip()]
        return parts[-1] if parts else ''

    with open(f_log, 'w') as log:
        decoder = codecs.getincrementaldecoder('utf-8')(errors='replace')
        pending = ''
        try:
            while True:
                chunk = os.read(p.stdout.fileno(), 65536)
                if not chunk:
                    break
                *lines, pending = (pending + decoder.decode(chunk)).split('\n')
                for line in lines:
                    out.append(last_state(line) + '\n')
                    log.write(out[-1])
            out.append(last_state(pending))
            log.write(out[-1])
        finally:
            p.wait()
            if timer:
                timer.cancel()
    return (None if timed_out.is_set() else p.returncode), ''.join(out)


def failure_in_sphinx_output(output):
    """The error of a failing example, from the summary sphinx-gallery ends the build with.
    Returns None if the output has no such summary."""
    m = re.search(r'failed leaving traceback:\s*\n(.*?)(?:\n\s*-{20,}|\Z)', output, flags=re.S)
    if not m:
        return None
    lines = [line.strip() for line in m.group(1).splitlines() if line.strip()]
    return lines[-1] if lines else 'failed (no message)'


def last_error_line(output):
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    for line in reversed(lines):
        if re.match(r'^[\w.]*(Error|Exception|Interrupt)\b', line):
            return line
    return lines[-1] if lines else 'no output'


def run_example(f, args):
    rel = f.relative_to(HERE)
    f_log = LOG_DIR / rel.with_suffix('.log')
    f_log.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, MPLBACKEND='agg')   # plt.show() must not block

    t0 = time.time()
    if args.direct:
        # As sphinx-gallery does: run in the folder of the example
        cmd = [sys.executable, '-u', f.name]
        rc, output = run_command(cmd, env, f.parent, f_log, args.timeout)
    else:
        if not args.use_cache:
            # sphinx-gallery only executes an example that changed since the last run
            (DOC / GALLERY_DIR_NAME / rel.parent / (f.name + '.md5')).unlink(missing_ok=True)
        env.update(GALLERY_FILE=f.name, GALLERY_TIER='none')
        cmd = [sys.executable, '-m', 'sphinx', '-b', 'html', '-q', '.', str(args.html_dir)]
        rc, output = run_command(cmd, env, DOC, f_log, args.timeout)
    dt = time.time() - t0

    if rc is None:
        return 'TIMEOUT', dt, 'stopped after %d s' % args.timeout, f_log
    if rc == 0:
        return 'OK', dt, '', f_log
    if args.direct:
        return 'FAILED', dt, last_error_line(output), f_log
    error = failure_in_sphinx_output(output)
    if error is not None:
        return 'FAILED', dt, error, f_log
    return 'BUILD ERROR', dt, last_error_line(output), f_log   # sphinx failed, not the example


# %% Report
def write_report(results, args, t_total, final_build):
    n = {s: sum(r[1] == s for r in results) for s in ('OK', 'FAILED', 'TIMEOUT', 'BUILD ERROR')}
    lines = ['# Gallery run report', '',
             '- Date: %s' % time.strftime('%Y-%m-%d %H:%M:%S'),
             '- Mode: %s' % ('direct (python, not sphinx-gallery)' if args.direct else 'sphinx-gallery'),
             '- Python: %s' % sys.executable,
             '- Total time: %.0f s' % t_total,
             '- **%d examples: %d ran, %d failed, %d timed out, %d build errors**' % (
                 len(results), n['OK'], n['FAILED'], n['TIMEOUT'], n['BUILD ERROR'])]
    if final_build:
        lines.append('- Documentation: %s' % final_build)
    lines += ['', '| example | status | time (s) | error |', '|---|---|---:|---|']
    for f, status, dt, error, f_log in results:
        lines.append('| %s | %s | %.0f | %s |' % (
            f.relative_to(HERE).as_posix(), status, dt, error.replace('|', '\\|')))
    bad = [r for r in results if r[1] != 'OK']
    if bad:
        lines += ['', '## Not ok', '']
        for f, status, dt, error, f_log in bad:
            lines.append('- `%s`: %s. %s (log: `%s`)' % (
                f.relative_to(HERE).as_posix(), status, error, f_log.relative_to(HERE).as_posix()))
    REPORT.write_text('\n'.join(lines) + '\n')


# %% Main
def main():
    parser = argparse.ArgumentParser(description='Execute the examples in the gallery and report which fail.')
    parser.add_argument('patterns', nargs='*',
                        help='only the examples whose path (e.g. 60_query/integrate_query.py) contains one of these')
    parser.add_argument('--skip', nargs='*', default=[], metavar='PATTERN',
                        help='leave out the examples whose path contains one of these')
    parser.add_argument('--list', action='store_true', help='only list the examples')
    parser.add_argument('--timeout', type=int, default=3600,
                        help='seconds an example may take, 0 for no limit (default: 3600)')
    parser.add_argument('--use-cache', action='store_true',
                        help='do not execute examples that did not change since sphinx-gallery last ran them')
    parser.add_argument('--direct', action='store_true',
                        help='run the examples with python only, without sphinx-gallery')
    parser.add_argument('--no-final-build', action='store_true',
                        help='do not build the html of the documentation at the end')
    parser.add_argument('--html-dir', type=Path, default=DOC / '_build' / 'html',
                        help='where the html is built (default: doc/_build/html)')
    args = parser.parse_args()

    examples = find_examples()
    if args.patterns:
        examples = [f for f in examples if match(f, args.patterns)]
    if args.skip:
        examples = [f for f in examples if not match(f, args.skip)]
    if not examples:
        sys.exit('No examples found.')
    if args.list:
        for f in examples:
            print(f.relative_to(HERE).as_posix())
        return 0

    if not args.direct:
        try:
            import sphinx_gallery  # noqa: F401
            import sphinx  # noqa: F401
        except ImportError as e:
            sys.exit('%s. Install the documentation requirements (pip install -r doc/requirements.txt), '
                     'or use --direct.' % e)
        if not DOC.exists():
            sys.exit('%s not found' % DOC)

    LOG_DIR.mkdir(exist_ok=True)
    t_start = time.time()
    results = []
    for i, f in enumerate(examples, start=1):
        rel = f.relative_to(HERE).as_posix()
        print('=== [%d/%d] %s' % (i, len(examples), rel), flush=True)
        status, dt, error, f_log = run_example(f, args)
        results.append((f, status, dt, error, f_log))
        print('=== %s: %s in %.0f s%s' % (rel, status, dt, '. ' + error if error else ''), flush=True)
        write_report(results, args, time.time() - t_start, None)   # keep the report up to date

    # Build the html with the pages of the examples that ran. Nothing is executed here.
    final_build = None
    if not args.direct and not args.no_final_build:
        print('=== Building the documentation (no examples executed) in %s' % args.html_dir, flush=True)
        env = dict(os.environ, GALLERY_TIER='none', GALLERY_FILE='', MPLBACKEND='agg')
        rc, output = run_command([sys.executable, '-m', 'sphinx', '-b', 'html', '-q', '.', str(args.html_dir)],
                                 env, DOC, LOG_DIR / 'final_build.log', args.timeout)
        final_build = ('built in `%s`' % args.html_dir if rc == 0
                       else 'the final build failed (%s), see `%s`' % (
                           'timeout' if rc is None else last_error_line(output),
                           (LOG_DIR / 'final_build.log').relative_to(HERE).as_posix()))
        print('=== ' + final_build, flush=True)

    write_report(results, args, time.time() - t_start, final_build)

    print('\nSummary')
    print('  %-62s %-12s %8s' % ('example', 'status', 'time (s)'))
    for f, status, dt, error, f_log in results:
        print('  %-62s %-12s %8.0f' % (f.relative_to(HERE).as_posix(), status, dt))
        if status != 'OK':
            print('      ' + error[:150])
    n_bad = sum(r[1] != 'OK' for r in results)
    print('%d of %d example(s) ran, %d did not. Report: %s' % (len(results) - n_bad, len(results), n_bad, REPORT))
    return 1 if n_bad else 0


if __name__ == '__main__':
    sys.exit(main())
