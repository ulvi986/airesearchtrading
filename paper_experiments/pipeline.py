"""Run the remaining paper steps unattended, logging to results/paper/pipeline_log.txt.

    python -m paper_experiments.pipeline

Stages (each in its own process, so memory is freed between them; finished prediction parts
are skipped by the runner):
  1. LSTM and Transformer walk-forward runs
  2. CPU vs GPU speed benchmark
  3. scaling test
  4. report (evaluation, DM tests, backtest, tables T1-T8, figures F1-F7)
  5. tests
"""
import datetime as dt
import subprocess
import sys
import time

from . import config as C

LOG = C.RESULTS_DIR / 'pipeline_log.txt'

STAGES = [
    ('deep models', ['-m', 'paper_experiments.runner', '--models', 'lstm,transformer']),
    ('speed benchmark', ['-m', 'paper_experiments.benchmark', 'speed']),
    ('scaling test', ['-m', 'paper_experiments.benchmark', 'scaling']),
    ('report', ['-m', 'paper_experiments.report']),
    ('tests', ['-m', 'pytest', '-q', 'tests']),
]


def log(msg, f):
    line = f'[{dt.datetime.now():%Y-%m-%d %H:%M:%S}] {msg}'
    print(line, flush=True)
    f.write(line + '\n')
    f.flush()


def main():
    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(LOG, 'a', encoding='utf-8') as f:
        log('=== pipeline started ===', f)
        for name, args in STAGES:
            log(f'--- stage start: {name}', f)
            t0 = time.time()
            proc = subprocess.Popen([sys.executable, '-u'] + args, cwd=C.REPO, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')
            for line in proc.stdout:
                if 'Warning' in line or 'warnings.warn' in line or 'symlink' in line or 'developer' in line:
                    continue
                f.write(line)
                f.flush()
            code = proc.wait()
            status = 'OK' if code == 0 else f'FAILED (exit code {code})'
            log(f'--- stage end: {name}: {status} after {(time.time() - t0) / 60:.1f} min', f)
        log('=== pipeline finished ===', f)


if __name__ == '__main__':
    main()
