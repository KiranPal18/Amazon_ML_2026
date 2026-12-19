"""Resume prediction and strictly validate both submission files unattended."""
import argparse
import ctypes
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
from contextlib import ExitStack, redirect_stdout, redirect_stderr

from .common import dump, log


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers',type=int,default=12)
    p.add_argument('--deadline-fast',action='store_true')
    p.add_argument('--cache-records',type=int,default=None)
    p.add_argument('--log',help='Append progress to this file, including child process output')
    p.add_argument('--error-log',help='Append errors to this file')
    a=p.parse_args()
    with ExitStack() as streams:
        for filename,redirect in ((a.log,redirect_stdout),(a.error_log,redirect_stderr)):
            if filename:
                path=Path(filename).resolve(); path.parent.mkdir(parents=True,exist_ok=True)
                stream=streams.enter_context(path.open('a',encoding='utf-8',buffering=1))
                streams.enter_context(redirect(stream))
        run(a)


def run(a):
    root=Path(__file__).resolve().parent.parent
    os.chdir(root)
    runtime=root/'artifacts/runtime'; runtime.mkdir(parents=True,exist_ok=True)
    # An OS-held lock prevents two unattended runners from writing the same shards.
    lock=(runtime/'finish.lock').open('a+b')
    lock.seek(0)
    if os.name=='nt':
        import msvcrt
        try:
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:
            raise SystemExit('Another finish_run process already owns the run lock')
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[name]='1'
    state={'pid':os.getpid(),'workers':a.workers,'started':datetime.datetime.now().astimezone().isoformat(),
           'deadline_fast':a.deadline_fast,'cache_records':a.cache_records,
           'deadline_local':'2026-09-27T23:00:00+05:30',
           'log':str(Path(a.log).resolve()) if a.log else None,
           'error_log':str(Path(a.error_log).resolve()) if a.error_log else None}
    def status(phase,**values):
        state.update(phase=phase,updated=datetime.datetime.now().astimezone().isoformat(),**values)
        dump(runtime/'status.json',state)
    try:
        prediction_args=['--workers',str(a.workers)]
        if a.deadline_fast:
            prediction_args.append('--deadline-fast')
        if a.cache_records is not None:
            prediction_args.extend(['--cache-records',str(a.cache_records)])
        for phase,module,extra in (
                ('predicting','src.predict',prediction_args),
                ('merging_and_validating','src.submit',[])):
            status(phase); log(f'Starting {phase}')
            subprocess.run([sys.executable,'-u','-m',module,*extra],cwd=root,check=True,
                           stdout=sys.stdout,stderr=sys.stderr)
        status('complete',matching=str(root/'output/matching_results.tsv'),candidate=str(root/'output/candidate_pairs.tsv'))
        log('COMPLETE: both submission TSVs generated and strictly validated')
    except BaseException as exc:
        status('failed',error=str(exc)); raise
    finally:
        if os.name=='nt':
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        lock.close()


if __name__=='__main__':
    main()
