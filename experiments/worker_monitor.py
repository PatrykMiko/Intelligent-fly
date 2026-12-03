"""Fresh-process stages with progress-based timeout and bounded Ctrl+C cleanup."""
from __future__ import annotations

import os
from pathlib import Path
import signal
import subprocess
import threading
import time

from scripts.prepare_connectome import write_json


def _stop_worker(process, grace=3.0):
    if process.poll() is not None:return
    try:
        if os.name == "nt": process.terminate()
        else: os.killpg(process.pid,signal.SIGTERM)
    except ProcessLookupError:return
    try:process.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        try:
            if os.name == "nt": process.kill()
            else: os.killpg(process.pid,signal.SIGKILL)
        except ProcessLookupError:pass
        process.wait(timeout=grace)


def stop_worker(process, grace=3.0):
    # Repeated Ctrl+C must not interrupt cleanup and leave a CUDA worker alive.
    main = threading.current_thread() is threading.main_thread()
    previous = signal.signal(signal.SIGINT, signal.SIG_IGN) if main else None
    try: _stop_worker(process, grace)
    finally:
        if main: signal.signal(signal.SIGINT, previous)


def watch_worker(command,root,stage,timeout=900.0,poll_seconds=1.0):
    """Only real progress file changes reset the timer; not periodic heartbeats."""
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    options = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt"
               else {"start_new_session": True})
    process=subprocess.Popen(command, **options)
    old_handlers={}
    if threading.current_thread() is threading.main_thread():
        def terminate(signum,frame):raise SystemExit(128+signum)
        signals = [signal.SIGTERM]
        if hasattr(signal, "SIGHUP"): signals.append(signal.SIGHUP)
        for sig in signals:
            old_handlers[sig]=signal.signal(sig,terminate)
    last=time.monotonic();seen={}
    try:
        while process.poll() is None:
            for path in [root/'activity.json',*root.glob('*/seed*/progress.json')]:
                try:stamp=path.stat().st_mtime_ns
                except FileNotFoundError:continue
                if seen.get(str(path))!=stamp:
                    seen[str(path)]=stamp;last=time.monotonic()
            if time.monotonic()-last>timeout:
                stop_worker(process)
                write_json(root/'worker_failure.json',{'stage':stage,'reason':'no_progress_timeout',
                           'timeout_seconds':timeout,'worker_pid':process.pid,'updated_unix':time.time()})
                raise TimeoutError(f'Brak postępu przez {timeout:g} s; zatrzymano tylko proces {stage}. Ostatni checkpoint zachowany.')
            time.sleep(poll_seconds)
        if process.returncode:
            write_json(root/'worker_failure.json',{'stage':stage,'reason':'worker_exit','returncode':process.returncode})
            raise RuntimeError(f'Proces {stage} zakończył się kodem {process.returncode}')
    except KeyboardInterrupt:
        stop_worker(process)
        write_json(root/'worker_failure.json',{'stage':stage,'reason':'user_interrupt'})
        raise
    except SystemExit as exc:
        stop_worker(process)
        write_json(root/'worker_failure.json',{'stage':stage,'reason':'supervisor_signal','exitcode':exc.code})
        raise
    finally:
        try:
            if process.poll() is None:stop_worker(process)
        finally:
            for sig,handler in old_handlers.items():signal.signal(sig,handler)
