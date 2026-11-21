import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import pytest

from experiments.worker_monitor import watch_worker,stop_worker


def test_timeout_kills_only_child_and_retains_checkpoint(tmp_path):
    (tmp_path/'last.pt').write_bytes(b'checkpoint')
    cmd=[sys.executable,'-c','import signal,time; signal.signal(signal.SIGTERM,signal.SIG_IGN); time.sleep(60)']
    with pytest.raises(TimeoutError,match='Brak postępu'):
        watch_worker(cmd,tmp_path,'train',timeout=.2,poll_seconds=.05)
    r=json.loads((tmp_path/'worker_failure.json').read_text())
    assert r['reason']=='no_progress_timeout'
    with pytest.raises(ProcessLookupError):os.kill(r['worker_pid'],0)
    assert (tmp_path/'last.pt').read_bytes()==b'checkpoint'


def test_progress_allows_longer_total_runtime(tmp_path):
    code='import pathlib,time; p=pathlib.Path('+repr(str(tmp_path/'activity.json'))+');\nfor i in range(6):\n p.write_text(str(i)); time.sleep(.1)\n'
    watch_worker([sys.executable,'-c',code],tmp_path,'probe',timeout=.3,poll_seconds=.02)
    assert not (tmp_path/'worker_failure.json').exists()


def test_worker_error_is_reported(tmp_path):
    with pytest.raises(RuntimeError,match='7'):
        watch_worker([sys.executable,'-c','raise SystemExit(7)'],tmp_path,'probe',timeout=2,poll_seconds=.02)
    assert json.loads((tmp_path/'worker_failure.json').read_text())['returncode']==7


def test_keyboard_interrupt_reaps_worker(tmp_path,monkeypatch):
    import experiments.worker_monitor as monitor
    real_sleep=time.sleep
    first=True
    def interrupt(seconds):
        nonlocal first
        if first:
            first=False
            raise KeyboardInterrupt
        return real_sleep(seconds)
    monkeypatch.setattr(monitor.time,'sleep',interrupt)
    with pytest.raises(KeyboardInterrupt):
        watch_worker([sys.executable,'-c','import time;time.sleep(60)'],tmp_path,'train',timeout=2)
    assert json.loads((tmp_path/'worker_failure.json').read_text())['reason']=='user_interrupt'


def test_terminal_hangup_reaps_detached_worker(tmp_path):
    # Real SIGHUP to a separate supervisor process, as when its terminal closes.
    child_script=tmp_path/'child.py'
    child_script.write_text('import os,pathlib,time\npathlib.Path('+repr(str(tmp_path/'child.pid'))+').write_text(str(os.getpid()))\ntime.sleep(60)\n')
    code='from experiments.worker_monitor import watch_worker; import sys; watch_worker([sys.executable,'+repr(str(child_script))+'],'+repr(str(tmp_path))+',"train",timeout=20,poll_seconds=.05)'
    supervisor=subprocess.Popen([sys.executable,'-c',code],start_new_session=True)
    try:
        deadline=time.monotonic()+15
        while not (tmp_path/'child.pid').exists():
            if supervisor.poll() is not None or time.monotonic()>deadline:pytest.fail('worker failed to start')
            time.sleep(.05)
        child_pid=int((tmp_path/'child.pid').read_text())
        os.kill(supervisor.pid,signal.SIGHUP)
        assert supervisor.wait(timeout=10)==129
        with pytest.raises(ProcessLookupError):os.kill(child_pid,0)
        assert json.loads((tmp_path/'worker_failure.json').read_text())['reason']=='supervisor_signal'
    finally:stop_worker(supervisor)
