"""Regresje: wiele ziaren i ochrona zapisanych wyników."""
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

import pytest

pytest.importorskip("torch")

from train.train import load_config, run

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("with_set", [False, True])
def test_run_seeds_preserves_all_five_seeds(tmp_path, with_set):
    if shutil.which("bash") is None:
        pytest.skip("skrypt wymaga bash")
    calls = tmp_path / "calls.jsonl"
    recorder = tmp_path / "record.py"
    recorder.write_text(
        "import json, os, sys\n"
        "with open(os.environ['SEED_TEST_CALLS'], 'a') as f:\n"
        "    f.write(json.dumps(sys.argv[1:]) + '\\n')\n",
        encoding="utf-8",
    )
    launcher = tmp_path / "python"
    launcher.write_text(
        f"#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(recorder))} \"$@\"\n",
        encoding="utf-8",
    )
    launcher.chmod(0o755)
    command = ["bash", "experiments/run_seeds.sh", "gru"]
    if with_set:
        command.append("--set")
    command += ["name=gru_test", "train.steps=1"]
    subprocess.run(command, cwd=ROOT, check=True, env={
        **os.environ, "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"],
        "SEED_TEST_CALLS": str(calls),
    })
    rows = [json.loads(line) for line in calls.read_text().splitlines()]
    assert len(rows) == 5
    for seed, args in enumerate(rows):
        assert args.count("--set") == 1
        cfg = load_config(ROOT / args[args.index("--config") + 1], args[args.index("--set") + 1:])
        assert cfg["seed"] == seed
        assert cfg["name"] == "gru_test" and cfg["train"]["steps"] == 1


def test_training_refuses_to_overwrite_results(tmp_path):
    directory = tmp_path / "existing" / "seed0"
    directory.mkdir(parents=True)
    previous = directory / "results.json"
    previous.write_text('{"previous": true}', encoding="utf-8")
    with pytest.raises(FileExistsError, match="name lub out_dir"):
        run({"name": "existing", "seed": 0, "out_dir": str(tmp_path)})
    assert previous.read_text() == '{"previous": true}'
    assert list(directory.iterdir()) == [previous]
