"""The compiled core and the pure-Python interpretation of the same source must
agree exactly. This guards the pure-Python baseline used by the benchmark and
catches numba-specific integer-typing surprises."""

from __future__ import annotations

import json
import os
import subprocess
import sys

from gbjit import GameBoy, build_workload_rom

SNIPPET = """
import json
from gbjit import GameBoy, build_workload_rom
gb = GameBoy(build_workload_rom())
gb.run_frames(2)
print(json.dumps([gb.screen_hash(), gb.cycles, gb.reg("HL"), gb.reg("AF"), gb.pc]))
"""


def test_interpreted_and_compiled_runs_match() -> None:
    gb = GameBoy(build_workload_rom())
    gb.run_frames(2)
    compiled = [gb.screen_hash(), gb.cycles, gb.reg("HL"), gb.reg("AF"), gb.pc]

    env = {**os.environ, "NUMBA_DISABLE_JIT": "1"}
    out = subprocess.run(
        [sys.executable, "-c", SNIPPET],
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=300,
    )
    assert json.loads(out.stdout) == compiled
