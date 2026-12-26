import asyncio
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark

SLOW_CALL_S = 0.3

def slow_nvidia_smi(cmd, **kwargs):
    time.sleep(SLOW_CALL_S)
    return subprocess.CompletedProcess(cmd, 0, stdout='fake-gpu-row\n', stderr='')

class TelemetryTests(unittest.TestCase):
    def test_sampler_does_not_block_event_loop(self):
        async def run(path):
            stop = asyncio.Event()
            sampler = asyncio.create_task(benchmark.telemetry_sampler(path, stop, 0.05))
            worst = 0.0
            deadline = time.perf_counter() + 2 * SLOW_CALL_S
            while time.perf_counter() < deadline:
                before = time.perf_counter()
                await asyncio.sleep(0.005)
                worst = max(worst, time.perf_counter() - before)
            stop.set()
            await sampler
            return worst

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'gpu.jsonl'
            with mock.patch.object(benchmark.subprocess, 'run', slow_nvidia_smi):
                worst = asyncio.run(run(path))
            self.assertIn('fake-gpu-row', path.read_text())
        self.assertLess(worst, SLOW_CALL_S / 2)

if __name__ == '__main__': unittest.main()
