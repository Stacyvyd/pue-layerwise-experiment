"""Server exit/status contract; these tests do not require torch."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import subprocess
import sys
import unittest
from unittest.mock import patch

import run_experiment2 as entry
from experiment2.errors import Paused, GenerationLimitReached


class ServerExitTests(unittest.TestCase):
    def test_uniform_configuration_validation(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            entry.parser().parse_args(['--run-uniform', 'maybe'])

    def test_expected_stops_preserve_results_and_allow_download(self):
        for error, status in (
            (ValueError('Nonpositive trace'), 'failed'),
            (FloatingPointError('Nonfinite metrics'), 'failed'),
            (RuntimeError('CUDA out of memory'), 'failed'),
            (Paused('cycle budget'), 'paused'),
            (GenerationLimitReached('not converged'), 'incomplete'),
        ):
            with self.subTest(error=type(error).__name__), tempfile.TemporaryDirectory() as tmp:
                output = Path(tmp)
                trace = output / 'sensitivity' / 'traces.csv'

                def stop(args):
                    trace.parent.mkdir()
                    trace.write_text('layer,S_l,SE\na,-1,0.1\n')
                    raise error

                with patch.object(entry, 'run_experiment', side_effect=stop):
                    with contextlib.redirect_stderr(io.StringIO()):
                        code = entry.main(['--output-dir', tmp])
                self.assertEqual(code, 0)
                self.assertEqual(trace.read_text(), 'layer,S_l,SE\na,-1,0.1\n')
                report = json.loads((output / 'run_status.json').read_text())
                self.assertEqual(report['status'], status)
                self.assertFalse(report['experiment_complete'])
                self.assertEqual(report['error_type'], type(error).__name__)
                self.assertIn(str(error), report['traceback'])

    def test_real_cli_validation_error_exits_zero_and_writes_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = subprocess.run(
                [sys.executable, '-B', str(Path(entry.__file__)),
                 '--output-dir', tmp, '--probes', '1'],
                text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads((Path(tmp) / 'run_status.json').read_text())
            self.assertEqual(report['status'], 'failed')
            self.assertEqual(report['error_type'], 'ValueError')
            self.assertIn('probes must be >= 2', report['error'])
            self.assertFalse(report['experiment_complete'])

    def test_resume_replaces_previous_error_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(entry, 'run_experiment', side_effect=ValueError('bad trace')):
                with contextlib.redirect_stderr(io.StringIO()):
                    self.assertEqual(entry.main(['--output-dir', tmp]), 0)
            with patch.object(entry, 'run_experiment'):
                self.assertEqual(entry.main(['--output-dir', tmp, '--resume']), 0)
            report = json.loads((Path(tmp) / 'run_status.json').read_text())
            self.assertTrue(report['experiment_complete'])
            self.assertEqual(report['status'], 'complete')
            self.assertNotIn('error', report)

    def test_unexpected_error_is_reported_with_nonzero_exit(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(entry, 'run_experiment', side_effect=TypeError('bug')):
                with contextlib.redirect_stderr(io.StringIO()):
                    self.assertEqual(entry.main(['--output-dir', tmp]), 1)
            report = json.loads((Path(tmp) / 'run_status.json').read_text())
            self.assertEqual(report['status'], 'failed')
            self.assertFalse(report['expected_stop'])


if __name__ == '__main__':
    unittest.main()
