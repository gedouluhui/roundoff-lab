import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from roundofflab.analysis import fingerprint
from roundofflab.report import render_report


def _quanto_available():
    if importlib.util.find_spec('torch') is None:
        return False
    try:
        return importlib.util.find_spec('optimum.quanto') is not None
    except ModuleNotFoundError as exc:
        if exc.name == 'optimum':
            return False
        raise


QUANTO_AVAILABLE = _quanto_available()


class OptionalQuantizerStudyTests(unittest.TestCase):
    @unittest.skipUnless(QUANTO_AVAILABLE, 'optional real Quanto study requires torch and optimum-quanto; no install is performed')
    def test_real_quantizer_exports_one_linear_through_study(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as repeat:
            for output in (tmp, repeat):
                result = subprocess.run([sys.executable, str(root / 'examples' / 'quantizer_study.py'),
                                         '--out', output], text=True, capture_output=True, timeout=120)
                self.assertEqual(result.returncode, 0, result.stderr)
            for name in ('report.json', 'study.json', 'index.html', 'reference.npy',
                         'optimum-quanto-qint8.npy', 'candidates.json'):
                self.assertEqual((Path(tmp) / name).read_bytes(), (Path(repeat) / name).read_bytes(), name)
            output = Path(tmp)
            report = json.loads((output / 'report.json').read_text(encoding='utf-8'))
            metadata = json.loads((output / 'study.json').read_text(encoding='utf-8'))
            self.assertEqual(report['schema_version'], 2)
            self.assertEqual(report['selection']['candidate_id'], 'external:optimum-quanto-qint8')
            entries = {entry['id']: entry for entry in report['cohorts']['validation']['configurations']}
            self.assertEqual(list(entries), ['external:optimum-quanto-qint8'])
            self.assertGreater(entries['external:optimum-quanto-qint8']['metrics']['propagated_mse'], 0)
            self.assertEqual(metadata['quantizer']['name'], 'optimum-quanto')
            self.assertEqual(metadata['quantizer']['version'], '0.2.7')
            self.assertEqual(metadata['quantizer']['weight_type'], 'qint8')
            self.assertTrue(metadata['versions']['torch'])
            self.assertEqual(metadata['model']['kind'], 'local_tiny_pytorch_feedforward')
            self.assertEqual(metadata['model']['seed'], 1729)
            self.assertEqual(metadata['layer']['name'], 'projection')
            self.assertEqual(metadata['layer']['type'], 'torch.nn.modules.linear.Linear')
            self.assertEqual(metadata['layer']['shape'], [4, 8])
            self.assertEqual(report['cohorts']['discovery']['shapes']['weights'], [4, 8])
            self.assertEqual(metadata['cohorts']['discovery']['source_sample_indices'], list(range(8)))
            self.assertEqual(metadata['cohorts']['validation']['source_sample_indices'], list(range(8, 16)))
            self.assertTrue(metadata['cohorts']['discovery']['used_for_quantizer_calibration'])
            self.assertFalse(metadata['cohorts']['validation']['used_for_quantizer_calibration'])
            self.assertEqual(report['cohort_checks']['exact_row_overlap']['status'], 'no_exact_overlap')
            self.assertEqual(report['cohort_checks']['exact_row_overlap']['shared_row_occurrences'], 0)
            self.assertFalse(report['cohort_checks']['independence_verified'])
            reference = np.load(output / 'reference.npy', allow_pickle=False)
            candidate = np.load(output / 'optimum-quanto-qint8.npy', allow_pickle=False)
            self.assertEqual(metadata['hashes']['reference_sha256'], fingerprint(reference))
            self.assertEqual(metadata['hashes']['candidate_sha256'], fingerprint(candidate))
            self.assertEqual(metadata['hashes']['candidate_sha256'], entries['external:optimum-quanto-qint8']['candidate_sha256'])
            for name in ('discovery', 'validation'):
                self.assertEqual(metadata['cohorts'][name]['sha256'],
                                 report['cohorts'][name]['provenance']['input_sha256'])
            self.assertFalse(np.array_equal(reference, candidate))
            self.assertEqual((output / 'index.html').read_text(encoding='utf-8'), render_report(report))
            self.assertNotIn('task_accuracy', json.dumps(metadata).lower())
            self.assertNotIn('perplexity', json.dumps(metadata).lower())


class OptionalDependencyDiscoveryTests(unittest.TestCase):
    def test_missing_optimum_skips_without_masking_installed_package_errors(self):
        script = r'''
import importlib.machinery
import importlib.util
import io
from pathlib import Path
import runpy
import sys
import unittest
from unittest.mock import patch

path = Path(sys.argv[1])
real_find_spec = importlib.util.find_spec

def missing_optimum(name, *args, **kwargs):
    if name == 'torch':
        return importlib.machinery.ModuleSpec('torch', loader=None)
    if name == 'optimum.quanto':
        raise ModuleNotFoundError("No module named 'optimum'", name='optimum')
    return real_find_spec(name, *args, **kwargs)

with patch('importlib.util.find_spec', side_effect=missing_optimum):
    namespace = runpy.run_path(str(path))
assert namespace['QUANTO_AVAILABLE'] is False
suite = unittest.defaultTestLoader.loadTestsFromTestCase(namespace['OptionalQuantizerStudyTests'])
result = unittest.TextTestRunner(stream=io.StringIO()).run(suite)
assert not result.errors and not result.failures, (result.errors, result.failures)
assert len(result.skipped) == 1, result.skipped

for error in (RuntimeError('broken optimum installation'),
              ModuleNotFoundError("No module named 'missing_dependency'", name='missing_dependency'),
              ModuleNotFoundError("No module named 'optimum.quanto'", name='optimum.quanto')):
    def broken_install(name, *args, _error=error, **kwargs):
        if name == 'torch':
            return importlib.machinery.ModuleSpec('torch', loader=None)
        if name == 'optimum.quanto':
            raise _error
        return real_find_spec(name, *args, **kwargs)

    with patch('importlib.util.find_spec', side_effect=broken_install):
        try:
            runpy.run_path(str(path))
        except Exception as caught:
            assert caught is error, (caught, error)
        else:
            raise AssertionError(f'{type(error).__name__} was masked')
print('optional discovery regression: OK')
'''
        root = Path(__file__).resolve().parents[1]
        result = subprocess.run([sys.executable, '-c', script, str(Path(__file__).resolve())],
                                cwd=root, text=True, capture_output=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('optional discovery regression: OK', result.stdout)


class SanitizedQuantizerReportTests(unittest.TestCase):
    def test_checked_in_report_is_sanitized_and_self_consistent(self):
        root = Path(__file__).resolve().parents[1] / 'docs' / 'quantizer-study'
        report = json.loads((root / 'report.json').read_text(encoding='utf-8'))
        metadata = json.loads((root / 'study.json').read_text(encoding='utf-8'))
        page = (root / 'index.html').read_text(encoding='utf-8')
        serialized = json.dumps({'report': report, 'metadata': metadata}) + page
        self.assertNotRegex(serialized, r'[A-Za-z]:\\|/Users/|/home/|lyj20')
        self.assertNotIn('task_accuracy', serialized.lower())
        self.assertNotIn('perplexity', serialized.lower())
        self.assertTrue(any('not model accuracy' in warning for warning in report['warnings']))
        self.assertEqual(metadata['quantizer']['version'], '0.2.7')
        self.assertEqual(metadata['cohorts']['discovery']['source_sample_indices'], list(range(8)))
        self.assertEqual(metadata['cohorts']['validation']['source_sample_indices'], list(range(8, 16)))
        self.assertEqual(page, render_report(report))
        self.assertFalse((root / 'reference.npy').exists())
        self.assertFalse((root / 'optimum-quanto-qint8.npy').exists())
        for key in ('reference_sha256', 'candidate_sha256'):
            self.assertRegex(metadata['hashes'][key], r'^[0-9a-f]{64}$')


if __name__ == '__main__':
    unittest.main()
