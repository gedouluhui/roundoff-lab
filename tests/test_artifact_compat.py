import copy
import io
import json
from pathlib import Path
import re
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from artifact_compat import compare_artifacts, compare_json


class ArtifactCompatibilityTests(unittest.TestCase):
    def test_json_allows_last_bit_but_not_structure_or_text_changes(self):
        expected = {'provenance': {'numpy_version': '1.24.4'},
                    'label': {'numpy_version': 'exact user label'},
                    'metrics': {'value': 1.0, 'count': 7},
                    'labels': ['exact', 'bytes']}
        changed = copy.deepcopy(expected)
        changed['provenance']['numpy_version'] = '2.5.5'
        changed['metrics']['value'] = np.nextafter(1.0, 2.0)
        compare_json(expected, changed)
        for mutate in (
            lambda value: value.pop('metrics'),
            lambda value: value['labels'].__setitem__(0, 'EXACT'),
            lambda value: value['label'].__setitem__('numpy_version', 'changed user label'),
            lambda value: value['metrics'].__setitem__('value', 1.01),
            lambda value: value['metrics'].__setitem__('count', 8),
            lambda value: value['metrics'].__setitem__('extra', None),
        ):
            with self.subTest(mutation=mutate), self.assertRaises(AssertionError):
                compare_json(expected, mutate(copy.deepcopy(changed)))

    def test_html_allows_last_bit_in_embedded_and_visible_numbers_only(self):
        from roundofflab import render_report
        expected = {'schema_version': 1, 'title': 'Exact title', 'sample_label': 'exact',
                    'shapes': {'weights': [1, 1], 'inputs': [2, 1], 'output': [2, 1]},
                    'provenance': {'weight_sha256': 'a' * 64, 'input_sha256': 'b' * 64,
                                   'numpy_version': '1.24.4', 'numerical_policy': 'float64'},
                    'configurations': [{'id': 'candidate', 'bits': 4, 'mode': 'channel',
                        'group_size': None, 'percentile': 100.0,
                        'metrics': {'weight_mse': 1.0, 'weight_max_abs_error': 1.0,
                                    'output_mse': 1.0, 'output_max_abs_error': 1.0,
                                    'relative_output_l2': 1.0, 'clipped_count': 0,
                                    'scale_count': 1},
                        'channels': [{'index': 0, 'weight_mse': 1.0, 'output_mse': 1.0,
                                      'reference_rms': 1.0}],
                        'heatmap': {'metric': 'mean_absolute_weight_error', 'values': [[1.0]],
                                    'row_bounds': [[0, 1]], 'col_bounds': [[0, 1]]}}],
                    'ranking_reversals': [], 'warnings': ['Exact warning']}
        changed = copy.deepcopy(expected)
        changed['provenance']['numpy_version'] = '2.5.5'
        changed['configurations'][0]['metrics']['output_mse'] = np.nextafter(1.0, 2.0)
        compare_artifacts(render_report(expected).encode(), render_report(changed).encode(), '.html')
        changed['title'] = 'Changed title'
        with self.assertRaises(AssertionError):
            compare_artifacts(render_report(expected).encode(), render_report(changed).encode(), '.html')

    def test_html_rejects_nonfinite_numeric_tokens(self):
        def page(number):
            return (b'<script id="report-data" type="application/json">{}</script>'
                    + f'<p>{number}</p>'.encode())

        for left, right in (('1e999', '2e999'), ('1e999', '1e999'), ('-1e999', '1e999')):
            with self.subTest(left=left, right=right), self.assertRaisesRegex(AssertionError, 'nonfinite'):
                compare_artifacts(page(left), page(right), '.html')

    def test_html_preserves_finite_numeric_tolerances(self):
        def page(number):
            return (b'<script id="report-data" type="application/json">{}</script>'
                    + f'<p>{number}</p>'.encode())

        compare_artifacts(page('1.0'), page('1.0000000000000002'), '.html')
        with self.assertRaises(AssertionError):
            compare_artifacts(page('1.0'), page('1.01'), '.html')

    def test_npy_requires_same_dtype_shape_and_semantic_float_values(self):
        output = io.BytesIO()
        original = np.arange(4, dtype=np.float64).reshape(2, 2)
        np.save(output, original, allow_pickle=False)
        expected = output.getvalue()
        changed = original.copy()
        changed[0, 0] = np.nextafter(changed[0, 0], 1.0)
        output = io.BytesIO()
        np.save(output, changed, allow_pickle=False)
        compare_artifacts(expected, output.getvalue(), '.npy')
        for value in (changed.astype(np.float32), np.ones((2, 1), dtype=np.float64),
                      np.array([[1.01, 2.], [3., 4.]], dtype=np.float64),
                      np.asfortranarray(original)):
            output = io.BytesIO()
            np.save(output, value, allow_pickle=False)
            with self.subTest(dtype=value.dtype, shape=value.shape), self.assertRaises(AssertionError):
                compare_artifacts(expected, output.getvalue(), '.npy')

    def test_npy_rejects_appended_bytes_on_either_side(self):
        output = io.BytesIO()
        np.save(output, np.arange(4, dtype=np.float64), allow_pickle=False)
        valid = output.getvalue()
        appended = valid + b'\x00trailing bytes'
        for left, right in ((appended, valid), (valid, appended), (appended, appended)):
            with self.subTest(left_length=len(left), right_length=len(right)), \
                    self.assertRaisesRegex(AssertionError, 'NPY'):
                compare_artifacts(left, right, '.npy')

    def test_numpy_version_normalization_requires_valid_versions_on_both_sides(self):
        invalid_versions = (None, '', 'not-a-version', '1.24', 'v1.24.4',
                            '1.24.4\x00suffix', '1.24.4 ')
        for version in invalid_versions:
            for path in ('provenance', 'cohort'):
                if path == 'provenance':
                    expected = {'provenance': {'numpy_version': version}}
                    actual = {'provenance': {'numpy_version': '2.5.5'}}
                else:
                    expected = {'cohorts': [{'provenance': {'numpy_version': version}}]}
                    actual = {'cohorts': [{'provenance': {'numpy_version': '2.5.5'}}]}
                with self.subTest(version=version, path=path, side='expected'), \
                        self.assertRaisesRegex(AssertionError, 'numpy_version'):
                    compare_json(expected, actual)
                with self.subTest(version=version, path=path, side='actual'), \
                        self.assertRaisesRegex(AssertionError, 'numpy_version'):
                    compare_json(actual, expected)
                with self.subTest(version=version, path=path, side='both'), \
                        self.assertRaisesRegex(AssertionError, 'numpy_version'):
                    compare_json(expected, expected)

    def test_numpy_version_normalization_accepts_recognized_numpy_versions(self):
        for version in ('1.24.4', '2.0.0rc1', '2.0.0.dev0+git20240101.abc123'):
            with self.subTest(version=version):
                compare_json({'provenance': {'numpy_version': '1.24.4'}},
                             {'provenance': {'numpy_version': version}})
                compare_json({'cohorts': [{'provenance': {'numpy_version': '1.24.4'}}]},
                             {'cohorts': [{'provenance': {'numpy_version': version}}]})

    def test_json_tolerances_are_tight_and_fail_closed(self):
        compare_json({'value': 1e-20}, {'value': 0.0})
        with self.assertRaises(AssertionError):
            compare_json({'value': 1e-20}, {'value': 1e-12})
        with self.assertRaises(AssertionError):
            compare_json({'value': True}, {'value': 1})
        with self.assertRaises(AssertionError):
            compare_json({'value': float('nan')}, {'value': float('nan')})


if __name__ == '__main__':
    unittest.main()
