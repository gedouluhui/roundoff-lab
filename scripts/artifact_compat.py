"""Compare generated artifacts across NumPy versions without hiding real drift.

Same-environment reproducibility still uses raw bytes. This comparator permits
only last-bit-scale numeric drift and the genuine runtime NumPy version string;
all keys, sequence lengths, scalar types, labels and other bytes must match.
"""
from __future__ import annotations

import io
import json
import math
import re
from html.parser import HTMLParser
from pathlib import Path

import numpy as np

RTOL = 1e-12
ATOL = 1e-15
REPORT_PAYLOAD = re.compile(
    r'(<script id="report-data" type="application/json">)(.*?)(</script>)', re.DOTALL
)
NUMBER = re.compile(r'(?<![\w.])[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?(?![\w.])')


def _assert(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def _is_normalized_numpy_version(value) -> bool:
    if not isinstance(value, str) or not value.isascii() or not value.isprintable():
        return False
    if re.fullmatch(
            r'[0-9]+\.[0-9]+\.[0-9]+(?:(?:a|b|rc)[0-9]+)?(?:\.dev[0-9]+)?'
            r'(?:\+[A-Za-z0-9]+(?:[.-][A-Za-z0-9]+)*)?', value) is None:
        return False
    try:
        np.lib.NumpyVersion(value)
    except ValueError:
        return False
    return True


def _normalize_versions(value, path=()):
    if isinstance(value, dict):
        result = {}
        for name, item in value.items():
            numpy_provenance = (
                name == 'numpy_version'
                and (path == ('provenance',)
                     or (len(path) == 3 and path[0] == 'cohorts' and path[2] == 'provenance'))
            )
            if numpy_provenance:
                _assert(_is_normalized_numpy_version(item),
                        f'{path + (name,)}: invalid NumPy version {item!r}')
                result[name] = '<numpy-version>'
            else:
                result[name] = _normalize_versions(item, path + (name,))
        return result
    if isinstance(value, list):
        return [_normalize_versions(item, path + (index,)) for index, item in enumerate(value)]
    return value


def _compare_value(expected, actual, path: str) -> None:
    numeric = isinstance(expected, (float, np.floating)) and not isinstance(expected, (bool, np.bool_))
    numeric_actual = isinstance(actual, (float, np.floating)) and not isinstance(actual, (bool, np.bool_))
    _assert((numeric and numeric_actual) or type(expected) is type(actual),
            f'{path}: scalar/container type {type(expected).__name__} != {type(actual).__name__}')
    if isinstance(expected, dict):
        _assert(list(expected) == list(actual), f'{path}: object keys or key order differ')
        for key in expected:
            _compare_value(expected[key], actual[key], f'{path}.{key}')
    elif isinstance(expected, list):
        _assert(len(expected) == len(actual), f'{path}: array length differs')
        for index, (left, right) in enumerate(zip(expected, actual, strict=False)):
            _compare_value(left, right, f'{path}[{index}]')
    elif numeric:
        expected, actual = float(expected), float(actual)
        _assert(math.isfinite(expected) and math.isfinite(actual), f'{path}: nonfinite number')
        _assert(math.isclose(expected, actual, rel_tol=RTOL, abs_tol=ATOL),
                f'{path}: numeric drift {expected!r} != {actual!r} exceeds {RTOL=} {ATOL=}')
    else:
        _assert(expected == actual, f'{path}: exact value differs: {expected!r} != {actual!r}')


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'duplicate JSON key: {key}')
        result[key] = value
    return result


def _invalid_constant(value):
    raise ValueError(f'nonfinite JSON number: {value}')


def _load_json(content: bytes):
    return json.loads(content.decode('utf-8'), object_pairs_hook=_unique_object,
                      parse_constant=_invalid_constant)


def compare_json(expected, actual) -> None:
    """Compare parsed JSON-compatible values with tight floating-point drift."""
    _compare_value(_normalize_versions(expected), _normalize_versions(actual), '$')


class _HtmlTokens(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=False)
        self.tokens: list[tuple[str, object]] = []

    def _text(self, text: str) -> None:
        position = 0
        for match in NUMBER.finditer(text):
            if match.start() > position:
                self.tokens.append(('bytes', text[position:match.start()]))
            number = float(match.group())
            _assert(math.isfinite(number), f'nonfinite HTML number: {match.group()}')
            self.tokens.append(('number', number))
            position = match.end()
        if position < len(text):
            self.tokens.append(('bytes', text[position:]))

    def handle_starttag(self, tag, attrs):
        self.tokens.append(('bytes', self.get_starttag_text()))

    def handle_startendtag(self, tag, attrs):
        self.tokens.append(('bytes', self.get_starttag_text()))

    def handle_endtag(self, tag):
        self.tokens.append(('bytes', f'</{tag}>'))

    def handle_data(self, data):
        self._text(data)

    def handle_entityref(self, name):
        self.tokens.append(('bytes', f'&{name};'))

    def handle_charref(self, name):
        self.tokens.append(('bytes', f'&#{name};'))

    def handle_comment(self, data):
        self.tokens.append(('bytes', f'<!--{data}-->'))

    def handle_decl(self, decl):
        self.tokens.append(('bytes', f'<!{decl}>'))

    def handle_pi(self, data):
        self.tokens.append(('bytes', f'<?{data}>'))


def _compare_html_fragment(expected: bytes, actual: bytes, path: str) -> None:
    left, right = _HtmlTokens(), _HtmlTokens()
    left.feed(expected.decode('utf-8'))
    right.feed(actual.decode('utf-8'))
    left.close(); right.close()
    _assert(len(left.tokens) == len(right.tokens), f'{path}: HTML token structure differs')
    for index, ((kind_a, a), (kind_b, b)) in enumerate(zip(left.tokens, right.tokens, strict=False)):
        token_path = f'{path}.token[{index}]'
        _assert(kind_a == kind_b, f'{token_path}: HTML token kind differs')
        if kind_a == 'bytes':
            _assert(a == b, f'{token_path}: exact HTML bytes/text differ')
        else:
            _assert(math.isclose(a, b, rel_tol=RTOL, abs_tol=ATOL),
                    f'{token_path}: numeric HTML drift {a!r} != {b!r}')


def _npy_header(content: bytes):
    stream = io.BytesIO(content)
    version = np.lib.format.read_magic(stream)
    if version == (1, 0):
        shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(stream)
    elif version == (2, 0):
        shape, fortran_order, dtype = np.lib.format.read_array_header_2_0(stream)
    else:
        raise AssertionError(f'$: unsupported NPY format version {version}')
    payload_size = math.prod(shape) * dtype.itemsize
    _assert(stream.tell() + payload_size == len(content),
            '$: NPY payload length does not match header (trailing bytes or truncation)')
    return content[:stream.tell()], shape, fortran_order, dtype


def compare_artifacts(expected: bytes, actual: bytes, suffix: str) -> None:
    """Semantically compare JSON/HTML/NPY, tolerating only numeric last bits."""
    suffix = suffix.lower()
    if suffix == '.json':
        compare_json(_load_json(expected), _load_json(actual))
        return
    if suffix == '.html':
        matches_a = list(REPORT_PAYLOAD.finditer(expected.decode('utf-8')))
        matches_b = list(REPORT_PAYLOAD.finditer(actual.decode('utf-8')))
        _assert(len(matches_a) == len(matches_b) == 1, '$: expected exactly one embedded report')
        a, b = matches_a[0], matches_b[0]
        compare_json(_load_json(a.group(2).encode('utf-8')),
                     _load_json(b.group(2).encode('utf-8')))
        _compare_html_fragment(expected[:a.start()], actual[:b.start()], '$.html.prefix')
        _compare_html_fragment(expected[a.end():], actual[b.end():], '$.html.suffix')
        return
    if suffix == '.npy':
        header_a, shape_a, fortran_a, dtype_a = _npy_header(expected)
        header_b, shape_b, fortran_b, dtype_b = _npy_header(actual)
        _assert(header_a == header_b, '$: exact NPY header/structure differs')
        left_stream, right_stream = io.BytesIO(expected), io.BytesIO(actual)
        left = np.load(left_stream, allow_pickle=False)
        right = np.load(right_stream, allow_pickle=False)
        _assert(left_stream.tell() == len(expected) and right_stream.tell() == len(actual),
                '$: NPY was not consumed exactly')
        _assert(left.shape == right.shape, '$: NPY shape differs')
        _assert(left.dtype == right.dtype, '$: NPY dtype differs')
        if np.issubdtype(left.dtype, np.floating):
            _assert(np.isfinite(left).all() and np.isfinite(right).all(), '$: NPY contains nonfinite values')
            np.testing.assert_allclose(left, right, rtol=RTOL, atol=ATOL)
        else:
            np.testing.assert_array_equal(left, right)
        return
    _assert(expected == actual, f'$: unsupported artifact {suffix}; bytes differ')


def main(argv: list[str] | None = None) -> int:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('expected', type=Path)
    parser.add_argument('actual', type=Path)
    args = parser.parse_args(argv)
    compare_artifacts(args.expected.read_bytes(), args.actual.read_bytes(), args.expected.suffix)
    print(f'artifacts: semantically compatible ({args.expected.name})')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
