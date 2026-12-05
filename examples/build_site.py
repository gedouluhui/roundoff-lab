"""Generate the public schema-2 synthetic study and an evidence-based SVG preview."""
from __future__ import annotations

import argparse
from html import escape
from pathlib import Path

from roundofflab.io import write_artifacts

try:
    from .build_study import build_payloads
except ImportError:
    from build_study import build_payloads


def preview(study: dict) -> str:
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="610" viewBox="0 0 1200 610" role="img" aria-labelledby="title desc">',
             '<title id="title">RoundoffLab: choose on discovery, inspect on validation</title>',
             '<desc id="desc">Synthetic propagated errors and 95 percent row-bootstrap confidence intervals for two export fixtures. See the adjacent schema-2 report for full evidence.</desc>',
             '<rect width="1200" height="610" rx="16" fill="#edf3f8"/>',
             '<style>text{font-family:Segoe UI,Arial,sans-serif}.mono{font-family:Consolas,monospace}</style>']
    def text(x, y, value, size=16, color='#182e49', cls=''):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" class="{cls}">{escape(str(value))}</text>')
    text(40, 52, 'RoundoffLab', 26)
    text(40, 105, 'Choose on discovery. Inspect on validation.', 35)
    text(40, 142, 'Synthetic export fixtures • fixed selection • float64 linear-layer evidence', 16, '#52657a')
    for left, cohort, heading in ((40, 'discovery', 'Discovery'), (625, 'validation', 'Validation')):
        parts.append(f'<rect x="{left}" y="180" width="535" height="320" rx="10" fill="white" stroke="#d6e0e8"/>')
        text(left + 24, 218, heading, 23)
        text(left + 24, 250, 'Export fixture        Propagated MSE    95% bootstrap CI', 13, '#52657a', 'mono')
        configurations = {c['id']: c for c in study['cohorts'][cohort]['configurations']}
        intervals = study['confidence_intervals']['cohorts'][cohort]['configurations']
        for y, candidate_id, label, color in ((304, 'external:absmax-export', 'Absmax export', '#246889'),
                                              (397, 'external:p95-export', 'Clip p95 export', '#b74b22')):
            metrics = configurations[candidate_id]['metrics']
            interval = intervals[candidate_id]['propagated_mse']
            ci = f'[{interval["lower"]:.4g}, {interval["upper"]:.4g}]'
            text(left + 24, y, label, 19, color)
            text(left + 265, y, format(metrics['propagated_mse'], '.4g'), 19, '#182e49', 'mono')
            text(left + 390, y, ci, 17, '#182e49', 'mono')
            text(left + 24, y + 27, 'RoundoffLab-generated; not a third-party result', 13, '#52657a')
        text(left + 24, 470, 'Intervals describe sampling uncertainty, not significance.', 13, '#52657a')
    text(40, 550, f'Fixed candidate: {study["selection"]["candidate_id"]}', 23)
    text(40, 583, 'Seed 1729 · 1,000 row resamples · no GPU · no model conversion · no accuracy claims', 14, '#52657a')
    parts.append('</svg>')
    return ''.join(parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path(__file__).resolve().parents[1] / 'docs')
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()
    study_payloads,study=build_payloads()
    payloads={'index.html':study_payloads['index.html'],'report.json':study_payloads['report.json'],
              'preview.svg':preview(study).encode('utf-8'),'.nojekyll':b''}
    write_artifacts(args.out, payloads, force=args.force)
    print(f'Generated schema-2 synthetic demo in {args.out}')


if __name__ == '__main__':
    main()
