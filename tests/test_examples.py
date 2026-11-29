import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET


NUMPY_VERSION = re.compile(rb'("numpy_version"\s*:\s*")[^"]+(")')


def stable_artifact(content: bytes) -> bytes:
    """Ignore only the runtime NumPy version recorded in genuine provenance."""
    return NUMPY_VERSION.sub(rb'\1<numpy-version>\2', content)


class SiteExampleTests(unittest.TestCase):
    def test_study_example_is_reproducible_from_manifest(self):
        script = Path(__file__).resolve().parents[1] / 'examples' / 'build_study.py'
        with tempfile.TemporaryDirectory() as tmp:
            result = subprocess.run([sys.executable, str(script), '--out', tmp],text=True,capture_output=True,timeout=45)
            self.assertEqual(result.returncode,0,result.stderr)
            root=Path(tmp);data=json.loads((root/'report.json').read_text(encoding='utf-8'))
            self.assertEqual(data['selection']['candidate_id'],'external:p95-export')
            self.assertEqual(data['selection']['validation_best_ids'],['external:absmax-export'])
            self.assertIn('synthetic',data['cohorts']['discovery']['sample_label'])
            cli=subprocess.run([sys.executable,'-m','roundofflab','study','--weights',str(root/'weights.npy'),
                '--discovery',str(root/'discovery.npy'),'--validation',str(root/'validation.npy'),
                '--candidates',str(root/'candidates.json'),'--out',str(root/'rerun')],text=True,capture_output=True,timeout=45)
            self.assertEqual(cli.returncode,0,cli.stderr)
            rerun=json.loads((root/'rerun/report.json').read_text())
            self.assertEqual(data['selection'],rerun['selection'])
            self.assertTrue((root/'index.html').exists())

    def test_site_is_generated_from_current_study_renderer(self):
        script = Path(__file__).resolve().parents[1] / 'examples' / 'build_site.py'
        with tempfile.TemporaryDirectory() as tmp:
            run = subprocess.run([sys.executable, str(script), '--out', tmp],
                                 text=True, capture_output=True, timeout=45)
            self.assertEqual(run.returncode, 0, run.stderr)
            root = Path(tmp)
            data = json.loads((root / 'report.json').read_text(encoding='utf-8'))
            self.assertEqual(data['schema_version'], 2)
            self.assertEqual(data['report_type'], 'validation_study')
            self.assertEqual(data['selection']['candidate_id'], 'external:p95-export')
            page = (root / 'index.html').read_text(encoding='utf-8')
            self.assertIn('id="report-data"', page)
            self.assertIn('95% bootstrap CI', page)
            svg = ET.parse(root / 'preview.svg').getroot()
            text = ' '.join(svg.itertext())
            self.assertIn('Discovery', text)
            self.assertIn('Validation', text)
            self.assertIn('synthetic', text.lower())

    def test_checked_in_public_artifacts_match_site_generator(self):
        root = Path(__file__).resolve().parents[1]
        script = root / 'examples' / 'build_site.py'
        with tempfile.TemporaryDirectory() as tmp:
            run = subprocess.run([sys.executable, str(script), '--out', tmp],
                                 text=True, capture_output=True, timeout=45)
            self.assertEqual(run.returncode, 0, run.stderr)
            for name in ('index.html', 'report.json', 'preview.svg', '.nojekyll'):
                with self.subTest(artifact=name):
                    self.assertTrue((root / 'docs' / name).is_file(), f'missing docs/{name}')
                    self.assertEqual(stable_artifact((Path(tmp) / name).read_bytes()),
                                     stable_artifact((root / 'docs' / name).read_bytes()))

    def test_checked_in_study_artifacts_match_example_generator(self):
        root = Path(__file__).resolve().parents[1]
        script = root / 'examples' / 'build_study.py'
        with tempfile.TemporaryDirectory() as tmp:
            run = subprocess.run([sys.executable, str(script), '--out', tmp],
                                 text=True, capture_output=True, timeout=45)
            self.assertEqual(run.returncode, 0, run.stderr)
            for name in ('index.html', 'report.json'):
                with self.subTest(artifact=name):
                    self.assertEqual(stable_artifact((Path(tmp) / name).read_bytes()),
                                     stable_artifact((root / 'docs' / 'study' / name).read_bytes()))


if __name__ == '__main__':
    unittest.main()
