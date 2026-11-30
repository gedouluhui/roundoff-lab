import ast
from pathlib import Path
import re
import unittest


class WorkflowTests(unittest.TestCase):
    def test_push_runs_for_all_branches_and_version_tags(self):
        workflow = (Path(__file__).resolve().parents[1] / '.github' / 'workflows' / 'ci.yml').read_text()
        push = re.search(r'(?ms)^  push:\n(.*?)(?=^  [A-Za-z_]|\Z)', workflow)
        self.assertIsNotNone(push, 'missing push trigger')

        def filters(name):
            match = re.search(rf'(?ms)^    {name}:\n((?:      - [^\n]+\n?)+)', push.group(1))
            self.assertIsNotNone(match, f'missing push {name} filter')
            return [ast.literal_eval(line.strip()[2:].strip()) for line in match.group(1).splitlines()]

        self.assertEqual(filters('branches'), ['**'])
        self.assertEqual(filters('tags'), ['v*'])


if __name__ == '__main__':
    unittest.main()
