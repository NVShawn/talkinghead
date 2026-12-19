import tempfile
import unittest
from pathlib import Path

from serve import version_demo_modules


class DemoVersionTests(unittest.TestCase):
    def build(self, root, dependency='export const x=1;'):
        files = {
            'web/text.html': '<meta charset="utf-8"><script type="module">import "./engine.js"</script>',
            'bench/test.html': '<meta charset="utf-8"><script type="module">import "../web/engine.js"</script>',
            'web/engine.js': "import {x} from './support.js';import('./support.js');new Worker(new URL('./worker.js',import.meta.url));",
            'web/worker.js': "import './support.js';fetch('./weights.onnx');",
            'web/support.js': dependency,
        }
        paths = []
        for name, data in files.items():
            p = root / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(data)
            paths.append(p)
        return version_demo_modules(root, paths)

    def test_consistent_entrypoints_workers_and_dependencies(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build = self.build(root)
            self.assertIn(f'./engine.{build}.js', (root/'web/text.html').read_text())
            self.assertIn(f'../web/engine.{build}.js', (root/'bench/test.html').read_text())
            engine = (root/f'web/engine.{build}.js').read_text()
            self.assertEqual(engine.count(f'./support.{build}.js'), 2)
            self.assertIn(f'./worker.{build}.js', engine)
            self.assertIn('weights.onnx', (root/f'web/worker.{build}.js').read_text())
            self.assertIn(f'./engine.{build}.js', (root/'web/engine.js').read_text())
            self.assertEqual(build, self.build(root))
            self.assertNotEqual(build, self.build(root, 'export const x=2;'))


if __name__ == '__main__':
    unittest.main()
