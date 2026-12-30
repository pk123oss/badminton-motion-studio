import ast
import unittest

from deploy.package import REQUIRED, ROOT


class DeploymentTests(unittest.TestCase):
    def test_server_dependencies_are_bundled(self):
        for name in REQUIRED:
            if not name.endswith(".py") or "/" in name:
                continue
            tree = ast.parse((ROOT / name).read_text(encoding="utf-8-sig"))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    modules = [node.module] if node.module else []
                elif isinstance(node, ast.Import):
                    modules = [item.name for item in node.names]
                else:
                    continue
                for module in modules:
                    source = module.split(".")[0] + ".py"
                    if (ROOT / source).is_file():
                        self.assertIn(source, REQUIRED, f"{name} imports {source}")
