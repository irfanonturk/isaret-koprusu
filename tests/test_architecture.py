"""Keep dependency direction enforceable as the product grows."""

import ast
import unittest

from isaret_koprusu.config import AppPaths


class ArchitectureTests(unittest.TestCase):
    def test_core_does_not_import_devices_models_or_ui(self):
        package = AppPaths.default().root / "src/isaret_koprusu"
        forbidden = (
            "infrastructure",
            "presentation",
            "tensorflow",
            "mediapipe",
            "cv2",
            "tkinter",
            "PIL",
        )
        for layer in ("domain", "application"):
            for source in (package / layer).glob("*.py"):
                tree = ast.parse(source.read_text(encoding="utf-8"))
                for node in ast.walk(tree):
                    names = []
                    if isinstance(node, ast.Import):
                        names = [alias.name for alias in node.names]
                    elif isinstance(node, ast.ImportFrom):
                        names = [node.module or ""]
                    for name in names:
                        self.assertFalse(
                            any(part in name.split(".") for part in forbidden),
                            f"{source.name}: {name}",
                        )

    def test_paths_are_independent_of_current_working_directory(self):
        root = AppPaths.default().root
        self.assertTrue(root.is_absolute())
        self.assertTrue((root / "pyproject.toml").is_file())
        self.assertEqual(AppPaths(root).classifier, root / "models/classifier")


if __name__ == "__main__":
    unittest.main()
