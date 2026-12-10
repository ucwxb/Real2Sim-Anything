from pathlib import Path
import tempfile
import unittest

from r2s_newton.compiler import closure
from r2s_newton.contract import Blocked

try:
    from pxr import Sdf
except ImportError:
    Sdf = None


@unittest.skipIf(Sdf is None, "Run in the pinned Newton OpenUSD environment")
class UsdClosureTests(unittest.TestCase):
    def test_only_unselected_variant_dependency_can_be_unresolved(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scene = root / "scene.usda"
            template = """#usda 1.0
def Xform "Robot" (
    variants = { string Gripper = "%s" }
    prepend variantSets = "Gripper"
) {
    variantSet "Gripper" = {
        "Default" {}
        "Optional" (
            prepend references = @./variant.usda@
        ) {}
    }
}
"""
            (root / "variant.usda").write_text("""#usda 1.0
(
    defaultPrim = "Asset"
)
def Xform "Asset" {
    asset shader = @./missing.mdl@
}
""")
            scene.write_text(template % "Default")
            unresolved = []
            self.assertEqual(closure(scene, root, inactive_variant_unresolved=unresolved),
                             ["scene.usda", "variant.usda"])
            self.assertEqual(unresolved, ["missing.mdl"])
            scene.write_text(template % "Optional")
            with self.assertRaisesRegex(Blocked, "missing.mdl"):
                closure(scene, root, inactive_variant_unresolved=[])
