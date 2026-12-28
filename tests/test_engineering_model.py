import ast
import math
import unittest
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / "src" / "smart_aircraft.py"


def load_isa_density():
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_isa_air_density")
    module = ast.Module(body=[node], type_ignores=[])
    namespace = {"clamp": lambda value, low, high: max(low, min(high, value))}
    exec(compile(module, str(SOURCE), "exec"), namespace)
    return namespace["_isa_air_density"]


class EngineeringModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.density = load_isa_density()

    def test_sea_level_density_near_isa_reference(self):
        self.assertAlmostEqual(self.density(0), 1.225, delta=0.01)

    def test_density_decreases_with_altitude(self):
        self.assertGreater(self.density(0), self.density(5000))
        self.assertGreater(self.density(5000), self.density(10000))

    def test_density_is_bounded_below_zero_altitude(self):
        self.assertAlmostEqual(self.density(-500), self.density(0), places=12)

    def test_density_is_bounded_above_troposphere(self):
        self.assertAlmostEqual(self.density(15000), self.density(11000), places=12)


    def test_input_declares_throttle_global_for_waypoint_start(self):
        tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "input")
        globals_declared = {name for stmt in node.body if isinstance(stmt, ast.Global) for name in stmt.names}
        self.assertIn("throttle", globals_declared)

    def test_density_is_finite_and_positive(self):
        for altitude in (0, 1000, 5000, 11000):
            value = self.density(altitude)
            self.assertTrue(math.isfinite(value))
            self.assertGreater(value, 0)


if __name__ == "__main__":
    unittest.main()
