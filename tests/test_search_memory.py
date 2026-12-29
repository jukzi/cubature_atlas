"""RAM budgets scale to the machine, including Windows and Linux containers."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import search_memory as memory


class SearchMemoryTests(unittest.TestCase):
    def test_dynamic_half_available_ram(self):
        with patch.object(memory, "available_ram_bytes", side_effect=[16*2**30, 2*2**30]):
            self.assertEqual(memory.workspace_budget_bytes(), 8*2**30)
            self.assertEqual(memory.workspace_budget_bytes(), 2**30)

    def test_no_fixed_element_cap(self):
        with patch.object(memory, "available_ram_bytes", return_value=16*2**30):
            budget = memory.dense_element_budget(copies=4)
            self.assertEqual(budget, 268435456)
            self.assertGreater(budget, 175032900)  # tetrahedron degree 119
            self.assertGreater(memory.dense_element_budget(), 151499920)  # ball degree 121
            self.assertEqual(memory.dense_element_budget(1000), 1000)
            self.assertEqual(memory.dense_element_budget(10**12, copies=4), budget)

    def test_container_limit_and_unlimited(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"memory.max").write_text("8589934592")
            (root/"memory.current").write_text("2147483648")
            self.assertEqual(memory.cgroup_available_bytes(root), 6*2**30)
            (root/"memory.max").write_text("max")
            self.assertIsNone(memory.cgroup_available_bytes(root))

    def test_windows_available_physical_ram(self):
        class Kernel:
            @staticmethod
            def GlobalMemoryStatusEx(pointer):
                status = pointer._obj
                self.assertEqual(status.length, 64)
                status.avail_phys = 12*2**30
                return 1
        from types import SimpleNamespace
        with patch.object(memory.ctypes, "windll", SimpleNamespace(kernel32=Kernel()), create=True), \
             patch.object(memory.sys, "platform", "win32"):
            self.assertEqual(memory.available_ram_bytes(), 12*2**30)
            self.assertEqual(memory.workspace_budget_bytes(), 6*2**30)

    def test_unknown_platform_has_no_artificial_ceiling(self):
        with patch.object(memory, "available_ram_bytes", return_value=None):
            self.assertGreater(memory.dense_element_budget(copies=4), 10**12)


if __name__ == "__main__":
    unittest.main()
