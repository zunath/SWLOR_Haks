"""The replay registry must contain exactly the authored reduced heads."""
import json
from pathlib import Path
import tempfile
import unittest

import HeadLodAssets as heads


class HeadLodRegistryTests(unittest.TestCase):
    def test_redirect_only_root_does_not_require_an_authored_registry(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.assertEqual([], heads.registry_errors(root))
            self.assertEqual([], heads.check(root))
            (root / 'sw_2da').mkdir()
            registry = root / 'sw_2da/headloddefs.2da'
            registry.write_text('2DA V2.0\n\nMODEL\n0 pfh0_head316\n')
            self.assertTrue(heads.registry_errors(root))

    def test_runtime_catalog_is_exact_and_generated_in_stable_order(self):
        self.assertEqual([], heads.registry_errors())
        rows = (heads.ROOT / 'sw_2da/headloddefs.2da').read_text().splitlines()[3:]
        self.assertEqual(sorted(heads.catalog()), [row.split()[1] for row in rows])
        self.assertEqual(list(range(len(rows))), [int(row.split()[0]) for row in rows])

    def test_missing_head_or_ordinary_redirect_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'tools').mkdir()
            (root / 'sw_2da').mkdir()
            (root / heads.MANIFEST).write_text(json.dumps({
                'version': 1, 'heads': {'pfh0_head316': {}, 'pmh0_head335': {}}}))
            path = root / 'sw_2da/headloddefs.2da'
            self.assertTrue(heads.registry_errors(root))
            path.write_text(heads.registry_source(root))
            self.assertEqual([], heads.registry_errors(root))
            path.write_text('2DA V2.0\n\nMODEL\n0 pfh0_head316\n')
            self.assertTrue(heads.registry_errors(root))
            path.write_text(heads.registry_source(root) + '2 pmh0_head015\n')
            self.assertTrue(heads.registry_errors(root))


if __name__ == '__main__':
    unittest.main()
