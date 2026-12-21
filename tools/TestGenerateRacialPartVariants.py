"""Racial part refits must pick the native palette donor and tolerate later tint rebinding."""
import hashlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import GenerateRacialPartVariants as variants
import GenerateTintMapAssets as tint


class FakeResources:
    def __init__(self, models):
        self.models = set(models)

    def exists(self, model):
        return model in self.models


class DonorTests(unittest.TestCase):
    def test_human_of_the_same_gender_donates_first(self):
        resources = FakeResources({'pfh0_robe022', 'pmh0_robe022', 'pmd0_robe022'})
        self.assertEqual(variants.donor_for('pfd0_robe022', resources), 'pfh0_robe022')

    def test_male_human_then_other_gender_of_the_same_body(self):
        self.assertEqual(variants.donor_for('pfe0_chest263', FakeResources({'pmh0_chest263'})), 'pmh0_chest263')
        self.assertEqual(variants.donor_for('pmo0_belt200', FakeResources({'pfo0_belt200'})), 'pfo0_belt200')

    def test_droids_only_take_the_other_droid_gender(self):
        resources = FakeResources({'pfh0_pelvis020', 'pmh0_pelvis020', 'pmz0_pelvis020'})
        self.assertEqual(variants.donor_for('pfz0_pelvis020', resources), 'pmz0_pelvis020')
        self.assertIsNone(variants.donor_for('pfz0_pelvis020', FakeResources({'pfh0_pelvis020'})))

    def test_cloak_refits_install_beside_the_cloak_parts(self):
        self.assertEqual(variants.output_path('pmd0_cloak_100').parent.name, 'sw_pt_cloak')


class CheckTests(unittest.TestCase):
    def test_check_rejects_apply_only_filter(self):
        for target in ('pfd0_chest096', 'pfd0_belt096'):
            with (
                self.subTest(target=target),
                patch('sys.argv', ['variants', '--check', '--only', target]),
                patch('sys.stderr', new_callable=io.StringIO) as stderr,
            ):
                with self.assertRaises(SystemExit) as error:
                    variants.main()
                self.assertEqual(error.exception.code, 2)
                self.assertIn('--only requires --apply', stderr.getvalue())

    def test_authored_fit_and_donor_must_match_before_regeneration(self):
        target, donor = 'pmd0_chest096', 'pmh0_chest096'
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            path = folder / f'{target}.mdl'
            path.write_bytes(b'hand fitted')
            donor_path = folder / f'{donor}.mdl'
            donor_path.write_bytes(b'original donor')
            resources = variants.Resources.__new__(variants.Resources)
            resources.active = {target: path, donor: donor_path}
            resources.stock = {}
            resources.cache = {}
            record = {'donor': donor, 'donorSha256': hashlib.sha256(donor_path.read_bytes()).hexdigest(),
                      'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
            manifest = {'targets': [], 'outputs': {}, 'authored': {target: record}}
            with patch.object(variants, 'output_path', return_value=path):
                variants.check_authored(manifest, resources)
                donor_path.write_bytes(b'modified donor')
                resources.cache.clear()
                with self.assertRaisesRegex(ValueError, 'authored donor changed'):
                    variants.check_authored(manifest, resources)
                path.write_bytes(b'generic refit')
                with self.assertRaisesRegex(ValueError, 'authored model changed'):
                    variants.check_authored(manifest, resources)
                manifest['targets'].append(target)
                with self.assertRaisesRegex(ValueError, 'listed for regeneration'):
                    variants.check_authored(manifest, resources)

    def test_only_material_names_may_differ_from_the_refit(self):
        path = tint.find_active_models()['pmh0_shinr198']
        data = path.read_bytes()
        fields = tint.read_binary_model_material_fields(path, data)
        self.assertTrue(fields)
        offset = fields[0][2]
        rebound = bytearray(data)
        rebound[offset:offset + 64] = b'pmh0_s_rs_699f51'.ljust(64, b'\0')
        self.assertEqual(variants.without_materials(path, bytes(rebound)), variants.without_materials(path, data))
        moved = bytearray(data)
        moved[-1] ^= 0xFF
        self.assertNotEqual(variants.without_materials(path, bytes(moved)), variants.without_materials(path, data))


if __name__ == '__main__':
    unittest.main()
