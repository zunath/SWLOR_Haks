"""Declared head masks may be base-only; ambiguous and ordinary masks may not."""
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import HeadTintAssets as head
import TestTintShaderMaterials as shader


class HeadTintDrawLayoutTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        (self.root / 'sw_tint2').mkdir()
        self.path = self.root / 'sw_tint2/cx_control.dds'
        self.header = bytearray(128)
        self.header[:4] = b'DDS '
        struct.pack_into('<6I', self.header, 8, 0x20000, 4, 4, 16, 0, 1)
        self.header[84:88] = b'ATI2'
        self.path.write_bytes(self.header + bytes(16))
        self.path.with_suffix('.txi').write_text('mipmap 0\n')
        self.entry = {'role': 'tint', 'codec': 'BC5', 'size': [4, 4], 'mipLevels': 1}

    def registered(self):
        return patch.object(head, 'catalog', return_value={
            'textures': {'sw_tint2/cx_control.dds': self.entry}})

    def test_registered_explicit_base_level_is_accepted(self):
        with self.registered():
            self.assertEqual((4, 4, 16, 1), shader.material_tint_dds_layout(self.path, self.root))

    def test_filename_does_not_exempt_an_unregistered_mask(self):
        with patch.object(head, 'catalog', return_value={'textures': {}}):
            with self.assertRaisesRegex(AssertionError, 'full chain'):
                shader.material_tint_dds_layout(self.path, self.root)

    def test_zero_count_missing_directive_and_truncation_stay_unsafe(self):
        original = self.path.read_bytes()
        ambiguous = bytearray(original)
        struct.pack_into('<I', ambiguous, 28, 0)
        with self.registered():
            for data in (ambiguous, original[:-1]):
                self.path.write_bytes(data)
                with self.assertRaises(AssertionError):
                    shader.material_tint_dds_layout(self.path, self.root)
            self.path.write_bytes(original)
            self.path.with_suffix('.txi').write_text('mipmap 1\n')
            with self.assertRaises(AssertionError):
                shader.material_tint_dds_layout(self.path, self.root)
