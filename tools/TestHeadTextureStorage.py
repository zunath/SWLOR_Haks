"""Guard category bindings when BC4 stores a uniform-category head shade map."""
import copy
import hashlib
import json
from pathlib import Path
import struct
import unittest

import HeadTintAssets as head


class HeadTextureStorageTests(unittest.TestCase):
    def setUp(self):
        self.manifest = {
            'textures': {'sw_tint2/hair.dds': {'role': 'tint', 'codec': 'BC4', 'constantLayer': 1}},
            'materials': {'hair': {'shader': 'fs_head_hair', 'declarations': ['texture7 hair'],
                                   'parameters': {'constantTintLayer': 1}}}}

    def test_a_single_channel_map_requires_a_valid_category_and_matching_material(self):
        self.assertEqual([], head.constant_layer_errors(self.manifest))
        for layer in (None, -1, 10, 1.5, True):
            invalid = copy.deepcopy(self.manifest)
            invalid['textures']['sw_tint2/hair.dds']['constantLayer'] = layer
            self.assertTrue(head.constant_layer_errors(invalid), layer)
        self.manifest['materials']['hair']['parameters'] = {}
        self.assertTrue(head.constant_layer_errors(self.manifest))

    def test_a_previous_material_cannot_leak_its_category_into_a_bc5_map(self):
        self.manifest['textures']['sw_tint2/hair.dds'] = {'role': 'tint', 'codec': 'BC5'}
        self.assertTrue(head.constant_layer_errors(self.manifest))
        self.manifest['materials']['hair']['parameters'] = {}
        self.assertEqual([], head.constant_layer_errors(self.manifest))

    def test_native_equipment_shader_cannot_consume_a_constant_category_head_map(self):
        self.manifest['materials']['hair']['shader'] = 'fs_plt_tinter'
        self.assertTrue(head.constant_layer_errors(self.manifest))

    def test_only_316_can_opt_into_768_dimensions(self):
        self.manifest['catalogRows'] = [['pfh0_head316', 'hair', '1']]
        texture = self.manifest['textures']['sw_tint2/hair.dds']
        texture.update(size=[768, 768], dimensionException='pfh0_head316')
        self.assertEqual([], head.texture_dimension_errors(self.manifest))
        self.manifest['catalogRows'].append(['pfh0_head317', 'hair', '1'])
        self.assertTrue(head.texture_dimension_errors(self.manifest))
        self.manifest['catalogRows'].pop()
        texture['size'] = [384, 384]
        self.assertTrue(head.texture_dimension_errors(self.manifest))

    def test_unresized_conversion_blocks_and_selected_resolution_derivatives(self):
        recipe = json.loads(Path(__file__).with_suffix('.json').with_name('HeadTextureStorage.json').read_text())
        for row in recipe['maps']:
            with self.subTest(texture=row['source']):
                data = (head.ROOT / row['source']).read_bytes()
                self.assertEqual(b'ATI1', data[84:88])
                derivative = row.get('resolutionDerivative')
                if derivative:
                    self.assertEqual(derivative['sha256'], hashlib.sha256(data).hexdigest())
                    height, width = struct.unpack_from('<II', data, 12)
                    self.assertEqual(derivative['size'], [width, height])
                    self.assertEqual(derivative['mipLevels'], struct.unpack_from('<I', data, 28)[0])
                    continue
                self.assertEqual(row['candidateSha256'], hashlib.sha256(data).hexdigest())
                height, width = struct.unpack_from('<II', data, 12)
                self.assertEqual(row['dimensions'], [width, height])
                self.assertEqual(row['mipLevels'], struct.unpack_from('<I', data, 28)[0])
                offset = 128
                for level in row['levels']:
                    length = max((width+3)//4, 1) * max((height+3)//4, 1) * 8
                    self.assertEqual(level['redBlocksSha256'],
                                     hashlib.sha256(data[offset:offset+length]).hexdigest())
                    offset += length
                    width, height = max(width//2, 1), max(height//2, 1)
                self.assertEqual(len(data), offset)


if __name__ == '__main__':
    unittest.main()
