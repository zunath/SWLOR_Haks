"""Guards the female shoulder 140/141 neck and face clearance (ShoulderClearance.py)."""
from __future__ import annotations

import hashlib
import json
import unittest

import numpy as np

import ShoulderClearance as recipe

MANIFEST = json.loads(recipe.MANIFEST.read_text())


class ShoulderClearanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sources = {name: recipe.pinned(entry) for name, entry in MANIFEST['models'].items()}
        cls.installed = {name: (recipe.ROOT / entry['path']).read_bytes() for name, entry in MANIFEST['models'].items()}

    def test_installed_models_reproduce_the_recipe(self):
        generated = recipe.generate(MANIFEST)
        for name, entry in MANIFEST['models'].items():
            with self.subTest(name=name):
                self.assertEqual(hashlib.sha256(generated[name]).hexdigest(), entry['sha256'])
                self.assertEqual(self.installed[name], generated[name])

    def test_every_playable_female_body_and_side_is_covered(self):
        expected = {f'pf{body}0_sho{side}{number}' for body in 'hedo' for side in 'lr' for number in ('140', '141')}
        self.assertEqual(set(MANIFEST['models']), expected)

    def test_only_positions_face_planes_and_bounds_change(self):
        for name, source in self.sources.items():
            with self.subTest(name=name):
                result = self.installed[name]
                self.assertEqual(len(result), len(source))
                allowed = np.zeros(len(source), bool)
                allowed[148:176] = True  # model bounding box and radius
                for _, mesh in recipe.meshes(source):
                    for vertex in range(len(mesh['verts'])):
                        start = mesh['base'] + vertex * mesh['stride']
                        allowed[start:start + 12] = True
                    for face in range(len(mesh['face_vertices'])):
                        allowed[mesh['faces'] + face * 32 + 12:mesh['faces'] + face * 32 + 16] = True
                    allowed[mesh['mesh'] + 20:mesh['mesh'] + 60] = True  # mesh box, radius, centre
                changed = np.frombuffer(source, np.uint8) != np.frombuffer(result, np.uint8)
                self.assertFalse(np.any(changed & ~allowed), 'weights, UVs, normals or materials changed')

    def test_pads_shrink_ten_percent_and_move_outward(self):
        parameters = MANIFEST['parameters']
        for name, source in self.sources.items():
            body, side, _ = recipe.NAME.fullmatch(name).groups()
            outward = (-1 if side == 'l' else 1) * parameters['outward'] * recipe.BODY_SCALES[body][0]
            for (node, before), (_, after) in zip(recipe.meshes(source), recipe.meshes(self.installed[name])):
                with self.subTest(name=name, node=node):
                    expected = before['verts'] * parameters['scale'] + (outward, 0, 0)
                    self.assertLess(np.abs(after['verts'] - expected).max(), 1e-6)
                    # The inner edge, which reached across the neck, now sits farther from the centre plane.
                    inner = (lambda v: v[:, 0].max()) if side == 'l' else (lambda v: -v[:, 0].min())
                    self.assertLess(inner(after['verts']), inner(before['verts']) - 0.025 * recipe.BODY_SCALES[body][0])

    def test_face_planes_and_bounds_follow_the_stored_positions(self):
        for name, result in self.installed.items():
            for node, mesh in recipe.meshes(result):
                with self.subTest(name=name, node=node):
                    points = mesh['verts']
                    planes = np.frombuffer(result, '<f4', len(mesh['face_vertices']) * 8, mesh['faces']).reshape(-1, 8)
                    corners = points[np.array(mesh['face_vertices'])]
                    distances = np.einsum('fj,fkj->fk', planes[:, :3], corners) + planes[:, 3:4]
                    self.assertLess(np.abs(distances).max(), 1e-5)
                    box = np.frombuffer(result, '<f4', 6, mesh['mesh'] + 20)
                    np.testing.assert_allclose(box, np.r_[points.min(0), points.max(0)], atol=1e-6)

    def test_other_bodies_keep_the_human_proportions(self):
        for name, result in self.installed.items():
            body, side, number = recipe.NAME.fullmatch(name).groups()
            if body != 'h':
                with self.subTest(name=name):
                    recipe.check_body_scale(name, result, self.installed[f'pfh0_sho{side}{number}'])


if __name__ == '__main__':
    unittest.main()
