"""Creature shadow meshes must be closed and the Jungle Bug skeleton well formed.

Shadow-only trimeshes (swshadeNN) feed the client's stencil shadow volumes,
which assume every edge is shared by exactly two faces. The Jungle Bug model
(c_wasp) shipped two open shadow hulls, near-zero-area sliver faces and
non-unit rest orientations on every dummy, and observers crashed while
fighting it.
"""
from collections import Counter
import math
from pathlib import Path
import unittest

import CompileModels as mdl

CREATURES = Path(__file__).resolve().parents[1] / 'sw_cr_creature'
JUNGLE_BUG = CREATURES / 'c_wasp.mdl'


def shadow_models():
    return sorted(path for path in CREATURES.glob('*.mdl') if b'swshade' in path.read_bytes())


def open_edges(faces):
    edges = Counter()
    for face in faces:
        a, b, c = face[:3]
        for edge in ((a, b), (b, c), (c, a)):
            edges[tuple(sorted(edge))] += 1
    return sorted(edge for edge, count in edges.items() if count != 2)


def relative_area(verts, face):
    a, b, c = (verts[index] for index in face[:3])
    u = [b[i] - a[i] for i in range(3)]
    v = [c[i] - a[i] for i in range(3)]
    cross = (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])
    extent = max(max(p[i] for p in verts) - min(p[i] for p in verts) for i in range(3))
    return math.sqrt(sum(x * x for x in cross)) / 2 / extent ** 2


class CreatureShadowMeshTests(unittest.TestCase):
    def test_shadow_meshes_are_closed(self):
        models = shadow_models()
        self.assertIn(JUNGLE_BUG, models)
        for path in models:
            for name, _, mesh in mdl.binary_nodes(path.read_bytes()):
                if not name.lower().startswith('swshade') or not mesh:
                    continue
                with self.subTest(model=path.name, node=name):
                    self.assertEqual([], open_edges(mesh['faces']))

    def test_jungle_bug_shadow_faces_have_area(self):
        for name, _, mesh in mdl.binary_nodes(JUNGLE_BUG.read_bytes()):
            if not name.lower().startswith('swshade') or not mesh:
                continue
            with self.subTest(node=name):
                smallest = min(relative_area(mesh['verts'], face) for face in mesh['faces'])
                self.assertGreater(smallest, 1e-7)

    def test_jungle_bug_orientations_are_unit_quaternions(self):
        for name, rotations, _ in mdl.binary_nodes(JUNGLE_BUG.read_bytes()):
            for _, quaternion in rotations:
                with self.subTest(node=name):
                    length = math.sqrt(sum(value * value for value in quaternion))
                    self.assertAlmostEqual(1.0, length, places=3)


if __name__ == '__main__':
    unittest.main()
