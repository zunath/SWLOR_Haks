"""Creature shadow meshes must be closed and model skeletons well formed.

Shadow-only trimeshes (swshadeNN) feed the client's stencil shadow volumes,
which assume every edge is shared by exactly two faces.

Every orientation key must be a unit quaternion. For emitters with a
deadspace setting, the client's particle code (Particle::randomDirection)
turns each new particle until its direction is close enough to a view
direction. A non-unit orientation on the node an effect is attached to
scales that direction below the target, so the loop never ends and every
client that sees the effect freezes. The Jungle Bug (c_wasp) froze its
observers that way when Force Burst's kinetic impact played on it.
Creature, vehicle and placeable models are checked; the Lief fog placeables
(zlc_a40 to zlc_a42) shipped the same defect on their smoke emitter.
"""
from collections import Counter
import math
from pathlib import Path
import struct
import unittest

import CompileModels as mdl

HAKS = Path(__file__).resolve().parents[1]
CREATURES = HAKS / 'sw_cr_creature'
CREATURE_FOLDERS = (CREATURES, HAKS / 'sw_cr_vehicle')
PLACEABLE_FOLDERS = tuple(HAKS / name for name in ('sw_plc', 'sw_plc_cep', 'sw_plc_mdrn', 'sw_plc_swtor'))
JUNGLE_BUG = CREATURES / 'c_wasp.mdl'
FOG_PLACEABLE = HAKS / 'sw_plc_cep' / 'zlc_a40.mdl'


def shadow_models():
    return sorted(path for path in CREATURES.glob('*.mdl') if b'swshade' in path.read_bytes())


def orientation_keys(data):
    """Yield (node name, quaternion) for every orientation key of a compiled model, geometry and animations."""
    uint = lambda offset: struct.unpack_from('<I', data, offset)[0]

    def nodes(pointer):
        node = 12 + pointer
        yield node
        children, count = uint(node + 72), uint(node + 76)
        for index in range(count):
            yield from nodes(uint(12 + children + index * 4))

    roots = [uint(84)]
    animations, count = uint(132), uint(136)
    roots += [uint(12 + uint(12 + animations + index * 4) + 72) for index in range(count)]
    for root in roots:
        for node in nodes(root):
            name = data[node + 32:node + 64].split(b'\0', 1)[0].decode('ascii', 'replace')
            keys, count, values = uint(node + 84), uint(node + 88), uint(node + 96)
            for index in range(count):
                kind, rows, _, start, columns = struct.unpack_from('<IHHHB', data, 12 + keys + index * 12)
                if kind != 20:
                    continue
                for row in range(rows):
                    yield name, struct.unpack_from('<4f', data, 12 + values + (start + row * columns) * 4)


def compiled_models(folders):
    for folder in folders:
        for path in sorted(folder.glob('*.mdl')):
            data = path.read_bytes()
            if data[:4] == b'\0\0\0\0':
                yield path, data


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

    def test_creature_orientations_are_unit_quaternions(self):
        self.assert_unit_orientations(CREATURE_FOLDERS, JUNGLE_BUG)

    def test_placeable_orientations_are_unit_quaternions(self):
        self.assert_unit_orientations(PLACEABLE_FOLDERS, FOG_PLACEABLE)

    def assert_unit_orientations(self, folders, expected_model):
        models = list(compiled_models(folders))
        self.assertIn(expected_model, [path for path, _ in models])
        bad = []
        for path, data in models:
            for name, quaternion in orientation_keys(data):
                length = math.sqrt(sum(value * value for value in quaternion))
                if not math.isfinite(length) or abs(length - 1.0) > 1e-3:
                    bad.append(f'{path.parent.name}/{path.name} {name} |q|={length:.4f}')
                    break
        self.assertEqual([], bad)

if __name__ == '__main__':
    unittest.main()
