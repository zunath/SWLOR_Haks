"""Right-side armor parts listed here must be world-space mirrors of their left twins.

Elf-size female thighs 53 and 63 sat 6-16 cm low on the right, and the elf-size and
large-size female right bicep 7 were 13% shorter and 40% longer than the left, because
each right file had its own node scale and rotation from its first import. Every body
listed here must draw its right part as the left part reflected across the body's
centre plane, with the side's own tint material.
"""
from pathlib import Path
import struct
import unittest

import numpy as np

import GenerateTintMapAssets as tint

ROOT = Path(__file__).resolve().parents[1]
BODIES = ("pfh0", "pfd0", "pfe0", "pfo0", "pmh0", "pmd0", "pme0", "pmo0")
PARTS = (("sw_pt_lbicep", "sw_pt_rbicep", "bicepl", "bicepr", "007"),
         ("sw_pt_lthigh", "sw_pt_rthigh", "legl", "legr", "053"),
         ("sw_pt_lthigh", "sw_pt_rthigh", "legl", "legr", "063"))
TOLERANCE = 0.001  # metres
MESH_FLAG = 0x20
POSITION, ORIENTATION, SCALE = 8, 20, 36


def find_model(folder: str, resref: str) -> Path:
    for path in (ROOT / folder).glob("*.mdl"):
        if path.stem.lower() == resref:
            return path
    raise FileNotFoundError(f"{folder}/{resref}.mdl")


def rotation(quaternion):
    x, y, z, w = quaternion
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def world_vertices(data: bytes) -> np.ndarray:
    """Rendered trimesh vertices of a compiled model in model space (position, rotation and scale)."""
    if data[:4] != bytes(4):
        raise ValueError("ASCII model; compile it with CompileModels.py first")
    uint = lambda offset: struct.unpack_from("<I", data, offset)[0]
    raw = 12 + uint(4)
    found = []

    def transform(node):
        keys, count, values = uint(node + 84), uint(node + 88), uint(node + 96)
        position, quaternion, scale = np.zeros(3), (0.0, 0.0, 0.0, 1.0), 1.0
        for index in range(count):
            kind, _, _, start, columns = struct.unpack_from("<IHHHB", data, 12 + keys + index * 12)
            if kind == POSITION and columns >= 3:
                position = np.array(struct.unpack_from("<3f", data, 12 + values + start * 4))
            elif kind == ORIENTATION and columns == 4:
                quaternion = struct.unpack_from("<4f", data, 12 + values + start * 4)
            elif kind == SCALE and columns >= 1:
                scale = struct.unpack_from("<f", data, 12 + values + start * 4)[0]
        return position, rotation(quaternion), scale

    def walk(pointer, chain):
        node = 12 + pointer
        chain = [transform(node)] + chain
        flags = uint(node + 108)
        if flags & MESH_FLAG:
            mesh = node + 112 + (92 if flags & 2 else 0) + (216 if flags & 4 else 0) + (68 if flags & 16 else 0)
            count = struct.unpack_from("<H", data, mesh + 448)[0]
            stride, vertex_pointer = uint(mesh + 440), uint(mesh + 444)
            if uint(mesh + 108) and vertex_pointer != 0xFFFFFFFF and count:
                vertices = np.array([struct.unpack_from("<3f", data, raw + vertex_pointer + index * (stride or 12))
                                     for index in range(count)])
                for position, matrix, scale in chain:
                    vertices = (scale * vertices) @ matrix.T + position
                found.append(vertices)
        children, count = uint(node + 72), uint(node + 76)
        for index in range(count):
            walk(uint(12 + children + index * 4), chain)

    walk(uint(84), [])
    return np.concatenate(found)


def materials(path: Path) -> set[str]:
    return {material.lower() for _, _, _, material in tint.read_binary_model_material_fields(path, path.read_bytes())
            if material}


def furthest_miss(points: np.ndarray, targets: np.ndarray) -> float:
    return float(np.sqrt(((points[:, None, :] - targets[None, :, :]) ** 2).sum(axis=2).min(axis=1)).max())


class ArmorPartSideMirrorTests(unittest.TestCase):
    def test_right_parts_mirror_left_parts(self):
        for body in BODIES:
            for left_folder, right_folder, left_part, right_part, number in PARTS:
                left_path = find_model(left_folder, f"{body}_{left_part}{number}")
                right_path = find_model(right_folder, f"{body}_{right_part}{number}")
                with self.subTest(model=right_path.stem.lower()):
                    mirrored = world_vertices(left_path.read_bytes()) * (-1.0, 1.0, 1.0)
                    right = world_vertices(right_path.read_bytes())
                    self.assertLess(furthest_miss(right, mirrored), TOLERANCE)
                    self.assertLess(furthest_miss(mirrored, right), TOLERANCE)
                    expected = {name.replace(left_part, right_part) for name in materials(left_path)}
                    self.assertEqual(expected, materials(right_path))


if __name__ == "__main__":
    unittest.main()
