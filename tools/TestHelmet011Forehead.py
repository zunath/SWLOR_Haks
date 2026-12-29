#!/usr/bin/env python3
"""Helmet 11's forehead plate must take one dye: its mask once carried a wedge of Metal 1 above the visor."""

from pathlib import Path
import hashlib
import unittest

import numpy as np

import CoplanarFaces as models
import GenerateTintMapAssets as g

ROOT = Path(__file__).resolve().parents[1]
METAL_1, LEATHER_2 = 2, 7
# Model-space points on the forehead plate, right above the visor on each side of the middle.
BROW_POINTS = ((-0.023, 0.141, 0.086), (0.023, 0.141, 0.086))
SAMPLES = 24
# Shade blocks of the mask as shipped before the dye-area repair, all ten mip levels. The shaders blend to the
# smaller levels at a distance, so a mask rebuilt from the artwork would shade the whole helmet differently there.
SHADE_BLOCKS_SHA256 = "dc00e72d7fca4d7d8b70e40fad8aa1fe103927c7a115eafd6bbe519ad17a476a"
MIP_LEVELS, DDS_HEADER, BC5_BLOCK = 10, 128, 16


def layers_by_plate():
    """Yield (vertices, faces, sampled layer ids per face) for every connected plate of helmet 11."""
    entry = g.load_source_manifest()["helm_011"]
    layer = g.decode_dds_layers(ROOT / entry["output"], entry["width"], entry["height"])
    steps = (np.arange(SAMPLES) + 0.5) / SAMPLES
    first, second = (axis.ravel() for axis in np.meshgrid(steps, steps))
    first, second = first[first + second < 1], second[first + second < 1]
    for mesh in models.read_meshes(ROOT / "sw_pt_helm" / "helm_011.mdl"):
        faces = np.array(mesh.faces)
        plate = np.arange(len(mesh.vertices))
        while True:  # Each vertex takes the lowest label among the faces it belongs to.
            lowest = plate[faces].min(axis=1)
            merged = plate.copy()
            np.minimum.at(merged, faces, lowest[:, None])
            if np.array_equal(merged, plate):
                break
            plate = merged
        for label in np.unique(plate[faces[:, 0]]):
            selected = faces[plate[faces[:, 0]] == label]
            a, b, c = (mesh.uvs[selected[:, corner]][:, None] for corner in range(3))
            uv = np.mod(a + first[None, :, None] * (b - a) + second[None, :, None] * (c - a), 1)
            x = (uv[..., 0] * entry["width"]).astype(int)
            y = (uv[..., 1] * entry["height"]).astype(int)
            yield mesh.vertices, selected, layer[y, x]


class Helmet011ForeheadTests(unittest.TestCase):
    def test_forehead_above_the_visor_takes_only_leather_2(self):
        plates = [plate for plate in layers_by_plate() if np.mean(plate[2] == LEATHER_2) > 0.5]
        self.assertTrue(plates, "no plate takes Leather 2")
        for point in BROW_POINTS:
            with self.subTest(point=point):
                sampled = [layers[(np.linalg.norm(vertices[faces] - point, axis=2) < 0.002).any(axis=1)]
                           for vertices, faces, layers in plates]
                sampled = np.concatenate([layers.ravel() for layers in sampled])
                self.assertGreater(sampled.size, 0, "the forehead plate was not found")
                self.assertEqual(np.unique(sampled).tolist(), [LEATHER_2])

    def test_metal_parts_keep_their_dye(self):
        self.assertGreater(sum(int(np.sum(layers == METAL_1)) for _, _, layers in layers_by_plate()), 0)

    def test_shading_is_the_original_at_every_mip_level(self):
        entry = g.load_source_manifest()["helm_011"]
        data = (ROOT / entry["output"]).read_bytes()
        self.assertEqual(int.from_bytes(data[28:32], "little"), MIP_LEVELS)
        blocks = np.frombuffer(data, np.uint8, offset=DDS_HEADER).reshape(-1, BC5_BLOCK)
        self.assertEqual(hashlib.sha256(blocks[:, :8].tobytes()).hexdigest(), SHADE_BLOCKS_SHA256)


if __name__ == "__main__":
    unittest.main()
