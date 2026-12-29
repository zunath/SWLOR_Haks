#!/usr/bin/env python3
"""Helmet 11's forehead plate must take one dye: its mask once carried a wedge of Metal 1 above the visor."""

from pathlib import Path
import unittest

import numpy as np

import CoplanarFaces as models
import GenerateTintMapAssets as g

ROOT = Path(__file__).resolve().parents[1]
METAL_1, LEATHER_2 = 2, 7
# Model-space points on the forehead plate, right above the visor on each side of the middle.
BROW_POINTS = ((-0.023, 0.141, 0.086), (0.023, 0.141, 0.086))
SAMPLES = 24


def layers_by_plate():
    """Yield (vertices, sampled layer ids per face) for every connected plate of helmet 11."""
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
            yield mesh.vertices[np.unique(selected)], layer[y, x]


class Helmet011ForeheadTests(unittest.TestCase):
    def test_forehead_plate_above_the_visor_has_no_metal(self):
        plates = [(vertices, layers) for vertices, layers in layers_by_plate()
                  if np.mean(layers == LEATHER_2) > 0.5]
        for point in BROW_POINTS:
            with self.subTest(point=point):
                near = [layers for vertices, layers in plates
                        if np.linalg.norm(vertices - point, axis=1).min() < 0.002]
                self.assertTrue(near, "the forehead plate was not found")
                for layers in near:
                    self.assertEqual(int(np.sum(layers == METAL_1)), 0)

    def test_metal_parts_keep_their_dye(self):
        metal = sum(int(np.sum(layers == METAL_1)) for _, layers in layers_by_plate())
        self.assertGreater(metal, 0)


if __name__ == "__main__":
    unittest.main()
