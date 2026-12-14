"""Placeable pick nodes must hug the walls and leave the model's look unchanged."""
import re
import unittest

import PlaceablePickNodes as pick


def wall(x0, y0, x1, y1):
    """Two faces of a 2 m high vertical wall from (x0, y0) to (x1, y1)."""
    return [(x0, y0, 0), (x1, y1, 0), (x1, y1, 2), (x0, y0, 2)]


def pen(size=20.0, panels_per_side=None):
    """A square pen built as one trimesh node, like the corral models."""
    panels_per_side = panels_per_side or int(size / 2)
    half = size / 2
    quads = [wall(-half, -half, half, -half), wall(half, -half, half, half),
             wall(half, half, -half, half), wall(-half, half, -half, -half)]
    # Split each side into 2 m panels so the faces can be grouped.
    panels = []
    for (a, b, _, _) in quads:
        for step in range(panels_per_side):
            t0, t1 = step / panels_per_side, (step + 1) / panels_per_side
            p0 = tuple(a[i] + (b[i] - a[i]) * t0 for i in range(3))
            p1 = tuple(a[i] + (b[i] - a[i]) * t1 for i in range(3))
            panels.append(wall(p0[0], p0[1], p1[0], p1[1]))
    verts, faces, tverts, normals = [], [], [], []
    for quad in panels:
        base = len(verts)
        verts.extend(quad)
        tverts.extend([(0, 0), (1, 0), (1, 1), (0, 1)])
        normals.extend([(0, 0, 1)] * 4)
        faces.append((base, base + 1, base + 2))
        faces.append((base, base + 2, base + 3))
    lines = ["newmodel pen", "beginmodelgeom pen", "node dummy pen", "  parent NULL", "endnode",
             "node trimesh mesh0", "  parent pen", "  orientation 0 0 1 0", "  bitmap fence_tex", "  render 1",
             f"  verts {len(verts)}"]
    lines += [f"    {x} {y} {z}" for x, y, z in verts]
    lines.append(f"  faces {len(faces)}")
    lines += [f"    {a} {b} {c} 1 {a} {b} {c} 0" for a, b, c in faces]
    lines.append(f"  tverts {len(tverts)}")
    lines += [f"    {u} {v} 0" for u, v in tverts]
    lines.append(f"  normals {len(normals)}")
    lines += [f"    {x} {y} {z}" for x, y, z in normals]
    lines += ["endnode", "endmodelgeom pen", "donemodel pen"]
    return "\n".join(lines) + "\n"


def node_boxes(text):
    boxes = {}
    for match in re.finditer(r"(?ms)^node trimesh (\S+)\n.*?^\s*verts (\d+)\n", text):
        start = match.end()
        rows = text[start:].splitlines()[:int(match.group(2))]
        points = [tuple(map(float, row.split())) for row in rows]
        boxes[match.group(1)] = (min(p[0] for p in points), max(p[0] for p in points),
                                 min(p[1] for p in points), max(p[1] for p in points))
    return boxes


class PlaceablePickNodesTests(unittest.TestCase):
    def test_pen_interior_is_left_outside_every_pick_box(self):
        split = pick.split_model(pen(), 7.0)
        boxes = node_boxes(split)
        self.assertGreater(len(boxes), 4)
        for x0, x1, y0, y1 in boxes.values():
            self.assertLessEqual(x1 - x0, 7.0)
            self.assertLessEqual(y1 - y0, 7.0)
            self.assertFalse(x0 <= 0 <= x1 and y0 <= 0 <= y1, "a pick box still covers the pen's centre")

    def test_split_keeps_faces_uvs_normals_and_settings(self):
        source = pen()
        split = pick.split_model(source, 7.0)
        self.assertEqual([], pick.same_surface(source, split))
        self.assertEqual(pick.node_settings(source), pick.node_settings(split))

    def test_long_wall_faces_are_halved_without_changing_the_surface(self):
        source = pen(panels_per_side=1)
        split = pick.split_model(source, 7.0)
        boxes = node_boxes(split)
        for x0, x1, y0, y1 in boxes.values():
            self.assertLessEqual(max(x1 - x0, y1 - y0), 7.0)
            self.assertFalse(x0 <= 0 <= x1 and y0 <= 0 <= y1, "a pick box still covers the pen's centre")
        self.assertEqual([], pick.same_surface(source, split))

    def test_surface_check_catches_a_moved_uv(self):
        source = pen()
        changed = re.sub(r"(tverts \d+\n)    0 0 0", r"\g<1>    0.5 0 0", source, count=1)
        self.assertNotEqual(source, changed)
        self.assertTrue(pick.same_surface(source, changed))

    def test_split_is_stable(self):
        once = pick.split_model(pen(), 7.0)
        self.assertEqual(once, pick.split_model(once, 7.0))

    def test_compact_node_is_untouched(self):
        source = pen(6.0)
        self.assertEqual(source, pick.split_model(source, 7.0))


if __name__ == "__main__":
    unittest.main()
