"""Split a placeable's wide mesh nodes so its click area follows the model.

The client picks a placeable under the cursor with each mesh node's stored
bounding box. A pen, fence or ring wall built as one mesh node therefore has
one box around the whole enclosure: the cursor highlights the placeable over
the empty ground inside it, and clicking that ground uses the placeable instead
of walking there (the Corral, 2026-12). This tool splits such nodes into
sibling nodes of nearby faces, each at most `max_extent` metres across, so the
boxes cover the walls and not the space between them. Faces wider than
LONG_FACE are first halved at shared edge midpoints, which keeps them on the
same surface with the same texture mapping. `--apply` refuses to write a model
unless every compiled face lies on an original face with the same node
settings, smoothing group, material, interpolated UVs and normals, and the
pieces add up to each original face's area, so the model looks the same.

    python tools/PlaceablePickNodes.py --apply   # split every listed model
    python tools/PlaceablePickNodes.py --check   # packaging guard
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import tempfile

import CleanModels

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "tools/PlaceablePickNodes.json"
MESH_FLAG = 0x20
# Faces start in cells of this size (by centroid) before nearby cells merge.
CELL = 2.0
# Faces wider than this (in X or Y) are halved so their boxes can follow a wall.
LONG_FACE = 2.0


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_manifest(root=ROOT):
    return json.loads((root / MANIFEST).read_text())


# Binary model layout (same offsets as SkinPickBounds.py) ---------------------

def mesh_boxes(data: bytes) -> dict[str, tuple[tuple[float, ...], tuple[float, ...]]]:
    """Stored bounding box (min, max) of every mesh node in a compiled model."""
    if data[:4] != bytes(4):
        raise ValueError("ASCII model; this tool works on compiled models")
    base = 12
    boxes = {}
    pending = [struct.unpack_from("<I", data, base + 72)[0]]
    while pending:
        node = base + pending.pop()
        name = data[node + 32:node + 64].split(b"\0", 1)[0].decode("latin-1").lower()
        flags = struct.unpack_from("<I", data, node + 108)[0]
        children, count = struct.unpack_from("<II", data, node + 72)
        if flags & MESH_FLAG:
            boxes[name] = (struct.unpack_from("<3f", data, node + 132), struct.unpack_from("<3f", data, node + 144))
        pending.extend(reversed(struct.unpack_from(f"<{count}I", data, base + children)))
    return boxes


# ASCII trimesh splitting -------------------------------------------------------

def _block(node: list[str], key: str):
    for index, line in enumerate(node):
        tokens = line.split()
        if len(tokens) == 2 and tokens[0].lower() == key:
            count = int(tokens[1])
            return index, node[index + 1:index + 1 + count]
    return None, None


def _box(vertices, faces, group):
    points = [vertices[int(i)] for face in group for i in faces[face][:3]]
    return (min(p[0] for p in points), max(p[0] for p in points),
            min(p[1] for p in points), max(p[1] for p in points))


def _merge(a, b):
    return min(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), max(a[3], b[3])


def _area(box):
    return (box[1] - box[0]) * (box[3] - box[2])


def group_faces(vertices, faces, max_extent):
    """Group face indices into spatially compact sets.

    Faces start in CELL-sized cells by centroid. The pair of groups whose
    merged XY box adds the least empty area merges first, while the merged box
    stays within max_extent on both axes and adds at most max_extent square
    metres of area. A node already within max_extent stays whole, and a group
    the first pass produced splits no further, so the result is stable.
    """
    cells = defaultdict(list)
    for index, face in enumerate(faces):
        points = [vertices[int(i)] for i in face[:3]]
        cx = sum(p[0] for p in points) / 3
        cy = sum(p[1] for p in points) / 3
        cells[(math.floor(cx / CELL), math.floor(cy / CELL))].append(index)
    groups = [cells[key] for key in sorted(cells)]
    boxes = [_box(vertices, faces, group) for group in groups]
    while True:
        best = None
        for a in range(len(groups)):
            for b in range(a + 1, len(groups)):
                merged = _merge(boxes[a], boxes[b])
                if merged[1] - merged[0] > max_extent or merged[3] - merged[2] > max_extent:
                    continue
                cost = _area(merged) - _area(boxes[a]) - _area(boxes[b])
                if best is None or cost < best[0]:
                    best = (cost, a, b, merged)
        if best is None or best[0] > max_extent:
            break
        _, a, b, merged = best
        groups[a] = groups[a] + groups[b]
        boxes[a] = merged
        del groups[b], boxes[b]
    return sorted((sorted(group) for group in groups), key=lambda group: group[0])


def _number(value: float) -> str:
    text = f"{value:.7g}"
    return "0" if text == "-0" else text


def _xy_extent(vertices, face):
    points = [vertices[int(i)] for i in face[:3]]
    return max(max(p[0] for p in points) - min(p[0] for p in points),
               max(p[1] for p in points) - min(p[1] for p in points))


def subdivide_long_faces(vertices, verts, per_vertex, faces):
    """Halve faces wider than LONG_FACE at edge midpoints until none is.

    A wall panel drawn as one long face would otherwise keep a box as long
    as itself. The new vertex sits at the edge midpoint with the midpoint UV
    and the normalized mean normal, so the surface and its texture mapping do
    not change. An edge is split in every face that shares its end points,
    which keeps neighbouring faces joined (no T-junction cracks). Lists are
    extended in place; the new face list is returned.
    """
    def key(index):
        return tuple(round(c, 3) for c in vertices[index])

    midpoints = {}
    lead = re.match(r"^(\s*)", verts[0]).group(1)

    def midpoint(a, b):
        pair = (min(a, b), max(a, b))
        if pair not in midpoints:
            position = tuple((vertices[a][i] + vertices[b][i]) / 2 for i in range(3))
            vertices.append(position)
            verts.append(lead + " ".join(_number(c) for c in position))
            for name, values in per_vertex.items():
                first = [float(v) for v in values[a].split()]
                second = [float(v) for v in values[b].split()]
                mean = [(x + y) / 2 for x, y in zip(first, second)]
                if name == "normals":
                    length = math.sqrt(sum(c * c for c in mean)) or 1.0
                    mean = [c / length for c in mean]
                values.append(lead + " ".join(_number(c) for c in mean))
            midpoints[pair] = len(vertices) - 1
        return midpoints[pair]

    def edges(face):
        a, b, c = (int(i) for i in face[:3])
        return ((a, b, c), (b, c, a), (c, a, b))

    def length(a, b):
        return math.dist(vertices[a], vertices[b])

    pending = set()
    while True:
        for face in faces:
            if _xy_extent(vertices, face) > LONG_FACE:
                a, b, _ = max(edges(face), key=lambda e: length(e[0], e[1]))
                pending.add(frozenset((key(a), key(b))))
        changed = False
        result = []
        for face in faces:
            marked = [e for e in edges(face) if frozenset((key(e[0]), key(e[1]))) in pending]
            if not marked:
                result.append(face)
                continue
            a, b, c = max(marked, key=lambda e: length(e[0], e[1]))
            m = midpoint(a, b)
            for x, y, z in ((a, m, c), (m, b, c)):
                result.append([str(x), str(y), str(z), face[3], str(x), str(y), str(z), face[7]])
            changed = True
        faces = result
        if not changed:
            return faces


def split_node(node: list[str], max_extent: float) -> list[list[str]]:
    """Return the node, or its faces split into compact sibling nodes."""
    header = re.match(r"^(\s*)node\s+(\S+)\s+(\S+)", node[0])
    if not header or header.group(2).lower() != "trimesh":
        return [node]
    name = header.group(3)
    vk, verts = _block(node, "verts")
    fk, faces_text = _block(node, "faces")
    if verts is None or faces_text is None:
        return [node]
    vertices = [tuple(map(float, line.split()[:3])) for line in verts]
    faces = [line.split() for line in faces_text]
    xs = [v[0] for v in vertices]
    ys = [v[1] for v in vertices]
    if max(xs) - min(xs) <= max_extent and max(ys) - min(ys) <= max_extent:
        return [node]
    blocks = {"verts": (vk, verts), "faces": (fk, faces_text)}
    per_vertex = {}
    for key in ("tverts", "normals", "tangents", "colors"):
        index, lines = _block(node, key)
        if index is not None:
            blocks[key] = (index, lines)
            if len(lines) != len(vertices):
                raise ValueError(f"{name}: {key} does not line up with verts")
            per_vertex[key] = lines
    for face in faces:
        if len(face) != 8 or face[0:3] != face[4:7]:
            raise ValueError(f"{name}: faces must use the vertex index as the UV index")
    owned = set()
    for index, lines in blocks.values():
        owned.update(range(index, index + 1 + len(lines)))
    first = min(index for index, _ in blocks.values())
    leftovers = [line for i, line in enumerate(node[first:-1], start=first) if i not in owned and line.strip()]
    if leftovers:
        raise ValueError(f"{name}: unsupported trimesh data after verts: {leftovers[0].strip()}")
    head = [line for line in node[:first] if not line.strip().startswith("#part-number")]
    indent = re.match(r"^(\s*)", node[vk]).group(1)
    face_indent = re.match(r"^(\s*)", faces_text[0]).group(1)
    verts = list(verts)
    per_vertex = {key: list(values) for key, values in per_vertex.items()}
    faces = subdivide_long_faces(vertices, verts, per_vertex, faces)
    result = []
    for number, group in enumerate(group_faces(vertices, faces, max_extent)):
        used = sorted({int(i) for face in group for i in faces[face][:3]})
        remap = {old: new for new, old in enumerate(used)}
        part_name = name if number == 0 else f"{name}_pick{number}"
        lines = [re.sub(r"^(\s*node\s+\S+\s+)\S+", lambda m: m.group(1) + part_name, head[0])] + head[1:]
        lines.append(f"{indent}verts {len(used)}")
        lines.extend(verts[i] for i in used)
        lines.append(f"{indent}faces {len(group)}")
        for face_index in group:
            face = faces[face_index]
            a, b, c = (remap[int(i)] for i in face[:3])
            lines.append(f"{face_indent}{a} {b} {c} {face[3]} {a} {b} {c} {face[7]}")
        for key, values in per_vertex.items():
            lines.append(f"{indent}{key} {len(used)}")
            lines.extend(values[i] for i in used)
        lines.append(node[-1])
        result.append(lines)
    return result


def split_model(text: str, max_extent: float) -> str:
    """Split every wide trimesh node of an ASCII model's geometry."""
    lines = text.splitlines()
    end = next((i for i, line in enumerate(lines) if re.match(r"^\s*endmodelgeom\b", line, re.I)), len(lines))
    out = []
    index = 0
    while index < end:
        if re.match(r"^\s*node\s", lines[index], re.I):
            close = index
            while not re.match(r"^\s*endnode\b", lines[close], re.I):
                close += 1
            for node in split_node(lines[index:close + 1], max_extent):
                out.extend(node)
            index = close + 1
        else:
            out.append(lines[index])
            index += 1
    out.extend(lines[end:])
    return "\n".join(out) + "\n"


def _settings(node: list[str]):
    first = next((i for i, line in enumerate(node) if line.split()[:1] == ["verts"]), len(node))
    return tuple(line.strip() for line in node[1:first]
                 if line.strip() and not line.strip().startswith("#") and not line.strip().startswith("parent"))


def surface(text: str):
    """Every trimesh face of an ASCII model as (settings, smoothing group, material, corners).

    Each corner is (position, UV, normal). Only nodes at the model origin
    without rotation are supported, which is what the corral models and the
    split nodes use.
    """
    faces = []
    lines = text.splitlines()
    index = 0
    while index < len(lines):
        if re.match(r"^\s*node\s+trimesh\b", lines[index], re.I):
            close = index
            while not re.match(r"^\s*endnode\b", lines[close], re.I):
                close += 1
            node = lines[index:close + 1]
            for line in node:
                tokens = line.split()
                if tokens and tokens[0] == "position" and any(abs(float(v)) > 1e-6 for v in tokens[1:4]):
                    raise ValueError("surface(): node positions are not supported")
                if tokens and tokens[0] == "orientation" and abs(float(tokens[4])) > 1e-6:
                    raise ValueError("surface(): node rotations are not supported")
            _, verts = _block(node, "verts")
            _, face_lines = _block(node, "faces")
            _, tverts = _block(node, "tverts")
            _, normals = _block(node, "normals")
            settings = _settings(node)
            for line in face_lines or []:
                face = line.split()
                corners = tuple(
                    (tuple(float(v) for v in verts[int(i)].split()[:3]),
                     tuple(float(v) for v in (tverts[int(i)].split()[:2] if tverts else ())),
                     tuple(float(v) for v in (normals[int(i)].split()[:3] if normals else ())))
                    for i in face[:3])
                faces.append((settings, face[3], face[7], corners))
            index = close + 1
        else:
            index += 1
    return faces


def _sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _triangle_area(corners):
    return math.sqrt(_dot(*(2 * [_cross(_sub(corners[1][0], corners[0][0]), _sub(corners[2][0], corners[0][0]))]))) / 2


def _barycentric(point, triangle):
    a, b, c = triangle
    v0, v1, v2 = _sub(b, a), _sub(c, a), _sub(point, a)
    d00, d01, d11, d20, d21 = _dot(v0, v0), _dot(v0, v1), _dot(v1, v1), _dot(v2, v0), _dot(v2, v1)
    denominator = d00 * d11 - d01 * d01
    if abs(denominator) < 1e-12:
        return None
    v = (d11 * d20 - d01 * d21) / denominator
    w = (d00 * d21 - d01 * d20) / denominator
    # Reject points off the triangle's plane.
    normal = _cross(v0, v1)
    if abs(_dot(v2, normal)) / math.sqrt(_dot(normal, normal)) > 1e-3:
        return None
    return 1 - v - w, v, w


def same_surface(original: str, changed: str, tolerance=2e-3) -> list[str]:
    """Problems found when `changed` does not draw exactly the faces of `original`.

    Every changed face must lie inside one original face with the same node
    settings, smoothing group and material, with each corner's UV and normal
    equal to the original face's interpolated values. The changed faces inside
    each original face must add up to its area, and keep its winding.
    """
    before = surface(original)
    after = surface(changed)
    cells = defaultdict(list)
    for index, (_, _, _, corners) in enumerate(before):
        xs = [c[0][0] for c in corners]
        ys = [c[0][1] for c in corners]
        for x in range(math.floor(min(xs)), math.floor(max(xs)) + 1):
            for y in range(math.floor(min(ys)), math.floor(max(ys)) + 1):
                cells[(x, y)].append(index)
    covered = [0.0] * len(before)
    problems = []
    for settings, smooth, material, corners in after:
        centre = tuple(sum(c[0][i] for c in corners) / 3 for i in range(3))
        parent = None
        for index in cells.get((math.floor(centre[0]), math.floor(centre[1])), ()):
            p_settings, p_smooth, p_material, p_corners = before[index]
            if (p_settings, p_smooth, p_material) != (settings, smooth, material):
                continue
            triangle = [c[0] for c in p_corners]
            weights = [_barycentric(c[0], triangle) for c in corners]
            if any(w is None or min(w) < -tolerance for w in weights):
                continue
            matches = True
            for corner, weight in zip(corners, weights):
                for slot in (1, 2):
                    expected = [sum(weight[k] * p_corners[k][slot][i] for k in range(3)) for i in range(len(corner[slot]))]
                    if slot == 2 and expected:
                        size = math.sqrt(sum(v * v for v in expected)) or 1.0
                        expected = [v / size for v in expected]
                    if any(abs(a - b) > tolerance for a, b in zip(corner[slot], expected)):
                        matches = False
            winding = _dot(_cross(_sub(corners[1][0], corners[0][0]), _sub(corners[2][0], corners[0][0])),
                           _cross(_sub(triangle[1], triangle[0]), _sub(triangle[2], triangle[0])))
            if matches and winding > 0:
                parent = index
                break
        if parent is None:
            problems.append(f"face at {tuple(round(v, 3) for v in centre)} is not part of an original face")
        else:
            covered[parent] += _triangle_area(corners)
    for index, face in enumerate(before):
        area = _triangle_area(face[3])
        if abs(covered[index] - area) > max(1e-3, area * 1e-3):
            centre = tuple(round(sum(c[0][i] for c in face[3]) / 3, 3) for i in range(3))
            problems.append(f"original face at {centre} is {covered[index]:.4f} of {area:.4f} m2 covered")
    return problems


def node_settings(text: str):
    """Each trimesh node's settings (everything but its geometry blocks), by bitmap."""
    settings = set()
    for match in re.finditer(r"(?ims)^\s*node\s+trimesh\s+\S+\s*\n(.*?)^\s*verts\b", text):
        settings.add(tuple(line.strip() for line in match.group(1).splitlines()
                           if line.strip() and not line.strip().startswith("#") and not line.strip().startswith("parent")))
    return settings


# Manifest operations -----------------------------------------------------------

def apply(root=ROOT, compiler=None):
    manifest = load_manifest(root)
    compiler = compiler or CleanModels.find_compiler()
    extent = manifest["max_extent"]
    for name, entry in sorted(manifest["models"].items()):
        path = root / entry["path"]
        source = path.read_bytes()
        with tempfile.TemporaryDirectory() as directory:
            staging = Path(directory)
            (staging / "binary").mkdir()
            (staging / "ascii").mkdir()
            (staging / "split").mkdir()
            (staging / "compiled").mkdir()
            (staging / "check").mkdir()
            (staging / "binary" / path.name).write_bytes(source)
            CleanModels.run(compiler, staging, "decompile", [staging / "binary" / path.name], staging / "ascii", "decompile.log")
            original = (staging / "ascii" / path.name).read_text(encoding="latin-1")
            split = split_model(original, extent)
            (staging / "split" / path.name).write_text(split, encoding="latin-1", newline="\n")
            CleanModels.run(compiler, staging, "compile", [staging / "split" / path.name], staging / "compiled", "compile.log")
            compiled = (staging / "compiled" / path.name).read_bytes()
            CleanModels.validate_binary(staging / "compiled" / path.name)
            CleanModels.run(compiler, staging, "decompile", [staging / "compiled" / path.name], staging / "check", "check.log")
            round_trip = (staging / "check" / path.name).read_text(encoding="latin-1")
        problems = same_surface(original, round_trip)
        if problems:
            raise ValueError(f"{name}: the split model does not draw the same surface: {problems[:5]}")
        if node_settings(round_trip) != node_settings(original):
            raise ValueError(f"{name}: node render settings changed while splitting")
        path.write_bytes(compiled)
        entry["sha256"] = digest(compiled)
        entry["nodes"] = len(mesh_boxes(compiled))
        print(f"{name}: {len(mesh_boxes(source))} mesh nodes -> {entry['nodes']}")
    (root / MANIFEST).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def check(root=ROOT):
    manifest = load_manifest(root)
    stale = []
    for name, entry in sorted(manifest["models"].items()):
        path = root / entry["path"]
        if not path.is_file():
            stale.append(f"{name} (missing {entry['path']})")
            continue
        data = path.read_bytes()
        if digest(data) != entry.get("sha256") or len(mesh_boxes(data)) != entry.get("nodes"):
            stale.append(name)
    if stale:
        raise ValueError(f"Placeable pick nodes are stale for {stale}. Run PlaceablePickNodes.py --apply.")
    print(f"Placeable pick nodes: {len(manifest['models'])} placeable models have split pick boxes.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--apply", action="store_true", help="Split every model in the manifest")
    parser.add_argument("--check", action="store_true", help="Fail when a listed model changed since it was split")
    args = parser.parse_args()
    if args.apply:
        apply()
    else:
        check()


if __name__ == "__main__":
    main()
