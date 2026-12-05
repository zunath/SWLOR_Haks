"""Shrink the female shoulder 140 and 141 pads and move them outward, off the neck and face.

Xisifer's hand fit for the female human: every pad vertex is scaled by 90% about the model
origin and moved 2 cm outward (away from the body's centre plane). The elf-size, dwarf-size
and large-size bodies carry the human mesh scaled per axis (BODY_SCALES), so the same fit
there is that scaling applied to the moved human pad.

The sources are pinned by Git blob and SHA-256; their skin weights, indices, bone tables,
inverse binds, UVs, topology, normals, node names and materials stay byte-identical. Only
stored positions move. A uniform scale keeps every face and vertex normal's direction, so
face plane distances and the mesh and model bounds follow the stored positions.

--output DIR writes fixtures; --apply installs; --check verifies reproduction; --record stores
the recipe's output hashes in the manifest after a reviewed change to it.
Regenerate the dependent robe-body aliases with GeneratePartSkinModels.py after applying.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import struct

import numpy as np

import CompileModels as mdl
from GenerateRacialPartVariants import update_model_bounds

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = Path(__file__).with_suffix('.json')
NAME = re.compile(r'pf([hedo])0_sho([lr])(140|141)')
# Each body's pad is the human pad scaled per axis (model X, Y, Z); checked against the source.
BODY_SCALES = {'h': (1.0, 1.0, 1.0), 'e': (0.8, 0.85, 1.0), 'd': (1.25, 1.3, 1.1), 'o': (1.67, 1.68, 1.38)}


def source(blob: str) -> bytes:
    return subprocess.run(['git', '-C', str(ROOT), 'cat-file', 'blob', blob], check=True, capture_output=True).stdout


def meshes(data: bytes):
    """Every geometry node's mesh header offset and stored positions and faces.

    Each mesh node and its parents must be untransformed, so stored positions are model space.
    """
    if not mdl.binary(data):
        raise ValueError('Expected a compiled model')
    uint = lambda offset: struct.unpack_from('<I', data, offset)[0]
    raw = 12 + uint(4)
    result = []

    def walk(pointer):
        node = 12 + pointer
        name = data[node + 32:node + 64].split(b'\0', 1)[0].decode('ascii').lower()
        keys, count, values = uint(node + 84), uint(node + 88), uint(node + 96)
        for index in range(count):
            kind, rows, _, start, columns = struct.unpack_from('<IHHHB', data, 12 + keys + index * 12)
            value = struct.unpack_from(f'<{columns}f', data, 12 + values + start * 4)
            identity = {8: (0, 0, 0), 20: (0, 0, 0, 1), 36: (1,)}.get(kind)
            if identity is not None and (rows != 1 or not np.allclose(value, identity, atol=1e-6)):
                raise ValueError(f'{name}: transformed node')
        flags = uint(node + 108)
        if flags & 0x20:
            mesh = node + 112 + (92 if flags & 2 else 0) + (216 if flags & 4 else 0) + (68 if flags & 16 else 0)
            vertices, stride, pointer = struct.unpack_from('<H', data, mesh + 448)[0], uint(mesh + 440), uint(mesh + 444)
            if vertices and pointer != 0xFFFFFFFF:
                base = raw + pointer
                points = np.array([struct.unpack_from('<3f', data, base + v * (stride or 12)) for v in range(vertices)])
                faces = [struct.unpack_from('<3H', data, 12 + uint(mesh + 8) + f * 32 + 26) for f in range(uint(mesh + 12))]
                result.append((name, {'mesh': mesh, 'base': base, 'stride': stride or 12, 'verts': points,
                                      'faces': 12 + uint(mesh + 8), 'face_vertices': faces}))
        for index in range(uint(node + 76)):
            walk(uint(12 + uint(node + 72) + index * 4))

    walk(uint(84))
    return result


def fit(data: bytes, body: str, side: str, parameters: dict) -> bytes:
    scale = parameters['scale']
    outward = parameters['outward']
    if not (0.8 <= scale < 1 and 0 < outward <= 0.03):
        raise ValueError('Fit exceeds the reviewed 80-100% scale / 3 cm move envelope')
    axes = np.array(BODY_SCALES[body])
    offset = axes * np.array((-outward if side == 'l' else outward, 0.0, 0.0))
    result = bytearray(data)
    for _, mesh in meshes(data):
        base, stride, header = mesh['base'], mesh['stride'], mesh['mesh']
        for vertex, point in enumerate(mesh['verts'] * scale + offset):
            struct.pack_into('<3f', result, base + vertex * stride, *point)
        # Native metadata follows the stored floats.
        stored = np.array([struct.unpack_from('<3f', result, base + vertex * stride) for vertex in range(len(mesh['verts']))])
        for index, face in enumerate(mesh['face_vertices']):
            normal = np.array(struct.unpack_from('<3f', data, mesh['faces'] + index * 32))
            struct.pack_into('<f', result, mesh['faces'] + index * 32 + 12, -float(normal @ stored[face[0]]))
        center = stored.mean(axis=0)
        struct.pack_into('<3f', result, header + 20, *stored.min(axis=0))
        struct.pack_into('<3f', result, header + 32, *stored.max(axis=0))
        struct.pack_into('<f', result, header + 44, float(np.linalg.norm(stored - center, axis=1).max()))
        struct.pack_into('<3f', result, header + 48, *center)
    return update_model_bounds(bytes(result))


def pinned(entry: dict) -> bytes:
    data = source(entry['sourceBlob'])
    if hashlib.sha256(data).hexdigest() != entry['sourceSha256']:
        raise ValueError(f"{entry['path']}: pinned source hash mismatch")
    return data


def check_body_scale(name: str, data: bytes, human: bytes) -> None:
    """The body's pad must still be the human pad scaled by BODY_SCALES."""
    axes = np.array(BODY_SCALES[NAME.fullmatch(name).group(1)])
    ours, theirs = meshes(data), meshes(human)
    if [n for n, _ in ours] != [n for n, _ in theirs]:
        raise ValueError(f'{name}: mesh nodes differ from the human pad')
    for (node, mesh), (_, reference) in zip(ours, theirs):
        if not np.allclose(mesh['verts'], reference['verts'] * axes, atol=2e-5):
            raise ValueError(f'{name}/{node}: no longer the human pad scaled by {tuple(axes)}')


def generate(manifest: dict) -> dict[str, bytes]:
    result = {}
    models = manifest['models']
    for name, entry in models.items():
        body, side, number = NAME.fullmatch(name).groups()
        data = pinned(entry)
        if body != 'h':
            check_body_scale(name, data, pinned(models[f'pfh0_sho{side}{number}']))
        result[name] = fit(data, body, side, manifest['parameters'])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--apply', action='store_true')
    mode.add_argument('--check', action='store_true')
    mode.add_argument('--output', type=Path)
    mode.add_argument('--record', action='store_true')
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text())
    failures = []
    if args.record:
        for name, generated in generate(manifest).items():
            manifest['models'][name]['sha256'] = hashlib.sha256(generated).hexdigest()
        MANIFEST.write_text(json.dumps(manifest, indent=2) + '\n', newline='\n')
        print(f"Recorded {len(manifest['models'])} shoulder clearance hashes")
        return
    for name, generated in generate(manifest).items():
        entry = manifest['models'][name]
        target = args.output / (name + '.mdl') if args.output else ROOT / entry['path']
        if hashlib.sha256(generated).hexdigest() != entry['sha256']:
            failures.append(f'{name} (recipe output differs from the recorded hash)')
        elif args.check:
            if not target.exists() or target.read_bytes() != generated:
                failures.append(name)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(generated)
    if failures:
        raise SystemExit('Shoulder clearance recipes differ: ' + ', '.join(failures))
    count = len(manifest['models'])
    print(f'Verified {count} shoulder clearance recipes' if args.check else f'Generated {count} shoulder clearance recipes')


if __name__ == '__main__':
    main()
