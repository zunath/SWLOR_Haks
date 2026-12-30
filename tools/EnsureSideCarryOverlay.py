#!/usr/bin/env python3
"""Add the briefcase carry layers to the common compiled tail.

The client lays `torchl` over every other clip while a creature holds a torch-type item. The server
maps that name to `sw_case_side` for a briefcase, so the same layer lets the left arm hang and the
case hang from its handle. Like `torchl` it keys only the left arm: legs, torso, head and the right
arm keep playing whatever the creature does.

A one-handed weapon in the other hand adds the `walk_swordr` and `run_swordr` layers while the
creature moves. The female ones (a_fa) also swing the left arm, over the torch layer, while the male
ones (a_ba) leave it alone. `sw_case_walk` and `sw_case_run` are copies of the male layers, which
the server maps those names to while a briefcase is held.

Robe sleeves are bound to the wearer's arm bones, so the robe animation banks need no copy.

The clips are written as native dummy nodes on the bones and part IDs of the clips they stand in
for. Existing model-data offsets and every other byte stay as they are. Run again after replacing
the common tail; the operation is idempotent.
"""
from __future__ import annotations

import argparse
from collections import namedtuple
import json
import struct

import CompileModels as mdl
from EnsureWeaponCarryOverlay import OWNER, animation_offset, NAME as NO_HOLD
from RobePoseAudit import Model

SIDE = "sw_case_side"
COPIES = {"sw_case_walk": "walk_swordr", "sw_case_run": "run_swordr"}
NAMES = (SIDE, *COPIES)
SOURCE = mdl.ROOT / "sw_cr_creature" / "a_ba.mdl"
MANIFEST = mdl.ROOT / "tools" / "RobeRgbModels.json"
ROTATION = 20
LEFT_ARM = {"lbicep_g", "lforearm_g", "lforearm", "lhand_g", "lhand"}
CLOAK = {"cloak_g", "cl1_fg", "cr1_fg", *(f"{row}{index}_g" for row in ("cl", "cm", "cr") for index in range(1, 5))}
# (bone, part ID, rotation), root first. The arm hangs a little away from the hip, so that the case
# stays upright and beside the leg on every playable body, standing, running and in the ready stances.
CHAIN = (
    (OWNER, 0, None),
    ("rootdummy", 1, None),
    ("torso_g", 2, None),
    ("lbicep_g", 8, (-0.0541, 0.1134, -0.0510, 0.9908)),
    ("lforearm_g", 9, (0.1843, -0.0180, 0.0670, 0.9804)),
    ("lhand_g", 10, (-0.0215, -0.0398, -0.0222, 0.9987)),
    ("lhand", 11, (0.0, 0.0, 0.0, 1.0)),
)

Clip = namedtuple("Clip", "length transition animroot nodes")
# parent is an index into the clip's nodes; rotation is (times, quaternions) or None.
Node = namedtuple("Node", "name part parent rotation")


def side_clip():
    def unit(rotation):
        length = sum(value * value for value in rotation) ** 0.5
        return tuple(value / length for value in rotation)
    return Clip(1.0, 0.5, "lbicep_g", [
        Node(name, part, index - 1 if index else None, ((0.0,), [unit(rotation)]) if rotation else None)
        for index, (name, part, rotation) in enumerate(CHAIN)])


def copied_clip(source, name):
    """A clip's keyed bones and the bones above them, under this bank's root."""
    model = Model(source)
    header = animation_offset(model, name)
    if model.uint(header + 188):
        raise ValueError(f"A weapon carry layer has no events: {name}")
    nodes = model.clips[name][1]
    if any(set(node[3]) - {ROTATION} for node in nodes):
        raise ValueError(f"A weapon carry layer only rotates bones: {name}")
    kept = set()
    for index, node in enumerate(nodes):
        # The client matches bones by part ID; a node without one moves nothing.
        if node[3] and node[2] >= 0:
            while index is not None and index not in kept:
                kept.add(index)
                index = nodes[index][1]
    order = sorted(kept)
    result = [Node(OWNER if nodes[index][1] is None else nodes[index][0], nodes[index][2],
                   None if nodes[index][1] is None else order.index(nodes[index][1]),
                   nodes[index][3].get(ROTATION)) for index in order]
    if LEFT_ARM & {node.name for node in result}:
        raise ValueError(f"The copied layer must leave the left arm alone: {name}")
    length, transition = struct.unpack_from("<ff", source, header + 112)
    return Clip(length, transition, source[header+120:header+184].split(b"\0", 1)[0].decode(), result)


def recipes(source):
    return {SIDE: side_clip(), **{name: copied_clip(source, base) for name, base in COPIES.items()}}


def build_clip(name, clip, template_header, template_node, start):
    """Serialize a clip at a model-data offset, on the engine fields of an existing clip of this bank."""
    result = bytearray(template_header)
    result[8:72] = name.encode("ascii").ljust(64, b"\0")
    struct.pack_into("<II", result, 72, start + 196, len(clip.nodes))
    struct.pack_into("<ff", result, 112, clip.length, clip.transition)
    result[120:184] = clip.animroot.encode("ascii").ljust(64, b"\0")

    def write(index):
        node = clip.nodes[index]
        at = len(result)
        result.extend(template_node)
        struct.pack_into("<i", result, at + 28, node.part)
        result[at+32:at+64] = node.name.encode("ascii").ljust(32, b"\0")
        if node.rotation:
            times, rows = node.rotation
            values = [*times, *(value for row in rows for value in row)]
            pointer = start + len(result)
            struct.pack_into("<III", result, at + 84, pointer, 1, 1)
            struct.pack_into("<III", result, at + 96, pointer + 12, len(values), len(values))
            result.extend(struct.pack("<IHHHBB", ROTATION, len(rows), 0, len(times), 4, 0))
            result.extend(struct.pack(f"<{len(values)}f", *values))
        children = [child for child, other in enumerate(clip.nodes) if other.parent == index]
        if children:
            array = len(result)
            struct.pack_into("<III", result, at + 72, start + array, len(children), len(children))
            result.extend(bytes(4 * len(children)))
            for position, child in enumerate(children):
                struct.pack_into("<I", result, array + position*4, start + len(result))
                write(child)

    write(0)
    return bytes(result)


def validate_overlays(data, wanted):
    """Every installed clip must read back as its recipe, on the part IDs of the bank's own skeleton."""
    model = Model(data)
    skeleton = {node[0]: node[2] for node in model.nodes}
    for name, clip in wanted.items():
        header = animation_offset(model, name)
        length, nodes = model.clips[name]
        transition = struct.unpack_from("<f", data, header + 116)[0]
        root = data[header+120:header+184].split(b"\0", 1)[0].decode()
        if (length, transition, root, model.uint(header + 188)) != (clip.length, clip.transition, clip.animroot, 0):
            raise ValueError(f"Unexpected timing, root or events: {name}")
        # The reader walks depth first and the recipes are listed that way, so the order is the same.
        if [(node[0], node[2], node[1]) for node in nodes] != [node[:3] for node in clip.nodes]:
            raise ValueError(f"Unexpected bones: {name}")
        for node, expected in zip(nodes, clip.nodes):
            # The cloak bones belong to the wearer's cloak, not to a body, so this bank does not list them.
            inherited = expected.name in CLOAK and expected.name not in skeleton
            if not inherited and skeleton.get(expected.name) != expected.part:
                raise ValueError(f"Bone does not match the skeleton: {name}/{expected.name}")
            stored = node[3].get(ROTATION)
            # "not <=" rather than ">", so that a NaN fails too.
            if set(node[3]) != ({ROTATION} if expected.rotation else set()) or stored and any(
                    not abs(a - b) <= 1e-6 for left, right in zip((stored[0], *stored[1]),
                                                             (expected.rotation[0], *expected.rotation[1]), strict=True)
                    for a, b in zip(left, right, strict=True)):
                raise ValueError(f"The motion differs from its recipe: {name}/{expected.name}")
    return model


def append_overlays(data, wanted):
    model = Model(data)
    if data[20:84].split(b"\0", 1)[0].decode().lower() != OWNER or model.parent:
        raise ValueError("Expected the terminal a_ba_casts model")
    present = [name for name in wanted if name in model.clips]
    if present:
        if len(present) != len(wanted):
            raise ValueError(f"Only some of the carry layers are present: {present}")
        validate_overlays(data, wanted)
        return data
    model_size, raw_size = struct.unpack_from("<II", data, 4)
    if len(data) != 12 + model_size + raw_size:
        raise ValueError("Invalid compiled model section sizes")
    header = data[animation_offset(model, NO_HOLD):][:196]
    node = data[model.clips[NO_HOLD][1][0][4]:][:112]
    count = model.uint(136)
    pointers = bytearray(data[12+model.uint(132):12+model.uint(132)+count*4])
    clips = bytearray()
    start = model_size + (count + len(wanted))*4
    for name, clip in wanted.items():
        pointers += struct.pack("<I", start + len(clips))
        clips += build_clip(name, clip, header, node, start + len(clips))
    addition = pointers + clips
    result = bytearray(data[:12+model_size] + addition + data[12+model_size:])
    struct.pack_into("<I", result, 4, model_size + len(addition))
    struct.pack_into("<III", result, 132, model_size, count + len(wanted), count + len(wanted))
    validate_preservation(data, bytes(result), wanted)
    return bytes(result)


def validate_preservation(before, after, wanted):
    """Prove every old byte survives, except the section size and the clip array it moves."""
    old, new = Model(before), validate_overlays(after, wanted)
    size = old.uint(4)
    old_bytes, new_bytes = bytearray(before[:12+size]), bytearray(after[:12+size])
    for start, length in ((4, 4), (132, 12)):
        new_bytes[start:start+length] = old_bytes[start:start+length]
    if old_bytes != new_bytes or before[12+size:] != after[12+new.uint(4):]:
        raise ValueError("Existing model or raw data changed")
    if new.nodes != old.nodes or any(new.clips.get(name) != clip for name, clip in old.clips.items()):
        raise ValueError("Existing skeleton or animation controllers changed")
    if set(new.clips) != set(old.clips) | set(wanted):
        raise ValueError("Unexpected animation inventory change")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="Write the bank and its hash in the robe catalog")
    args = parser.parse_args()
    path = f"sw_cr_creature/{OWNER}.mdl"
    target = mdl.ROOT / path
    before = target.read_bytes()
    after = append_overlays(before, recipes(SOURCE.read_bytes()))
    if after == before:
        print("The briefcase carry layers are already present.")
        return
    if args.apply:
        manifest = json.loads(MANIFEST.read_text())
        if manifest["files"][path] != mdl.digest(before):
            raise ValueError("The robe catalog does not match the common tail")
        manifest["files"][path] = mdl.digest(after)
        target.write_bytes(after)
        MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Validated the briefcase carry layers: {len(after)-len(before)} added bytes; every existing byte preserved.")


if __name__ == "__main__":
    main()
