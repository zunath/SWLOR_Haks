#!/usr/bin/env python3
"""Creature feet must stay on the ground.

A creature that bobs, slides or hovers while it stands or strikes reads as floating in the client. This check
poses every listed creature model through its standing and attack clips and measures the parts that touch the
ground in the rest pose (feet, hooves, a dragging tail). The standing clips are the idle and ready loops, the
taunt, cast, pick-up, parry, dodge, flinch and spasm clips:

  hover  the lowest of those parts is off the ground: every foot is in the air at once
  slide  a part moves sideways while it is on the ground
  sink   any vertex goes below the ground
  lift   in an idle or ready clip, the feet under the front of the body or the feet under its rear are all in
         the air while the other end stands: the creature's front or rear floats (one raised foot of a pair,
         such as a hoof that paws the ground, is not a lift)

A move that is over within a few frames reads as a glitch, however well the feet are planted, so every measured
clip is also checked for poses that leave the motion and come straight back (a share of the creature's size: its
height, or half its length if that is more):

  flash  the pose is away from both neighbouring keys by more than 3%: a one-frame pop, often left by a foot lock
  burst  the pose is away from the keys two before and two after by more than 8%: a rear-up, lunge or dodge that is
         out and back inside a tenth of a second

The client does not blend into a strike: it shows the first pose of the attack clip on the next frame, and the
ready stance again right after the last. So every attack clip is also measured against the ready loops
(creadyr and creadyl; for a humanoid clip set the ready clips of the same hold):

  cut    the first or the last pose of the attack clip is away from the nearest pose of the ready loops by more
         than 3% of the creature's size: the creature snaps into a crouch or a rear-up and snaps back out
         (a model without ready loops is compared with its pause loops; with neither, its attack clips fail)

Walk, run, turn, knockdown and death clips are not measured: the engine moves the creature during them. The
combat steps (ccwalkf, ccwalkb, ccwalkl, ccwalkr) play when a creature shifts its position in a fight, so they are
measured too: their feet may travel and the body may clear the ground by up to 3 cm or 1% of the creature's height,
but a hop or a dip below the ground fails. A step also fails when its poses are far from the ready stance (snap: more
than 20% of the creature's height, or of half its length if that is more), so a shuffle cannot be a gallop stride
(a model without ready loops is compared with its pause loop; with neither, its steps fail).

Clips are posed at 30 frames a second. A clip too short to give five frames is posed at its own keys as well, so a
dodge that is out and back inside one frame is still measured.

Every creature model that is new, changed, renamed or copied against the base branch must be listed in
CreatureGroundContact.json, so a replaced creature cannot ship unmeasured. The base branch is origin/master, or the
first of master, origin/main, main and origin/HEAD that this checkout has; with none of them the check fails, because
the rule could not run (--base names another branch, --no-changed skips the rule on purpose). A clip that cannot meet a limit is
listed under the model's "allow" with the measured value it may reach and the reason. A part that rests on the
ground without being a foot, such as a tail that sweeps it, is named by its bones under the model's "dragging".
A creature with no feet at all (a snake, a slug) gives the reason under "no_feet"; only its sink is measured.
Any other model must have a foot the check can find on the ground in its rest pose, or it fails.

A creature whose appearance.2da row has model type F plays the humanoid clips (pause1, 1hslashl, dodges and
the rest) instead of the creature clips, so those are the ones measured for it.

Such a creature also carries a holding layer while it holds something: plpause1 for a polearm, two-handed or double
weapon, xbowr for a rifle, torchl for a torch, and walk_/run_ swordr, swordl, shieldl or bowl while it moves with a
sword, shield or bow (sw_nohold stands in for plpause1 during named playback, sw_case_side for torchl with a briefcase).
The client plays the layer over every other clip, the walk and run included, and it overrides every node the layer keys.
So for these models:

  hold   a holding layer keys a foot (a bone that carries skin touching the ground at rest) or a node between a foot
         and the node all the feet hang from (a shin, a thigh): the legs freeze while the creature glides along. A
         layer keys the arm that holds, like the stock a_ba layers do

The manifest stores the SHA-256 of each model as it was last measured clean (the model file, followed by the
entry's "allow", "dragging" and "no_feet" settings when it has any), and the number of the rules it was measured
under (RULES below). A model that still has that hash is not measured again; a model whose file or settings
changed is measured, and after it passes its new hash must be stored with --record.

  python tools/CheckCreatureGroundContact.py                 check the listed models and the changed-model rule
  python tools/CheckCreatureGroundContact.py --record        measure new and changed listed models, store the hashes of the clean ones
  python tools/CheckCreatureGroundContact.py --model c_bat   measure one model, listed or not, and print every clip
  python tools/CheckCreatureGroundContact.py --all           measure every listed model again and print every clip
"""
from __future__ import annotations

import argparse
import shlex
import hashlib
import json
import math
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

HAKS = Path(__file__).resolve().parents[1]
CREATURES = HAKS / "sw_cr_creature"
MANIFEST = Path(__file__).with_name("CreatureGroundContact.json")

STANDING = ("cpause1", "cpause2", "creadyr", "creadyl", "ctaunt", "cconjure1", "ccastout", "ccastoutlp", "cgetmid",
            "cgetmidlp", "cparryl", "cparryr", "cdodgelr", "cdodges", "cdamagel", "cdamager", "cdamages", "cspasm")
ATTACK = ("ccloseh", "cclosel", "creach", "ca1slashl", "ca1slashr", "ca1stab")
# The engine moves the creature during a combat step, so its feet may travel; a hop or a dip still shows.
STEPS = ("ccwalkf", "ccwalkb", "ccwalkl", "ccwalkr")
# The loops a creature stands in, in and out of a fight: neither end of the body may leave the ground in them.
IDLE = ("cpause1", "cpause2", "creadyr", "creadyl")
# A creature whose appearance row has model type F plays the humanoid clips instead, by what it holds.
HOLDS = ("nw", "1h", "2h", "2w", "pl")
HUMANOID_STANDING = (("pause1", "pause2", "plpause1", "taunt", "conjure1", "conjure2", "castout", "castoutlp", "getmid", "getmidlp",
                      "dodgelr", "dodges", "damagel", "damager", "damages", "damageb", "spasm")
                     + tuple(f"{hold}ready{side}" for hold in HOLDS for side in "rl")
                     + tuple(f"{hold}parry{side}" for hold in HOLDS[1:] for side in "lr"))
HUMANOID_ATTACK = (tuple(f"{hold}{strike}" for hold in HOLDS for strike in ("closeh", "closel", "reach", "slashl", "slashr", "slasho", "stab"))
                   + ("nwkickl", "nwkickr", "nwkicks"))
HUMANOID_IDLE = ("pause1", "pause2", "plpause1") + tuple(f"{hold}ready{side}" for hold in HOLDS for side in "rl")
# Layers the client keeps on a creature of model type F while it holds something, over every other clip.
HOLD_LAYERS = (("plpause1", "xbowr", "torchl", "sw_nohold", "sw_case_side", "sw_case_walk", "sw_case_run")
               + tuple(f"{move}_{hold}" for move in ("walk", "run") for hold in ("swordr", "swordl", "shieldl", "bowl")))
APPEARANCE = HAKS / "sw_2da" / "appearance.2da"
FRAMES_PER_SECOND = 30
# A clip too short to give this many frames is posed at its own keys as well, so a move between two frames is seen.
SHORT_CLIP_FRAMES = 5
# Raise this when the measured clips or the limits change: every listed model is then measured again.
RULES = 11


def limits(height: float, length: float) -> dict[str, float]:
    """The most a clip may hover, slide or sink, in metres, for a creature of this size."""
    size = max(height, length / 2)
    return {"hover": max(0.01, 0.004 * height), "slide": max(0.02, 0.008 * length), "sink": max(0.03, 0.02 * height),
            "flash": 0.03 * size, "burst": 0.08 * size}


def spread(points: np.ndarray) -> float:
    return float(np.sqrt((points ** 2).sum(1).mean()))


def pops(frames: list[np.ndarray]) -> dict[str, float]:
    """How far the pose leaves its path and comes straight back, in metres: against the keys next to it (flash) and
    against the keys two away (burst). Half the distance between those two keys is taken off, so a strike that lands
    and stays, or any move that keeps going, scores nothing; only out-and-back counts."""
    out = {}
    for kind, reach in (("flash", 1), ("burst", 2)):
        out[kind] = max((spread(frames[i] - (frames[i - reach] + frames[i + reach]) / 2) - spread(frames[i + reach] - frames[i - reach]) / 2
                         for i in range(reach, len(frames) - reach)), default=0.0)
        out[kind] = max(out[kind], 0.0)
    return out


def quaternion_matrix(q) -> np.ndarray:
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def slerp(a, b, t: float):
    a, b = np.asarray(a, float), np.asarray(b, float)
    dot = float(a @ b)
    if dot < 0:
        b, dot = -b, -dot
    if dot > 0.9995:
        q = a + (b - a) * t
    else:
        angle = math.acos(dot)
        q = (math.sin((1 - t) * angle) * a + math.sin(t * angle) * b) / math.sin(angle)
    return q / np.linalg.norm(q)


class Model:
    """A compiled creature model: skeleton, visible meshes and animation tracks."""

    def __init__(self, data: bytes):
        if data[:4] != b"\0\0\0\0":
            raise ValueError("not a compiled model")
        self.data = data
        self.raw = 12 + self.uint(4)
        self.nodes: dict[str, dict] = {}
        self.order: list[str] = []
        self.meshes: list[dict] = []
        offsets: list[int] = []
        self.walk(self.uint(84), None, self.nodes, self.order, offsets, True)
        self.clips: dict[str, dict] = {}
        animations, count = self.uint(132), self.uint(136)
        for index in range(count):
            animation = 12 + self.uint(12 + animations + index * 4)
            name = data[animation + 8:animation + 72].split(b"\0", 1)[0].decode("ascii", "replace").lower()
            tracks: dict[str, dict] = {}
            self.walk(self.uint(animation + 72), None, tracks, [], [], False)
            self.clips[name] = {"length": struct.unpack_from("<f", data, animation + 112)[0],
                                "tracks": {node: values for node, values in tracks.items() if values.get("position") or values.get("rotation")}}
        self.bind = self.world(None, 0.0)

    def uint(self, offset: int) -> int:
        return struct.unpack_from("<I", self.data, offset)[0]

    def walk(self, pointer: int, parent: str | None, out: dict, order: list, offsets: list, geometry: bool) -> None:
        data, node = self.data, 12 + pointer
        name = data[node + 32:node + 64].split(b"\0", 1)[0].decode("ascii", "replace").lower()
        entry = {"parent": parent, "position": None, "rotation": None}
        keys, count, values = self.uint(node + 84), self.uint(node + 88), self.uint(node + 96)
        for index in range(count):
            kind, rows, times, start, columns = struct.unpack_from("<IHHHB", data, 12 + keys + index * 12)
            if kind not in (8, 20):
                continue
            width = 3 if kind == 8 else 4
            if columns & 15 != width:
                raise ValueError(f"{name}: unsupported key layout for controller {kind}")
            step = width * (3 if columns & 16 else 1)
            stamps = np.array(struct.unpack_from(f"<{rows}f", data, 12 + values + times * 4))
            table = np.array([struct.unpack_from(f"<{width}f", data, 12 + values + (start + row * step) * 4) for row in range(rows)])
            entry["position" if kind == 8 else "rotation"] = (stamps, table)
        if name not in out:
            out[name] = entry
            order.append(name)
        offsets.append(node)
        flags = self.uint(node + 108)
        if geometry and flags & 0x20:
            entry["mesh_at"] = (node, flags)
        children, count = self.uint(node + 72), self.uint(node + 76)
        for index in range(count):
            self.walk(self.uint(12 + children + index * 4), name, out, order, offsets, geometry)
        if geometry and parent is None:
            for item in out.values():
                if "mesh_at" in item:
                    self.read_mesh(item, offsets)

    def read_mesh(self, entry: dict, offsets: list[int]) -> None:
        data = self.data
        node, flags = entry.pop("mesh_at")
        mesh = node + 112 + (92 if flags & 2 else 0) + (216 if flags & 4 else 0) + (68 if flags & 16 else 0)
        count = struct.unpack_from("<H", data, mesh + 448)[0]
        pointer = self.uint(mesh + 444)
        render = self.uint(mesh + 108)
        bitmap = data[mesh + 120:mesh + 184].split(b"\0", 1)[0].decode("ascii", "replace").lower()
        if pointer == 0xFFFFFFFF or not count or not render or bitmap in ("", "null"):
            return
        name = data[node + 32:node + 64].split(b"\0", 1)[0].decode("ascii", "replace").lower()
        verts = np.frombuffer(data, "<f4", count * 3, self.raw + pointer).reshape(-1, 3).astype(float)
        item = {"name": name, "verts": verts, "bones": None}
        if flags & 0x40:
            extra = mesh + 512
            weights = np.frombuffer(data, "<f4", count * 4, self.raw + self.uint(extra + 12)).reshape(-1, 4).astype(float)
            refs = np.frombuffer(data, "<i2", count * 4, self.raw + self.uint(extra + 16)).reshape(-1, 4).astype(int)
            table, size = self.uint(extra + 20), self.uint(extra + 24)
            bone_of_node = struct.unpack_from(f"<{size}h", data, 12 + table)
            names: dict[int, str] = {}
            for index, bone in enumerate(bone_of_node):
                if bone >= 0 and index < len(offsets):
                    at = offsets[index]
                    names[bone] = data[at + 32:at + 64].split(b"\0", 1)[0].decode("ascii", "replace").lower()
            used = sorted({int(b) for b, w in zip(refs.ravel(), weights.ravel()) if w > 0})
            missing = [b for b in used if b not in names]
            if missing:
                raise ValueError(f"{name}: skin weights use bones the model does not name: {missing}")
            weights = np.where(weights > 0, weights, 0.0)
            item["bones"] = ([names.get(b, "") for b in range(max(used) + 1)], refs, weights / np.maximum(weights.sum(1, keepdims=True), 1e-9))
        self.meshes.append(item)

    def key_times(self, clip: str) -> list[float]:
        """Every key time of a clip, over all its nodes."""
        return sorted({float(stamp) for track in self.clips[clip]["tracks"].values() for kind in ("position", "rotation")
                       if track.get(kind) is not None for stamp in track[kind][0]})

    def local(self, clip: str | None, name: str, time: float):
        node = self.nodes[name]
        track = self.clips[clip]["tracks"].get(name, {}) if clip else {}
        out = []
        for kind, default in (("position", np.zeros(3)), ("rotation", np.array([0, 0, 0, 1.0]))):
            keys = track.get(kind) or node[kind]
            if keys is None:
                out.append(default)
                continue
            stamps, table = keys
            if len(stamps) == 1 or time <= stamps[0]:
                out.append(table[0])
            elif time >= stamps[-1]:
                out.append(table[-1])
            else:
                index = int(np.searchsorted(stamps, time, side="right")) - 1
                span = float(stamps[index + 1] - stamps[index]) or 1.0
                part = (time - float(stamps[index])) / span
                out.append(table[index] + (table[index + 1] - table[index]) * part if kind == "position" else slerp(table[index], table[index + 1], part))
        return out[0], out[1]

    def world(self, clip: str | None, time: float) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for name in self.order:
            position, rotation = self.local(clip, name, time)
            matrix = quaternion_matrix(rotation)
            parent = self.nodes[name]["parent"]
            if parent is not None:
                parent_position, parent_matrix = out[parent]
                position, matrix = parent_position + parent_matrix @ position, parent_matrix @ matrix
            out[name] = (np.asarray(position, float), matrix)
        return out

    def skin(self) -> None:
        """Unpack every visible mesh once, in its bones' own frames."""
        self.parts = []
        self.owners: list[str] = []
        for mesh in self.meshes:
            position, matrix = self.bind[mesh["name"]]
            world = mesh["verts"] @ matrix.T + position
            if mesh["bones"] is None:
                self.parts.append((mesh["name"], mesh["verts"], None, None))
                self.owners += [mesh["name"]] * len(mesh["verts"])
                continue
            names, refs, weights = mesh["bones"]
            self.owners += [names[bone] for bone in refs[np.arange(len(refs)), weights.argmax(1)]]
            bone_position = np.array([self.bind[n][0] if n in self.bind else np.zeros(3) for n in names])
            bone_matrix = np.array([self.bind[n][1] if n in self.bind else np.eye(3) for n in names])
            local = np.einsum("nkj,nkji->nki", world[:, None, :] - bone_position[refs], bone_matrix[refs])
            self.parts.append((names, local, refs, weights))

    def pose(self, clip: str | None, time: float) -> np.ndarray:
        world = self.world(clip, time) if clip else self.bind
        out = []
        for names, local, refs, weights in self.parts:
            if refs is None:
                position, matrix = world[names]
                out.append(local @ matrix.T + position)
                continue
            position = np.array([world[n][0] if n in world else np.zeros(3) for n in names])
            matrix = np.array([world[n][1] if n in world else np.eye(3) for n in names])
            out.append(((np.einsum("nkj,nkij->nki", local, matrix[refs]) + position[refs]) * weights[:, :, None]).sum(1))
        return np.vstack(out)


def contact_patches(rest: np.ndarray, ground: float, height: float, length: float) -> list[np.ndarray]:
    """Groups of rest-pose vertices that touch the ground: one per foot, hoof or dragging part."""
    low = np.nonzero(rest[:, 2] < ground + max(0.03, 0.035 * height))[0]
    flat = rest[low, :2]
    label = -np.ones(len(low), int)
    reach = max(0.08, 0.05 * length)
    count = 0
    for start in range(len(low)):
        if label[start] >= 0:
            continue
        label[start] = count
        todo = [start]
        while todo:
            current = todo.pop()
            near = np.nonzero((label < 0) & (np.linalg.norm(flat - flat[current], axis=1) < reach))[0]
            label[near] = count
            todo.extend(near.tolist())
        count += 1
    return [low[label == index] for index in range(count) if (label == index).sum() >= 4]


def body_ends(rest: np.ndarray, patches: list[np.ndarray]) -> list[list[int]]:
    """The feet under the front of the body and the feet under its rear, as lists of patch numbers.

    The ends lie along the body's longer side. Feet that all stand under one spot (a biped's) are one end.
    """
    if not patches:
        return []
    axis = int(np.ptp(rest[:, 1]) > np.ptp(rest[:, 0]))
    along = np.array([rest[patch, axis].mean() for patch in patches])
    if np.ptp(along) < 0.25 * np.ptp(rest[:, axis]):
        return [list(range(len(patches)))]
    middle = (along.max() + along.min()) / 2
    return [[index for index, place in enumerate(along) if place < middle], [index for index, place in enumerate(along) if place >= middle]]


def measure_frames(rest: np.ndarray, frames: list[np.ndarray], owners: list[str] | None = None, dragging: frozenset[str] = frozenset()) -> dict[str, float]:
    """Hover, lift, slide and sink of one clip, from the rest pose and the posed vertices of each frame.

    Skin carried by a bone named in dragging (a tail that sweeps the ground, a belly that rests on it) is not a foot.
    """
    ground = float(rest[:, 2].min())
    height = float(rest[:, 2].max() - ground)
    length = float(max(np.ptp(rest[:, 0]), np.ptp(rest[:, 1])))
    patches = contact_patches(rest, ground, height, length)
    if dragging == EVERY_BONE:
        patches = []
    elif owners and dragging:
        # A part that is nearly all dragging skin is not a foot at all; from a part that mixes the two
        # (a hind foot under an abdomen that rests beside it) only the dragging skin is left out.
        patches = [patch for patch in patches if sum(owners[index] in dragging for index in patch) < 0.9 * len(patch)]
        patches = [np.array([index for index in patch if owners[index] not in dragging], int) for patch in patches]
        patches = [patch for patch in patches if len(patch) >= 4]
    touch = max(0.02, 0.012 * height)
    lowest = np.array([frame[:, 2].min() - ground for frame in frames])
    # A dragging part can stay on the ground while every foot is in the air, so the gap under the body is taken
    # without it, from where the rest of the body stands at rest.
    free = np.array([index for index in range(len(rest)) if owners[index] not in dragging], int) if owners and dragging and dragging != EVERY_BONE else np.zeros(0, int)
    airborne = float(max(frame[free, 2].min() - rest[free, 2].min() for frame in frames)) if len(free) else float(lowest.max())
    hover = lift = slide = 0.0
    if patches:
        gaps = np.array([[frame[patch, 2].min() - ground for patch in patches] for frame in frames])
        hover = float(gaps.min(1).max())
        ends = np.stack([gaps[:, end].min(1) for end in body_ends(rest, patches)], axis=1)
        # One end in the air while the other stands; with both ends up it is a hover, and counted there.
        lift = float(np.where(ends.min(1) <= limits(height, length)["hover"], ends.max(1), 0.0).max())
    for patch in patches:
        travel = np.zeros(2)
        for before, after in zip(frames, frames[1:]):
            down = (after[patch, 2] - ground < touch) & (before[patch, 2] - ground < touch)
            if down.sum() < max(2, 0.15 * len(patch)):  # planted: a real share of the sole is down, not a toe tip on its way in
                travel = np.zeros(2)
                continue
            travel = travel + np.median(after[patch][down, :2] - before[patch][down, :2], axis=0)
            slide = max(slide, float(np.linalg.norm(travel)))
    return {"hover": hover, "lift": lift, "slide": slide, "sink": float(-lowest.min()), "airborne": airborne,
            "height": height, "length": length, "patches": len(patches)}


def sample_times(length: float, keys=()) -> list[float]:
    """The times a clip is posed at: every frame at 30 a second, and for a clip too short to give five frames
    its own key times as well. A dodge that is out and back inside a frame would otherwise be posed at its two ends only."""
    count = max(2, int(round(length * FRAMES_PER_SECOND)) + 1)
    times = {round(length * index / (count - 1), 5) for index in range(count)}
    if count < SHORT_CLIP_FRAMES:
        times |= {round(float(time), 5) for time in keys if 0.0 < time < length}
    return sorted(times) if len(times) > 1 else [0.0, length]


def stance_loop(have) -> str | None:
    """The loop a combat step is compared with: a ready loop, or a pause loop for a model that has no ready loop."""
    return next((loop for loop in ("creadyr", "creadyl", "cpause1", "cpause2") if loop in have), None)


def measure(model: Model, clips=STANDING + ATTACK, dragging: frozenset[str] = frozenset()) -> dict[str, dict[str, float]]:
    model.skin()
    rest = model.pose(None, 0.0)
    out = {}
    for clip in clips:
        if clip not in model.clips:
            continue
        frames = [model.pose(clip, time) for time in sample_times(model.clips[clip]["length"], model.key_times(clip))]
        loop = stance_loop(model.clips) if clip in STEPS else None
        ready = model.pose(loop, 0.0) if loop else None
        out[clip] = step_result(clip, {**measure_frames(rest, frames, model.owners, dragging), **pops(frames)}, ready, frames, dragging != EVERY_BONE)
        if clip in STEPS and ready is None:
            out[clip]["snap"] = math.inf
        if ready_loops(clip):
            stance = [pose for loop in ready_loops(clip, model.clips) for pose in loop_poses(model, loop)]
            out[clip]["cut"] = cut(frames, stance) if stance else math.inf
    return out


def ready_loops(clip: str, have=None) -> tuple[str, ...]:
    """The loops an attack clip starts from and returns to; none for any other clip.

    With the model's clips in have, only loops it has are given: its ready loops, or its pause loops when it
    has no ready loop, because it then stands in those through a fight.
    """
    if clip in ATTACK:
        ready, pause = ("creadyr", "creadyl"), ("cpause1", "cpause2")
    elif clip in HUMANOID_ATTACK:
        ready, pause = (f"{clip[:2]}readyr", f"{clip[:2]}readyl"), ("pause1", "pause2")
    else:
        return ()
    if have is None:
        return ready
    return tuple(loop for loop in ready if loop in have) or tuple(loop for loop in pause if loop in have)


def loop_poses(model: Model, clip: str) -> list[np.ndarray]:
    length = model.clips[clip]["length"]
    count = max(2, int(round(length * 10)) + 1)
    return [model.pose(clip, length * index / (count - 1)) for index in range(count)]


def cut(frames: list[np.ndarray], stance: list[np.ndarray]) -> float:
    """How far the first and the last pose of an attack clip are from the nearest pose of the ready loops, in metres."""
    return max(min(spread(edge - pose) for pose in stance) for edge in (frames[0], frames[-1]))


def step_result(clip: str, result: dict[str, float], ready: np.ndarray | None = None, frames: list[np.ndarray] | None = None,
                feet: bool = True) -> dict[str, float]:
    """A combat step puts down other feet than the ones the rest pose stands on, so its hover is the gap under the whole body
    (less any part named as dragging: a belly that stays down does not make lifted feet stand).

    A creature without feet (a snake, a slug) has no hover in any clip, its steps included: only its sink is measured.

    A step is a shuffle next to the ready stance, never a stride of its own, so a step also has a snap:
    how far its poses are from the ready stance the creature stood in (root mean square over the skin).
    """
    if clip in STEPS:
        if feet:
            result["hover"] = result["airborne"]
        if ready is not None and frames:
            result["snap"] = max(float(np.sqrt(((frame - ready) ** 2).sum(1).mean())) for frame in frames)
    return result


EVERY_BONE = frozenset({"*"})


def humanoid_models() -> set[str]:
    """Models that an appearance row with model type F uses: they play the humanoid clips."""
    lines = APPEARANCE.read_text(encoding="latin-1").splitlines()
    header = lines[2].split()
    race, kind = header.index("RACE") + 1, header.index("MODELTYPE") + 1
    out = set()
    for line in lines[3:]:
        cells = shlex.split(line)
        if len(cells) > max(race, kind) and cells[kind].upper() == "F":
            out.add(cells[race].lower())
    return out


def clips_for(name: str, humanoid: set[str]) -> tuple[str, tuple[str, ...]]:
    return ("humanoid", HUMANOID_STANDING + HUMANOID_ATTACK) if name in humanoid else ("creature", STANDING + ATTACK + STEPS)


def dragging_bones(name: str, entry: dict, problems: list[str]) -> frozenset[str]:
    """Bones whose ground contact is not a foot, from the model's manifest entry."""
    if "no_feet" in entry:
        if not str(entry["no_feet"]).strip():
            problems.append(f"{name}: no_feet needs a reason")
        return EVERY_BONE
    dragging = entry.get("dragging", {})
    if dragging and not str(dragging.get("reason", "")).strip():
        problems.append(f"{name}: dragging parts need a reason")
    return frozenset(bone.lower() for bone in dragging.get("bones", []))


def clip_limits(clip: str, result: dict[str, float]) -> dict[str, float]:
    """The limits of one clip. A combat step is a moving clip: its feet may travel, and its body may clear the ground a little."""
    limit = limits(result["height"], result["length"])
    limit["snap"] = math.inf
    limit["cut"] = 0.03 * max(result["height"], result["length"] / 2)
    limit["lift"] = limit["hover"] if clip in IDLE + HUMANOID_IDLE else math.inf
    if clip in STEPS:
        limit["slide"] = math.inf
        limit["hover"] = max(0.03, 0.01 * result["height"])
        limit["snap"] = 0.2 * max(result["height"], result["length"] / 2)
    return limit


def faults(name: str, results: dict[str, dict[str, float]], allow: dict[str, dict]) -> list[str]:
    out = []
    words = {"hover": "every foot is off the ground at once by", "lift": "the front or the rear feet are off the ground while it stands by", "slide": "a foot slides on the ground by", "sink": "the body sinks into the ground by",
             "snap": "the step snaps away from the ready stance by", "flash": "the pose pops out of the motion for one frame by",
             "burst": "the body goes out and back within four frames by",
             "cut": "the attack starts or ends away from the ready stance by"}
    for clip, result in results.items():
        limit = clip_limits(clip, result)
        allowed = allow.get(clip, {})
        for kind, text in words.items():
            ceiling = max(limit[kind], float(allowed.get(kind, 0.0)))
            if kind in ("cut", "snap") and math.isinf(result.get(kind, 0.0)):
                out.append(f"{name} {clip}: the model has no ready or pause loop to compare the {'start and end of the attack' if kind == 'cut' else 'step'} with")
            elif result.get(kind, 0.0) > ceiling + 1e-4:
                out.append(f"{name} {clip}: {text} {result[kind] * 100:.1f} cm (limit {ceiling * 100:.1f} cm)")
    for clip, allowed in allow.items():
        if not str(allowed.get("reason", "")).strip():
            out.append(f"{name} {clip}: an allowance needs a reason")
        if clip in results and all(results[clip].get(kind, 0.0) <= clip_limits(clip, results[clip])[kind] for kind in words):
            out.append(f"{name} {clip}: the allowance is no longer needed, remove it")
    return out


def leg_nodes(parents: dict[str, str | None], feet: set[str]) -> set[str]:
    """The feet and every node between a foot and the node all the feet hang from (that node itself excluded)."""
    def chain(node: str) -> list[str]:
        out = []
        while node is not None:
            out.append(node)
            node = parents.get(node)
        return out
    chains = [chain(foot) for foot in feet if foot in parents]
    if not chains:
        return set()
    shared = set.intersection(*(set(path) for path in chains))
    return {node for path in chains for node in path if node not in shared}


def foot_bones(model: Model, dragging: frozenset[str]) -> set[str]:
    """The bones that carry the skin a creature stands on in its rest pose."""
    if dragging == EVERY_BONE:
        return set()
    if not hasattr(model, "owners"):
        model.skin()
    rest = model.pose(None, 0.0)
    ground = float(rest[:, 2].min())
    height = float(rest[:, 2].max() - ground)
    length = float(max(np.ptp(rest[:, 0]), np.ptp(rest[:, 1])))
    return {model.owners[index] for patch in contact_patches(rest, ground, height, length) for index in patch} - dragging


def held_legs(name: str, keyed: dict[str, set[str]], legs: set[str]) -> list[str]:
    """A holding layer that keys a leg freezes it under every other clip, the walk and run included."""
    out = []
    for clip in HOLD_LAYERS:
        frozen = sorted(keyed.get(clip, set()) & legs)
        if frozen:
            out.append(f"{name} {clip}: the holding layer keys {', '.join(frozen)}, which the feet hang from, so the legs "
                       f"freeze while the creature walks and runs; key only the holding arm")
    return out


def footless(name: str, results: dict[str, dict[str, float]], dragging: frozenset[str]) -> list[str]:
    """A model that is not declared footless must have a foot the check can find, or its hover, lift and slide are never measured."""
    if dragging == EVERY_BONE or not results or any(result.get("patches") for result in results.values()):
        return []
    return [f"{name}: no foot was found on the ground in the rest pose, so hover, lift and slide cannot be measured: "
            f"put the rest pose on the ground, or give the reason under no_feet"]


BASES = ("origin/master", "master", "origin/main", "main", "origin/HEAD")


def resolves(ref: str) -> bool:
    return not subprocess.run(["git", "-C", str(HAKS), "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}"], capture_output=True).returncode


def base_ref(requested: str | None, exists=resolves) -> str | None:
    """The branch the changed-model rule compares against: the one asked for, or the first usual base this checkout has."""
    return next((ref for ref in ([requested] if requested else BASES) if exists(ref)), None)


def changed_models(base: str) -> set[str]:
    """Creature models added, changed, renamed or copied against the base branch, committed or not."""
    outputs = []
    for arguments in (["diff", "--name-only", "--diff-filter=AMRC", f"{base}...HEAD", "--", "sw_cr_creature"],
                      ["status", "--porcelain", "--", "sw_cr_creature"]):
        result = subprocess.run(["git", "-C", str(HAKS), *arguments], capture_output=True, text=True)
        if result.returncode:
            raise SystemExit(f"git {' '.join(arguments[:2])} failed: {result.stderr.strip()}")
        outputs.append(result.stdout.splitlines())
    return changed_names(*outputs)


def changed_names(diff: list[str], status: list[str]) -> set[str]:
    """Model names from `git diff --name-only` lines (a rename is listed under its new path) and `git status --porcelain` lines."""
    paths = list(diff)
    for line in status:
        if line[:2].strip() and "D" not in line[:2]:
            paths.append(line[3:].split(" -> ")[-1].strip().strip('"'))
    return {Path(path).stem.lower() for path in paths if path.lower().endswith(".mdl")}


def unlisted(base: str | None, requested: str | None, listed: set[str], changed=changed_models, clips=None, humanoid: set[str] | None = None) -> list[str]:
    """The changed-model rule: every new or changed creature model is listed. Without a base branch the rule cannot run, and that fails.

    A creature model is one with any clip the check would measure for it: a creature clip, or a humanoid clip
    when its appearance row has model type F.
    """
    if base is None:
        return [f"no base branch to compare against ({requested or ', '.join(BASES)} not found), so the changed-model rule cannot run: "
                f"pass --base <ref>, or --no-changed to skip the rule on purpose"]
    names = sorted(changed(base) - listed)
    if names and humanoid is None:
        humanoid = humanoid_models()
    return [f"{name}: new or changed creature model is not listed in {MANIFEST.name}"
            for name in names if set((clips or model_clips)(name)) & set(clips_for(name, humanoid)[1])]


def model_clips(name: str) -> tuple[str, ...]:
    """The clips of a compiled model in sw_cr_creature; none for a missing or an ASCII file."""
    path = CREATURES / f"{name}.mdl"
    data = path.read_bytes() if path.exists() else b""
    return tuple(Model(data).clips) if data[:4] == b"\0\0\0\0" and len(data) > 12 else ()


def measured_digest(data: bytes, entry: dict) -> str:
    """The hash a clean measurement is stored under: the model file, and with it the settings of its manifest entry
    that change what is measured or allowed, so an edited allowance or dragging list is checked again."""
    settings = {key: entry[key] for key in ("allow", "dragging", "no_feet") if key in entry}
    return hashlib.sha256(data + (json.dumps(settings, sort_keys=True).encode("utf-8") if settings else b"")).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", action="append", default=[], help="measure this model and print every clip")
    parser.add_argument("--all", action="store_true", help="measure every listed model again and print every clip")
    parser.add_argument("--record", action="store_true", help="store the hash of every listed model that measures clean")
    parser.add_argument("--base", help="branch the changed-model rule compares against (default: origin/master, or the first usual base found)")
    parser.add_argument("--no-changed", action="store_true", help="skip the changed-model rule")
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    listed = {name.lower(): entry for name, entry in manifest["models"].items()}
    names = [name.lower() for name in args.model] or sorted(listed)
    problems: list[str] = []
    measured = recorded = 0
    humanoid = humanoid_models()
    stale = manifest.get("rules") != RULES
    for name in names:
        path = CREATURES / f"{name}.mdl"
        if not path.exists():
            problems.append(f"{name}: listed in {MANIFEST.name} but sw_cr_creature/{name}.mdl does not exist")
            continue
        entry = listed.get(name, {})
        data = path.read_bytes()
        digest = measured_digest(data, entry)
        clip_set, clips = clips_for(name, humanoid)
        current = not stale and entry.get("sha256") == digest and entry.get("clip_set", "creature") == clip_set
        if not (args.model or args.all) and current:
            continue
        found: list[str] = []
        dragging = dragging_bones(name, entry, found)
        model = Model(data)
        results = measure(model, clips, dragging)
        if not results:
            found.append(f"{name}: has none of the {clip_set} clips to measure")
        found += footless(name, results, dragging)
        measured += 1
        if args.model or args.all:
            for clip, result in results.items():
                snap = f"  snap {result['snap'] * 100:6.1f} cm" if "snap" in result else ""
                print(f"{name:18s} {clip:11s} hover {result['hover'] * 100:6.1f} cm  lift {result.get('lift', 0.0) * 100:6.1f} cm  slide {result['slide'] * 100:6.1f} cm  sink {result['sink'] * 100:6.1f} cm"
                      f"  flash {result.get('flash', 0.0) * 100:6.1f} cm  burst {result.get('burst', 0.0) * 100:6.1f} cm  cut {result.get('cut', 0.0) * 100:6.1f} cm{snap}")
        found += faults(name, results, entry.get("allow", {}))
        if clip_set == "humanoid":
            parents = {node: info["parent"] for node, info in model.nodes.items()}
            keyed = {clip: set(model.clips[clip]["tracks"]) for clip in HOLD_LAYERS if clip in model.clips}
            found += held_legs(name, keyed, leg_nodes(parents, foot_bones(model, dragging)))
        if not found and name in listed and not current:
            if args.record:
                entry["sha256"] = digest
                entry.pop("clip_set", None)
                if clip_set != "creature":
                    entry["clip_set"] = clip_set
                recorded += 1
            elif not args.model:
                found.append(f"{name}: changed since it was last measured and measures clean; store its hash with --record")
        problems += found
    if args.record and stale and not args.model and not problems:
        manifest = {"rules": RULES, "models": manifest["models"]}
        recorded = recorded or len(names)
    if recorded:
        MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    if not args.model and not args.no_changed:
        problems += unlisted(base_ref(args.base), args.base, set(listed))
    for problem in problems:
        print(problem)
    print(f"{len(names)} creature models listed, {measured} measured, {recorded} recorded, {len(problems)} problems")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
