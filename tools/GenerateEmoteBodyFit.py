#!/usr/bin/env python3
"""Refit the custom emote clips so each fitted playable body's hands land where the male human's do.

The emote clips (`custom<N>start/lp/end`, played by the `/crossarms`, `/think`, `/kneel` ... chat
commands and the Emotes window) were authored on the male human (`pmh0`) and live only in his
banks, so every other body plays his joint rotations on its own skeleton. A female human's
shoulders are 6 cm narrower a side and 4.5 cm lower, and her head sits 9 cm lower, so the same
rotations leave her crossed arms hanging in front of her chest, her praying hands inside each
other and her facepalm in front of her nose. The male Dwarf, Half-Orc and Droid bodies (Ugnaught
and Ewok, Cathar, Droid) miss by as much, and the male Elf body (Bothan, Wookiee, Rodian) by up to 5 cm.

For each body this writes a small animation bank, spliced below the body's violin bank (below its
rifle bank where it has no violin bank), holding a copy of every emote clip the body inherited
from the male banks, with both arms re-solved:

* The reference palm centre (the hand mesh's centre) is located on the reference's own body: for
  each body part - chest, pelvis, neck, head, thighs, shins, feet and the other arm - as a height
  along the part, a direction around it and a clearance from its surface, read from the default
  part meshes. The same height, direction and clearance on this body's part is where its palm
  belongs. Parts are weighted by how close the reference palm is to them, so a palm on the chin
  follows the head and a palm on the knee follows the thigh.
* A palm far from every part (a pointing arm, a raised fist) keeps this body's own inherited
  position, so free gestures are unchanged.
* Palms near each other (a clap, a prayer, a two-handed grip) keep the reference's offset between
  them, and a palm near the ground keeps its height above it.
* Each arm is then solved by two-bone IK to that palm, keeping this body's own elbow swivel and
  bone lengths. Only the upper arm and forearm rotations change; the hand keeps its inherited
  rotation on the forearm, so wrists bend as authored. Bones are only rotated.

Every other node and track of each clip is the inherited one, bit for bit, and each refitted
joint keeps its inherited key times, so the robe animation banks' copies can be updated in place.
A joint's first key is solved at the clip's start and its last key at the clip's end, so the
poses a clip starts from and settles into are exact even where the upper arm and forearm are
keyed at different times; a joint the clip does not key stays at rest, as it does for the
reference. Clips a body already owns (the female `a_fa_int` waltz and hug) are left alone.

Workflow, from `SWLOR_Haks`:

    python -B tools/GenerateEmoteBodyFit.py --game-data <data>            # ASCII banks
    python -B tools/CompileModels.py --model a_emo_pfh0 ... --game-data <data> --apply
    python -B tools/GenerateEmoteBodyFit.py --game-data <data> --finalize # exact tracks, fitted arms, splice
    python -B tools/GenerateEmoteBodyFit.py --game-data <data> --update-robe-banks [--apply]
    python -B tools/GenerateEmoteBodyFit.py --game-data <data> --check

Banks are regenerated from the compiled models, so no editable source is kept.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import struct

import numpy as np

import GenerateRifleHoldAnimations as rifle

mdl = rifle.mdl
Model = rifle.Model
ROOT = Path(__file__).resolve().parents[1]
REFERENCE = "pmh0"
# Playable female bodies on the normal phenotype (ContentStandards.md, Characters).
BODIES = ("pfh0", "pfe0", "pfd0", "pfo0", "pfz0", "pme0", "pmd0", "pmo0", "pmz0")
# Custom clip number -> emote chat command (EmoteChatCommand.cs in SWLOR_NWN). NWScript's looping
# custom animations 1-20 are constants 21-40 and 21-70 are constants 43-92; 41 and 42 are the mounts.
EMOTES = {
    1: "point", 2: "think", 3: "cower", 4: "crossarms", 5: "jumpforward", 6: "followme", 7: "crouch",
    8: "hangbyhands", 9: "dig", 10: "layonside", 11: "kneel", 12: "layback", 13: "laysitup",
    14: "praystanding", 15: "ypose", 16: "disagree", 17: "pushup", 18: "lounge", 19: "situp",
    20: "jumpingjacks", 21: "squat", 22: "clap", 23: "salute", 24: "facepalm", 26: "wallfoot",
    27: "prisoner", 28: "flex", 29: "dejectedkneel", 30: "jedihandsonback", 31: "laydownfaceforward",
    32: "shrug", 34: "kneeup", 35: "fetal", 36: "layheadonside", 37: "sitspread", 38: "sitcrossed",
    39: "layback", 40: "cheerloud", 41: "shieldwall", 42: "dancehandsup", 44: "smoke", 45: "drink",
    48: "kiss", 49: "waltz", 50: "hug", 51: "push", 52: "paraderest", 53: "bootdance", 54: "playflute",
    55: "playguitar", 57: "pointpistol", 58: "doublelsstance", 59: "classicjedistance",
    60: "onehandedstance", 62: "dualwieldingstance", 63: "dualwieldingstance2",
}
PHASES = ("start", "lp", "end")
BANK_PREFIX = "a_emo_"
SPLICE_PREFIXES = ("a_vio_", "a_rfl_")
BANK_DIRECTORY = "sw_cr_creature"
ARMS = {"l": ("lbicep_g", "lforearm_g", "lhand_g"), "r": ("rbicep_g", "rforearm_g", "rhand_g")}
# The refitted joints. Hands keep their inherited rotation on the forearm.
JOINTS = ARMS["l"][:2] + ARMS["r"][:2]
# Joint -> default body part model suffix (`<body>_<suffix>001`) whose surface the palms are placed against.
SEGMENTS = {
    "torso_g": "chest", "pelvis_g": "pelvis", "neck_g": "neck", "head_g": "head",
    "lthigh_g": "legl", "rthigh_g": "legr", "lshin_g": "shinl", "rshin_g": "shinr",
    "lfoot_g": "footl", "rfoot_g": "footr",
    "lbicep_g": "bicepl", "rbicep_g": "bicepr", "lforearm_g": "forel", "rforearm_g": "forer",
    "lhand_g": "handl", "rhand_g": "handr",
}
REQUIRED_SEGMENTS = ("torso_g", "pelvis_g", "head_g", "lhand_g", "rhand_g")
OUTLINE_HEIGHTS, OUTLINE_ANGLES = 14, 24
SAMPLE_SPACING = 0.012
# Metres. A part's pull on a palm falls off with the palm's clearance from it (CONTACT_RANGE);
# FREE_WEIGHT is the constant pull of the body's own inherited palm position, which wins once
# the palm is clear of every part. PAIR_RANGE and GROUND_RANGE do the same for the other palm
# and the ground.
CONTACT_RANGE = 0.08
FREE_WEIGHT = 0.04
PAIR_RANGE = 0.15
GROUND_RANGE = 0.06
PASSES = 3
REFINE_SWEEPS = 2
ROTATION = 20
TOLERANCE = 1e-6
# Metres a fully keyed arm's palm may sit from its target where a clip starts and settles.
HOLD_TOLERANCE = 0.002


def bank_name(body: str) -> str:
    return BANK_PREFIX + body


def splice_name(body: str) -> str:
    """The body's lowest own bank, which the emote bank goes below: its violin bank, else its rifle bank."""
    for prefix in SPLICE_PREFIXES:
        if (ROOT / BANK_DIRECTORY / f"{prefix}{body}.mdl").is_file():
            return prefix + body
    raise RuntimeError(f"{body} has no violin or rifle bank to splice the emote bank below")


class Library(rifle.Library):
    """Caches parsed ancestors; every body shares most of its chain."""

    def __init__(self, game_data: Path | None):
        super().__init__(game_data)
        self.models: dict[tuple[str, bool], Model] = {}

    def model(self, name: str, clips=True) -> Model:
        key = (name.lower(), clips)
        if key not in self.models:
            self.models[key] = super().model(name, clips)
        return self.models[key]

    def clip(self, root: str, clip: str, start: str | None = None):
        name, seen = start if start is not None else mdl.supermodel(self.data(root)), set()
        while name and name not in seen:
            seen.add(name)
            if self.data(name) is None:
                break
            model = self.model(name)
            if clip in model.clips:
                return name, model
            name = model.parent
        raise KeyError(f"{root}: no model in the supermodel chain defines {clip}")

    def invalidate(self, name: str) -> None:
        self.cache.pop(name.lower(), None)
        for clips in (True, False):
            self.models.pop((name.lower(), clips), None)


def original_parent(library: Library, body: str) -> str:
    """The supermodel the body's splice bank had before this bank was spliced below it."""
    data = library.data(splice_name(body))
    if data is None or not mdl.binary(data):
        raise RuntimeError(f"Expected a compiled {splice_name(body)}")
    parent = mdl.supermodel(data)
    if parent == bank_name(body):
        parent = mdl.supermodel(library.data(parent))
    return parent


def emote_clips(library: Library, body: str) -> list[str]:
    """Emote clips this body inherits from the same model as the reference, in bank order."""
    parent = original_parent(library, body)
    clips = []
    for number in EMOTES:
        for phase in PHASES:
            clip = f"custom{number}{phase}"
            try:
                owner, _ = library.clip(body, clip, parent)
                reference_owner, _ = library.clip(REFERENCE, clip)
            except KeyError:
                continue
            if owner == reference_owner:
                clips.append(clip)
    return sorted(clips)


# ---------------------------------------------------------------- body surfaces
def part_mesh(library: Library, name: str):
    """(vertices, triangles) of a compiled part model in its attachment frame, or None."""
    data = library.data(name)
    if data is None or not mdl.binary(data):
        return None
    base = 12
    raw = base + struct.unpack_from("<I", data, 4)[0]
    uint = lambda offset: struct.unpack_from("<I", data, base + offset)[0]
    vertices, triangles, total = [], [], 0

    def walk(pointer, parent):
        nonlocal total
        controllers = {}
        keys, key_count, values = uint(pointer + 0x54), uint(pointer + 0x58), uint(pointer + 0x60)
        for index in range(key_count):
            kind, rows, _, start, columns = struct.unpack_from("<IHHHB", data, base + keys + index * 12)
            if kind in (8, 20) and rows:
                controllers[kind] = struct.unpack_from(f"<{columns}f", data, base + values + start * 4)
        matrix = parent @ rifle.transform(rifle.quat_matrix(controllers.get(20, (0, 0, 0, 1))),
                                          np.array(controllers.get(8, (0, 0, 0)), float))
        if uint(pointer + 0x6C) & 0x20 and uint(pointer + 0xDC):
            count = struct.unpack_from("<H", data, base + pointer + 0x230)[0]
            local = np.array(struct.unpack_from(f"<{3 * count}f", data, raw + uint(pointer + 0x22C))).reshape(-1, 3)
            vertices.append((matrix[:3, :3] @ local.T).T + matrix[:3, 3])
            faces, face_count = uint(pointer + 0x78), uint(pointer + 0x7C)
            for index in range(face_count):
                corners = struct.unpack_from("<3H", data, base + faces + index * 32 + 26)
                if max(corners) < count:
                    triangles.append(tuple(corner + total for corner in corners))
            total += count
        children, child_count = uint(pointer + 0x48), uint(pointer + 0x4C)
        for index in range(child_count):
            walk(uint(children + 4 * index), matrix)

    walk(uint(0x48), np.eye(4))
    if not vertices or not triangles:
        return None
    return np.vstack(vertices), np.array(triangles, int)


def surface_samples(vertices: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """The vertices plus a regular grid of points across every triangle wider than the spacing."""
    points = [vertices]
    for a, b, c in triangles:
        A, B, C = vertices[a], vertices[b], vertices[c]
        steps = int(max(np.linalg.norm(B - A), np.linalg.norm(C - A), np.linalg.norm(C - B)) / SAMPLE_SPACING)
        if steps < 2:
            continue
        grid = np.array([(i / steps, j / steps) for i in range(steps + 1) for j in range(steps + 1 - i)])
        points.append(A + grid[:, :1] * (B - A) + grid[:, 1:] * (C - A))
    return np.vstack(points)


class Outline:
    """A body part's surface as a radius per height and direction around its joint's Z axis."""

    def __init__(self, vertices: np.ndarray, triangles: np.ndarray):
        points = surface_samples(vertices, triangles)
        self.low, self.high = float(points[:, 2].min()), float(points[:, 2].max())
        self.centre = (points[:, :2].min(0) + points[:, :2].max(0)) / 2
        height = np.clip(((points[:, 2] - self.low) / (self.high - self.low) * OUTLINE_HEIGHTS).astype(int),
                         0, OUTLINE_HEIGHTS - 1)
        offset = points[:, :2] - self.centre
        angle = ((np.arctan2(offset[:, 1], offset[:, 0]) + math.pi) / (2 * math.pi) * OUTLINE_ANGLES).astype(int)
        radius = np.zeros((OUTLINE_HEIGHTS, OUTLINE_ANGLES))
        np.maximum.at(radius, (height, angle % OUTLINE_ANGLES), np.hypot(offset[:, 0], offset[:, 1]))
        self.radius = self._filled(radius)

    @staticmethod
    def _filled(radius: np.ndarray) -> np.ndarray:
        """Cells no surface point reached take the mean of their known neighbours."""
        known = radius > 0
        for _ in range(OUTLINE_HEIGHTS + OUTLINE_ANGLES):
            if known.all():
                break
            total, count = np.zeros_like(radius), np.zeros_like(radius)
            for rows, columns in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                values, valid = np.roll(radius, columns, 1), np.roll(known, columns, 1)
                if rows:
                    values, valid = np.roll(values, rows, 0), np.roll(valid, rows, 0).copy()
                    valid[0 if rows == 1 else -1] = False  # heights do not wrap
                total += np.where(valid, values, 0)
                count += valid
            fill = ~known & (count > 0)
            radius[fill] = total[fill] / count[fill]
            known |= fill
        if not known.all():
            raise ValueError("Body part has no surface")
        return radius

    def at(self, height: float, angle: float) -> float:
        """Bilinear radius at a height from 0 (low) to 1 (high) and a direction in radians."""
        y = min(max(height * OUTLINE_HEIGHTS - 0.5, 0.0), OUTLINE_HEIGHTS - 1.0)
        x = ((angle + math.pi) / (2 * math.pi) * OUTLINE_ANGLES - 0.5) % OUTLINE_ANGLES
        y0, x0 = int(y), int(x) % OUTLINE_ANGLES
        y1, x1 = min(y0 + 1, OUTLINE_HEIGHTS - 1), (x0 + 1) % OUTLINE_ANGLES
        fy, fx = y - y0, x - int(x)
        r = self.radius
        return float((r[y0, x0] * (1 - fx) + r[y0, x1] * fx) * (1 - fy) + (r[y1, x0] * (1 - fx) + r[y1, x1] * fx) * fy)


def correspond(source: Outline, target: Outline, point) -> tuple[np.ndarray, float]:
    """(the matching point on the target part, the source point's clearance from the source part).

    Both points are in their part's joint frame. A point outside the surface keeps its clearance;
    a point inside it keeps its depth as a share of the radius; a point past either end keeps its
    distance past that end.
    """
    span = source.high - source.low
    height = min(max((point[2] - source.low) / span, 0.0), 1.0)
    beyond = point[2] - (source.low + height * span)
    dx, dy = point[0] - source.centre[0], point[1] - source.centre[1]
    radius, angle = math.hypot(dx, dy), math.atan2(dy, dx)
    from_radius, to_radius = source.at(height, angle), target.at(height, angle)
    outside = max(0.0, radius - from_radius)
    placed = to_radius + outside if radius >= from_radius else radius * to_radius / max(from_radius, 1e-6)
    matched = np.array([target.centre[0] + placed * math.cos(angle), target.centre[1] + placed * math.sin(angle),
                        target.low + height * (target.high - target.low) + beyond])
    return matched, math.hypot(outside, beyond)


class Body:
    """A body's skeleton, its default part surfaces and its palm centres."""

    def __init__(self, library: Library, name: str):
        self.name = name
        data = library.data(name)
        if data is None:
            raise RuntimeError(f"Body root {name} is unavailable")
        self.skeleton = rifle.skeleton_nodes(data)
        self.scale = rifle.animation_scale(data)
        joints = {node[0] for node in self.skeleton}
        self.outlines: dict[str, Outline] = {}
        self.palm: dict[str, np.ndarray] = {}
        for joint, part in SEGMENTS.items():
            mesh = part_mesh(library, f"{name}_{part}001") if joint in joints else None
            if mesh is None:
                continue
            self.outlines[joint] = Outline(*mesh)
            if joint in ("lhand_g", "rhand_g"):
                self.palm[joint[0]] = mesh[0].mean(0)
        missing = [joint for joint in REQUIRED_SEGMENTS if joint not in self.outlines]
        if missing:
            raise RuntimeError(f"{name}: missing default body parts for {missing}")

    def rig(self, clip) -> rifle.Rig:
        return rifle.Rig(self.skeleton, clip, self.scale)


# ---------------------------------------------------------------- solving
def solve_arm(rig: rifle.Rig, time: float, side: str, palm_centre: np.ndarray, target: np.ndarray,
              free: tuple[bool, bool], override=None):
    """Local (upper arm, forearm) rotations carrying the palm to the target; and the reach shortfall.

    The hand rides the forearm rigidly, so the arm is two bones: shoulder to elbow and elbow to
    palm centre. `free` says which of the two may turn; the other keeps its pose, which
    `override` can set.
    """
    names = ARMS[side]
    cache = {}
    W1, W2, W3 = (rig.world(name, time, override, cache) for name in names)
    parent = rig.world(rig.nodes[rig.nodes[rig.index[names[0]]][1]][0], time, override, cache)
    S, E0, P0 = W1[:3, 3], W2[:3, 3], W3[:3, :3] @ palm_centre + W3[:3, 3]
    R1, R2, short = W1[:3, :3], W2[:3, :3], 0.0
    if free == (True, True):
        upper, lower = np.linalg.norm(E0 - S), np.linalg.norm(P0 - E0)
        reach = target - S
        distance = float(np.linalg.norm(reach))
        clamped = min(max(distance, abs(upper - lower) + 1e-4), upper + lower - 1e-4)
        direction = reach / distance
        along = (upper * upper - lower * lower + clamped * clamped) / (2 * clamped)
        radius = math.sqrt(max(0.0, upper * upper - along * along))
        pole = (E0 - S) - direction * np.dot(E0 - S, direction)
        if np.linalg.norm(pole) < 1e-6:
            pole = np.cross(direction, np.array([0.0, 0.0, 1.0]))
        pole /= np.linalg.norm(pole)
        E = S + direction * along + pole * radius
        D1 = rifle.rotation_between(E0 - S, E - S)
        D2 = rifle.rotation_between(D1 @ (P0 - E0), S + direction * clamped - E)
        R1, R2, short = D1 @ R1, D2 @ D1 @ R2, distance - clamped
    elif free == (True, False):
        D1 = rifle.rotation_between(P0 - S, target - S)
        R1, R2 = D1 @ R1, D1 @ R2
        short = abs(float(np.linalg.norm(target - S) - np.linalg.norm(P0 - S)))
    elif free == (False, True):
        R2 = rifle.rotation_between(P0 - E0, target - E0) @ R2
        short = abs(float(np.linalg.norm(target - E0) - np.linalg.norm(P0 - E0)))
    return {names[0]: rifle.matrix_quat(parent[:3, :3].T @ R1), names[1]: rifle.matrix_quat(R1.T @ R2)}, short


def fit_pose(reference: Body, body: Body, reference_rig: rifle.Rig, rig: rifle.Rig, time: float, free=None):
    """(arm rotations, per-side detail) placing this body's palms where the reference's sit on its own body.

    `free` maps a side to which of its (upper arm, forearm) may turn; both by default.
    """
    free = free or {"l": (True, True), "r": (True, True)}
    cache = {}
    reference_world = {joint: reference_rig.world(joint, time, None, cache) for joint in reference.outlines}
    reference_palm, own_palm = {}, {}
    for side in "lr":
        hand = reference_rig.world(f"{side}hand_g", time, None, cache)
        reference_palm[side] = hand[:3, :3] @ reference.palm[side] + hand[:3, 3]
        hand = rig.world(f"{side}hand_g", time)
        own_palm[side] = hand[:3, :3] @ body.palm[side] + hand[:3, 3]
    inverse = {joint: np.linalg.inv(matrix) for joint, matrix in reference_world.items()}
    rotations, detail, override = {}, {}, {}
    for _ in range(PASSES):
        # Later passes place a palm against the other arm where the previous pass left it.
        cache = {}
        world = {joint: rig.world(joint, time, override, cache) for joint in body.outlines}
        targets = {}
        for side in "lr":
            total, weight = own_palm[side] * FREE_WEIGHT, FREE_WEIGHT
            for joint in reference.outlines:
                if joint in ARMS[side] or joint not in body.outlines:
                    continue
                local = inverse[joint] @ np.append(reference_palm[side], 1.0)
                matched, clearance = correspond(reference.outlines[joint], body.outlines[joint], local[:3])
                pull = math.exp(-(clearance / CONTACT_RANGE) ** 2)
                total = total + pull * (world[joint][:3, :3] @ matched + world[joint][:3, 3])
                weight += pull
            target = total / weight
            pull = math.exp(-(max(0.0, reference_palm[side][2]) / GROUND_RANGE) ** 2)
            target[2] += pull * (reference_palm[side][2] - target[2])
            targets[side] = target
        apart = reference_palm["l"] - reference_palm["r"]
        pull = math.exp(-(float(np.linalg.norm(apart)) / PAIR_RANGE) ** 2)
        middle = (targets["l"] + targets["r"]) / 2
        targets["l"] = targets["l"] + pull * (middle + apart / 2 - targets["l"])
        targets["r"] = targets["r"] + pull * (middle - apart / 2 - targets["r"])
        rotations, override = {}, {}
        for side in "lr":
            solved, short = solve_arm(rig, time, side, body.palm[side], targets[side], free[side])
            rotations.update(solved)
            override.update({name: {"rotation": value} for name, value in solved.items()})
            detail[side] = dict(move=float(np.linalg.norm(targets[side] - own_palm[side])), short=float(short),
                                target=targets[side])
    return rotations, detail


def rotation_tracks(clip) -> dict[str, tuple]:
    """Each refitted joint's inherited rotation track, (times, values), in a clip."""
    return {name: controllers[ROTATION] for name, _, _, controllers, _ in clip[1]
            if name in JOINTS and ROTATION in controllers}


def solve_times(times, length: float, phase: str) -> list[float]:
    """The clip time each key of a track is solved at.

    A key is solved at its own time, except that the first key holds from the clip's start and
    the last key to the clip's end. A track's only key holds the whole clip, so it takes the
    pose the clip exists for: where a transition into the emote ends, or one out of it begins.
    """
    if len(times) == 1:
        return [length if phase == "start" else 0.0]
    solved = [float(time) for time in times]
    solved[0], solved[-1] = 0.0, max(solved[-1], length)
    return solved


def clip_phase(clip: str) -> str:
    return next(phase for phase in PHASES if clip.endswith(phase))


def refine_between_keys(body: Body, rig: rifle.Rig, tracks: dict, solved_at: dict, poses: dict, free: dict) -> None:
    """Re-aim a key whose partner joint is not keyed at the same time.

    A whole solve turns the upper arm and forearm together. Where only one of them has a key,
    the other is between two of its own keys, so the lone joint is turned again to carry the
    palm as near the target as it can from where its partner really is.
    """
    for _ in range(REFINE_SWEEPS):
        for side in "lr":
            if free[side] != (True, True):
                continue
            for index, name in enumerate(ARMS[side][:2]):
                partner = ARMS[side][1 - index]
                times, rows = tracks[name]
                shared = {time for time, at in zip(tracks[partner][0], solved_at[partner]) if time == at}
                for key in range(1, len(times) - 1):
                    time = float(times[key])
                    if times[key] in shared:
                        continue
                    held = {partner: {"rotation": rifle.sample(tracks[partner], time, True)},
                            name: {"rotation": rows[key]}}
                    alone = (index == 0, index == 1)
                    solved, _ = solve_arm(rig, time, side, body.palm[side], poses[time][1][side]["target"], alone, held)
                    value = np.asarray(solved[name], float)
                    rows[key] = -value if float(np.dot(rows[key - 1], value)) < 0 else value


def solve_clip(library: Library, reference: Body, body: Body, clip: str) -> dict:
    """Fitted upper arm and forearm rotations at each joint's inherited key times."""
    owner, source = library.clip(body.name, clip, original_parent(library, body.name))
    _, reference_source = library.clip(REFERENCE, clip)
    length = float(source.clips[clip][0])
    inherited = rotation_tracks(source.clips[clip])
    free = {side: tuple(name in inherited for name in ARMS[side][:2]) for side in "lr"}
    reference_rig, rig = reference.rig(reference_source.clips[clip]), body.rig(source.clips[clip])
    poses, tracks, solved_at = {}, {}, {}
    for name, (times, _) in inherited.items():
        rows, previous = [], None
        solved_at[name] = solve_times(times, length, clip_phase(clip))
        for time in solved_at[name]:
            if time not in poses:
                poses[time] = fit_pose(reference, body, reference_rig, rig, time, free)
            value = np.asarray(poses[time][0][name], float)
            if previous is not None and float(np.dot(previous, value)) < 0:
                value = -value  # keep the engine's interpolation on the short path
            previous = value
            rows.append(value)
        tracks[name] = (tuple(times), rows)
    refine_between_keys(body, rig, tracks, solved_at, poses, free)
    # Times at which a fully keyed arm holds one whole solve: both joints' keys there came from it.
    holds = {}
    for side in "lr":
        if free[side] != (True, True):
            continue
        for time, key in ((0.0, 0), (length, -1)):
            if all(solved_at[name][key] == time for name in ARMS[side][:2]):
                holds.setdefault(time, {})[side] = poses[time][1][side]
    tracks = {name: (times, [tuple(struct.unpack("<4f", struct.pack("<4f", *row))) for row in rows])
              for name, (times, rows) in tracks.items()}
    move = max((detail[side]["move"] for _, detail in poses.values() for side in "lr" if any(free[side])), default=0.0)
    short = max((detail[side]["short"] for _, detail in poses.values() for side in "lr" if free[side] == (True, True)),
                default=0.0)
    return dict(body=body.name, clip=clip, owner=owner, source=source, tracks=tracks, move=move, short=short,
                free=free, holds=holds)


def solve_body(library: Library, body: str, reference: Body | None = None) -> list[dict]:
    reference = reference or Body(library, REFERENCE)
    fitted = Body(library, body)
    return [solve_clip(library, reference, fitted, clip) for clip in emote_clips(library, body)]


# ---------------------------------------------------------------- emission
def bank_source(library: Library, body: str) -> str:
    """An ASCII bank repeating every fitted clip as inherited; `--finalize` writes the fitted arms."""
    bank, parent = bank_name(body), original_parent(library, body)
    results = []
    for clip in emote_clips(library, body):
        owner, source = library.clip(body, clip, parent)
        results.append(dict(clip=clip, owner=owner, source=source, tracks={}))
    # Not the authored-animation header: CompileModels.py would keep an ASCII copy in model_sources.
    lines = [f"# SWLOR emote body fit bank {bank}", f"newmodel {bank}", f"setsupermodel {bank} {parent}",
             "classification character", "setanimationscale 1", f"beginmodelgeom {bank}"]
    lines += rifle.geometry_lines(rifle.bank_geometry(library.model(parent, False), results), bank)
    lines.append(f"endmodelgeom {bank}")
    for result in results:
        lines += rifle.clip_lines(result, bank)
    lines.append(f"donemodel {bank}")
    return "\n".join(lines) + "\n"


def fitted_bank(library: Library, body: str, results: list[dict]) -> bytes:
    """The compiled bank with every inherited part ID and float restored and the fitted arms written.

    The engine maps clip tracks to the wearer's joints by native part ID, the compiler numbers
    this bank's joints against its own parent, and its axis-angle conversion moves quaternions
    by a float ULP; robe banks compare their copies with these tracks exactly.
    """
    data = bytearray(library.data(bank_name(body)))
    bank = Model(bytes(data))
    if set(bank.clips) != {result["clip"] for result in results}:
        raise ValueError(f"{bank_name(body)}: compiled clip inventory differs from the fitted clips")
    for result in results:
        clip, source = result["clip"], result["source"]
        ours, theirs = bank.clips[clip][1][1:], source.clips[clip][1][1:]
        if [(n[0], n[1]) for n in ours] != [(n[0], n[1]) for n in theirs]:
            raise ValueError(f"{bank_name(body)}/{clip}: compiled nodes differ from the inherited clip")
        for (name, _, _, _, offset), (_, _, part, _, source_offset) in zip(ours, theirs):
            struct.pack_into("<i", data, offset + 28, part)
            inherited = {row[0]: row for row in rifle.raw_controllers(source.data, source_offset)}
            compiled = rifle.raw_controllers(data, offset)
            if {row[0] for row in compiled} != set(inherited):
                raise ValueError(f"{bank_name(body)}/{clip}/{name}: compiled controllers differ from the inherited clip")
            for kind, rows, times, values, columns, _ in compiled:
                _, source_rows, source_times, source_values, source_columns, _ = inherited[kind]
                if (rows, columns) != (source_rows, source_columns):
                    raise ValueError(f"{bank_name(body)}/{clip}/{name}: controller layout changed")
                data[times:times + rows * 4] = source.data[source_times:source_times + rows * 4]
                if kind == ROTATION and name in result["tracks"]:
                    fitted = result["tracks"][name][1]
                    if len(fitted) != rows:
                        raise ValueError(f"{bank_name(body)}/{clip}/{name}: fitted key count changed")
                    data[values:values + rows * 16] = b"".join(struct.pack("<4f", *row) for row in fitted)
                else:
                    data[values:values + rows * columns * 4] = source.data[source_values:source_values + rows * columns * 4]
    return bytes(data)


def spliced(data: bytes, parent: str) -> bytes:
    """A compiled model with only its supermodel name changed."""
    result = bytearray(data)
    result[180:244] = parent.encode("ascii").ljust(64, b"\0")
    return bytes(result)


def generate(library: Library, bodies, output: Path | None) -> None:
    for body in bodies:
        path = ROOT / BANK_DIRECTORY / f"{bank_name(body)}.mdl"
        destination = output / path.relative_to(ROOT) if output else path
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(bank_source(library, body).encode("ascii"))
        print(f"wrote {destination} ({len(emote_clips(library, body))} clips below {original_parent(library, body)})",
              flush=True)


def finalize(library: Library, bodies) -> None:
    reference = Body(library, REFERENCE)
    for body in bodies:
        path = ROOT / BANK_DIRECTORY / f"{bank_name(body)}.mdl"
        if not mdl.binary(path.read_bytes()):
            raise RuntimeError(f"Compile {path.name} with CompileModels.py --apply before finalizing")
        results = solve_body(library, body, reference)
        path.write_bytes(fitted_bank(library, body, results))
        library.invalidate(bank_name(body))
        above = ROOT / BANK_DIRECTORY / f"{splice_name(body)}.mdl"
        above.write_bytes(spliced(above.read_bytes(), bank_name(body)))
        library.invalidate(splice_name(body))
        worst = max(results, key=lambda result: result["move"])
        short = max(results, key=lambda result: result["short"])
        print(f"finalized {path.name}: {len(results)} clips, largest palm move {worst['move'] * 100:.1f} cm "
              f"({worst['clip']}), largest reach shortfall {short['short'] * 1000:.1f} mm ({short['clip']})", flush=True)


# ---------------------------------------------------------------- verification
def joint_rotations(data: bytes, clips=None) -> dict[str, dict[str, tuple[int, int, int]]]:
    """clip -> joint -> (rows, time offset, value offset) of the refitted joints' rotation tracks in a compiled model."""
    result = {}
    for clip, (_, nodes) in Model(bytes(data)).clips.items():
        if clips is not None and clip not in clips:
            continue
        tracks = result.setdefault(clip, {})
        for name, _, _, _, offset in nodes:
            if name not in JOINTS:
                continue
            for kind, rows, times, values, columns, _ in rifle.raw_controllers(data, offset):
                if kind == ROTATION:
                    if columns != 4:
                        raise ValueError(f"{clip}/{name}: unsupported rotation layout")
                    tracks[name] = (rows, times, values)
    return result


def changed_tracks(library: Library, body: str) -> dict[str, dict[str, tuple]]:
    """clip -> joint -> (inherited, fitted) rotation tracks, after proving nothing else differs."""
    bank = library.model(bank_name(body))
    parent = original_parent(library, body)
    if mdl.supermodel(library.data(splice_name(body))) != bank_name(body) or bank.parent != parent:
        raise ValueError(f"{body}: the emote bank is not spliced below {splice_name(body)}")
    if set(bank.clips) != set(emote_clips(library, body)):
        raise ValueError(f"{bank_name(body)}: unexpected clip inventory")
    changes: dict[str, dict[str, tuple]] = {}
    for clip in sorted(bank.clips):
        _, source = library.clip(body, clip, parent)
        if rifle.animation_header(bank.data, clip) != rifle.animation_header(source.data, clip):
            raise ValueError(f"{bank_name(body)}/{clip}: clip header changed")
        ours, theirs = bank.clips[clip][1][1:], source.clips[clip][1][1:]
        if [node[:3] for node in ours] != [node[:3] for node in theirs]:
            raise ValueError(f"{bank_name(body)}/{clip}: node binding changed")
        for (name, _, _, after, _), (_, _, _, before, _) in zip(ours, theirs):
            if after.keys() != before.keys():
                raise ValueError(f"{bank_name(body)}/{clip}/{name}: controllers changed")
            for kind in after:
                if after[kind] == before[kind]:
                    continue
                if kind != ROTATION or name not in JOINTS or after[kind][0] != before[kind][0]:
                    raise ValueError(f"{bank_name(body)}/{clip}/{name}: a protected track changed")
                changes.setdefault(clip, {})[name] = (before[kind], after[kind])
    return changes


def check(library: Library, bodies) -> None:
    """The installed banks are exactly what this tool generates, change only arm rotations and reach their targets."""
    reference = Body(library, REFERENCE)
    for body in bodies:
        changes = changed_tracks(library, body)
        bank = library.model(bank_name(body))
        fitted = Body(library, body)
        worst = 0.0
        for result in solve_body(library, body, reference):
            clip = result["clip"]
            installed = rotation_tracks(bank.clips[clip])
            if installed.keys() != result["tracks"].keys():
                raise ValueError(f"{bank_name(body)}/{clip}: installed arm tracks differ from the generated fit")
            for name, (times, rows) in result["tracks"].items():
                if installed[name][0] != times or np.abs(np.array(installed[name][1]) - np.array(rows)).max() > TOLERANCE:
                    raise ValueError(f"{bank_name(body)}/{clip}/{name}: installed rotations are not the generated fit")
            # Where a clip starts and settles, each fully keyed arm's palm is on its target.
            rig = fitted.rig(bank.clips[clip])
            for time, sides in result["holds"].items():
                for side, detail in sides.items():
                    hand = rig.world(f"{side}hand_g", time)
                    palm = hand[:3, :3] @ fitted.palm[side] + hand[:3, 3]
                    error = float(np.linalg.norm(palm - detail["target"])) - max(0.0, detail["short"])
                    if error > HOLD_TOLERANCE:
                        raise ValueError(f"{bank_name(body)}/{clip}: {side} palm is {error * 1000:.1f} mm off its target at {time}")
                    worst = max(worst, error)
        print(f"{body}: {len(bank.clips)} clips, {sum(len(joints) for joints in changes.values())} arm rotation tracks "
              f"refit, held palms within {worst * 1000:.2f} mm of their targets", flush=True)


# ---------------------------------------------------------------- robe banks
def copy_joint_rotations(bridge: bytearray, changes: dict[str, dict[str, tuple]], where: str) -> int:
    """Replace a robe bank's copy of the fitted arm rotations, in place; returns the tracks that changed."""
    count = 0
    copies = joint_rotations(bridge, set(changes))
    for clip, joints in sorted(changes.items()):
        ours = copies[clip]
        for name, ((old_times, old_rows), (_, new_rows)) in sorted(joints.items()):
            if name not in ours:
                raise ValueError(f"{where}/{clip}/{name}: the robe copy has no rotation track")
            rows, times, values = ours[name]
            if rows != len(old_rows) or struct.unpack_from(f"<{rows}f", bridge, times) != tuple(old_times):
                raise ValueError(f"{where}/{clip}/{name}: the robe copy keys this joint differently")
            current = np.frombuffer(bytes(bridge[values:values + rows * 16]), "<f4")
            replacement = np.array(new_rows, "<f4").reshape(-1)
            if np.abs(current - replacement).max() <= TOLERANCE:
                continue  # already carried over
            if np.abs(current - np.array(old_rows, "<f4").reshape(-1)).max() > TOLERANCE:
                raise ValueError(f"{where}/{clip}/{name}: the robe copy is not the inherited clip's")
            bridge[values:values + rows * 16] = replacement.tobytes()
            count += 1
    return count


def restore_joint_rotations(restored: bytearray, before: bytes, revision: dict) -> bool:
    """Put a baseline robe bank's arm rotations back for `ExtendRobeAnimations.base_bank_preserved`."""
    wanted = set(revision["clips"])
    current, baseline = joint_rotations(restored, wanted), joint_rotations(before, wanted)
    if current.keys() != baseline.keys():
        return False
    for clip, old in baseline.items():
        ours = current[clip]
        if ours.keys() != old.keys():
            return False
        for name in revision["joints"]:
            if name not in old:
                continue
            (rows, _, values), (old_rows, _, old_values) = ours[name], old[name]
            if rows != old_rows:
                return False
            restored[values:values + rows * 16] = before[old_values:old_values + rows * 16]
    return True


def update_robe_banks(library: Library, bodies, apply: bool) -> None:
    """Carry the fitted arms into the robe animation banks' copies and record the new hashes."""
    import hashlib
    import json

    import GenerateRobeRgbModels as generator
    import RobeAnimationBanks as banks

    manifest_path = ROOT / "tools" / "RobeRgbModels.json"
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    active = generator.fresh_active_models()
    bases: dict[str, set[str]] = {}
    for key, head in manifest["animation_bridges"].items():
        bases.setdefault(head, set()).add(key.split("/")[0])
    outputs, records, clips = {}, {}, set()
    for head, record in sorted(manifest["animation_bank_sets"].items()):
        body = next(iter(bases.get(head, ())), None)
        if len(bases.get(head, ())) != 1 or body not in bodies:
            continue
        changes = changed_tracks(library, body)
        bridge = bytearray(generator.owned_animation_bytes(head, manifest, active))
        present = set(Model(bytes(bridge)).clips)
        tracks = copy_joint_rotations(bridge, {clip: joints for clip, joints in changes.items() if clip in present}, head)
        clips.update(changes)
        if not tracks:
            continue
        parts = banks.split(bytes(bridge))
        if list(parts) != record["parts"]:
            raise ValueError(f"{head}: the update changed the bank layout")
        for name, part in parts.items():
            path = ROOT / generator.model_directory(name) / f"{name}.mdl"
            if path.read_bytes() != part:
                outputs[path] = (path.read_bytes(), part)
        records[head] = {**record, "source_sha256": hashlib.sha256(bytes(bridge)).hexdigest()}
        print(f"{head}: {tracks} arm rotation tracks follow {bank_name(body)}", flush=True)
    if apply:
        if manifest_path.read_bytes() != manifest_bytes or any(
                path.read_bytes() != old for path, (old, _) in outputs.items()):
            raise ValueError("Robe assets changed during validation")
        for path, (_, new) in outputs.items():
            path.write_bytes(new)
            manifest["files"][path.relative_to(ROOT).as_posix()] = hashlib.sha256(new).hexdigest()
        manifest["animation_bank_sets"].update(records)
        for head, record in records.items():
            # Keep the robe generator's build cache valid for the updated bridge.
            if head in manifest.get("model_builds", {}):
                manifest["model_builds"][head]["binarySha256"] = record["source_sha256"]
        # The robe catalog records the body banks a wearer inherits and the tools it trusts.
        # Every fitted body's pair is recorded, also a body with no robe bank set (the male Droid), so the
        # manifest check notices a splice bank that no longer inherits its emote bank.
        tracked = [f"{BANK_DIRECTORY}/{name}.mdl" for body in bodies for name in (splice_name(body), bank_name(body))]
        for relative in tracked + ["tools/ExtendRobeAnimations.py"]:
            if relative in manifest["files"] or relative in tracked:
                manifest["files"][relative] = generator.file_digest(ROOT / relative)
                if relative in manifest.get("validation_tool_files", {}):
                    manifest["validation_tool_files"][relative] = manifest["files"][relative]
        # Extension layers pin the base banks to a baseline revision; tell that check which tracks moved since.
        revision = {"clips": sorted(clips), "joints": list(JOINTS), "tool": "GenerateEmoteBodyFit.py --update-robe-banks"}
        for extension in manifest.get("animation_extensions", [])[-1:]:
            revisions = extension.setdefault("base_rotation_revisions", [])
            revisions[:] = [entry for entry in revisions if entry.get("tool") != revision["tool"]] + [revision]
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"{'Applied' if apply else 'Validated'} {len(outputs)} robe bank files in {len(records)} bank sets")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--game-data", type=Path, required=True, help="Installed EE data directory for stock banks and parts")
    parser.add_argument("--body", action="append", choices=BODIES, help="Only these bodies (default: every fitted body)")
    parser.add_argument("--output", type=Path, help="Write ASCII banks into this staging directory instead of the HAK folders")
    parser.add_argument("--finalize", action="store_true",
                        help="After CompileModels.py --apply: restore inherited tracks, write the fitted arms, splice the banks")
    parser.add_argument("--update-robe-banks", action="store_true",
                        help="After --finalize: copy the fitted arms into the robe animation banks")
    parser.add_argument("--apply", action="store_true", help="With --update-robe-banks: write the banks and the robe manifest")
    parser.add_argument("--check", action="store_true", help="Verify the installed banks against a fresh solve")
    args = parser.parse_args()
    library = Library(args.game_data)
    bodies = tuple(args.body or BODIES)
    if args.finalize:
        finalize(library, bodies)
    elif args.update_robe_banks:
        update_robe_banks(library, bodies, args.apply)
    elif args.check:
        check(library, bodies)
    else:
        generate(library, bodies, args.output)


if __name__ == "__main__":
    main()
