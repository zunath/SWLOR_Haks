#!/usr/bin/env python3
"""Retarget the rifle hold clips so every playable body supports rifles under the barrel,
and the one-pistol shot (`bowshot`) so every body's support hand cups the firing fist.

A rifle hangs from the firing hand's weapon hook (`rhand`), so one rigid model can
sit correctly only for the hands it was fitted to. Every body plays the same
`xbowr` (idle), `xbowrdy` (ready) and `xbowshot` (attack) clips, and each body's own
arm lengths and hand meshes put its support hand somewhere else on the weapon: the
female human's lands about 4 cm low, the male half-orc's about 11 cm up the barrel.
Rifles are fitted to the male human (`pmh0`). His stock clips leave the open support
palm about 6 cm beside the barrel, touching it only with the fingertips, so the target
is his palm moved by `SUPPORT_OFFSETS` in weapon space until it sits centred under the
barrel. The male human gets a bank like every other body.

The pistol shot is the same problem with a one-handed weapon: the clip brings the
support hand to the male human's fist, so narrower female shoulders carry it past the
fist (the forearms cross) and the female dwarf and half-orc frames leave it beside the
pistol. Its target is the male human's support palm unmoved (`SUPPORT_OFFSETS`), and it
follows each body's pistol move (`PISTOL_MOVES`) rather than the rifle move.

For each body this writes a small animation bank, spliced between the body
root and the supermodel it inherited from, holding only those four clips: every
node and track of the clip the body resolved before, copied from the compiled data, with the
support arm re-solved by two-bone IK so the support palm reaches the target
contact on the weapon, keeping this body's own palm orientation. Bones are only
rotated; bone lengths stay the wearer's own.

The weapon hook keeps its inherited tracks. Robe bridges share one garment `rhand`
joint only while every robe family sees the same hook motion; keying it splits that
joint and changes every robe root's skeleton. The server seats the rifle in each
body's firing hand instead, by moving the held item (`WeaponHandFit` in SWLOR_NWN),
and the support palm follows the rifle by the same amount: `WEAPON_MOVES`.

Banks are emitted as ASCII into `sw_cr_creature`; compile them with
`CompileModels.py --model <bank> --game-data <data> --apply`, then rerun this tool
with `--finalize` to restore the exact inherited part IDs and floats in every copied track. Compiled
body roots are re-pointed at their bank in place. ASCII roots (the stock large
phenotypes, `pmd0`, SWLOR's `pfd2`) are written against their original supermodel,
compiled in the same CompileModels.py run, then re-pointed by `--finalize`, so every
native part ID matches the original compile. Robe animation banks carry their own
copies of these clips: after `--finalize`, rerun this tool with `--update-robe-banks
--baseline <git revision of the banks the robes were last built against>` and then with
`--apply` added. It rewrites only the support arm's rotation values in those copies and
the hashes in `RobeRgbModels.json`; `GenerateRobeRgbModels.py --update-animation`
rebuilds whole bridges and no longer fits the split robe banks. Banks are regenerated
from the compiled models, so no editable source is kept.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import re
import struct

import numpy as np

import CompileModels as mdl
import GenerateTintMapAssets as tint
from RobePoseAudit import Model

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = "pmh0"
# Weapon-space move (metres) of the reference support palm from its stock place to centred
# under the barrel axis (x = -0.5 cm), seated about 7 mm into the median fitted fore-end
# underside so the fingers wrap it. The stock idle leaves the open palm 4.5 cm left of the
# axis, touching only with the fingertips; idle also slides 4 cm back towards the stock so
# every body's arm reaches. The stock ready and attack poses hold the heel of the palm
# 8 cm right of the axis. See RifleModelImport.md.
SUPPORT_OFFSETS = {
    "xbowr": np.array([0.0454, -0.007, 0.04]),
    "xbowrdy": np.array([-0.0787, -0.0136, 0.0]),
    "xbowshot": np.array([-0.0787, -0.0136, 0.0]),
    # The one-pistol shot (the server's `PistolAnimationRemap`) cups the firing fist with the
    # support hand exactly where the male human's sits; narrower female shoulders otherwise
    # carry the support hand past the fist so the forearms cross.
    "bowshot": np.zeros(3),
}
# Weapon-space move (metres) the server gives a rifle held by each body so its handle sits
# in that body's firing hand: `WeaponHandFit.RifleMove` of the body's right-hand entry in
# SWLOR_NWN's `WeaponHandFitCatalog.Bodies`. The support target moves with the rifle. Bodies
# that are not listed (the male human and the large phenotypes) get no move. In SWLOR_NWN,
# `python tools/WeaponGripFit.py check` fails when this table and the catalog disagree.
WEAPON_MOVES = {
    "pfh0": (0.0059, -0.0043, 0.0069),
    "pme0": (-0.0052, 0.0016, -0.0018),
    "pfe0": (-0.0022, 0.0050, -0.0089),
    "pmd0": (0.0034, -0.0060, -0.0058),
    "pfd0": (0.0150, -0.0083, 0.0080),
    "pmo0": (0.0050, -0.0097, -0.0114),
    "pfo0": (0.0178, -0.0089, 0.0127),
    "pmz0": (0.0224, -0.0070, -0.0109),
    "pfz0": (0.0224, -0.0070, -0.0109),
}
# Weapon-space move (metres) the server gives a pistol held in each body's firing hand: the
# body's right-hand entry in `WeaponHandFitCatalog.Bodies`, unchanged (`WeaponGripFit.py check`).
PISTOL_MOVES = {
    "pfh0": (0.004, -0.007, 0.006),
    "pme0": (-0.005, 0.002, -0.002),
    "pfe0": (-0.001, 0.009, -0.007),
    "pmd0": (0.005, -0.003, -0.008),
    "pfd0": (0.013, -0.01, 0.008),
    "pmo0": (0.008, -0.004, -0.015),
    "pfo0": (0.015, -0.012, 0.013),
    "pmz0": (0.025, 0.0, -0.01),
    "pfz0": (0.025, 0.0, -0.01),
}
RIFLE_CLIPS = ("xbowr", "xbowrdy", "xbowshot")
PISTOL_CLIPS = ("bowshot",)
# The left-hand torch layer keys the arm against the torso, and the female idle (`a_fa`
# `pause1`) turns the torso about 23 degrees to the right, so the torch crossed in front of
# the body and leaned away. Bodies whose idle torso differs from the male human's get a copy
# whose arm is re-solved so that, standing, the torch is held beside the head at his angle.
TORCH_CLIPS = ("torchl",)
TORCH_IDLE = "pause1"
TORCH_ANCHOR = "head_g"
TORCH_TURN_LIMIT = 2.0  # degrees of idle torso difference below which a body keeps the shared layer
CLIPS = RIFLE_CLIPS + PISTOL_CLIPS + TORCH_CLIPS
# Playable appearance families (racialtypes.2da PlayerRace rows), normal and large phenotype.
BODIES = ("pmh0", "pfh0", "pfh2", "pfe0", "pfe2", "pfd0", "pfd2", "pfo0", "pfo2", "pfz0",
          "pme0", "pme2", "pmd0", "pmd2", "pmo0", "pmo2", "pmz0")
BANK_PREFIX = "a_rfl_"
BANK_DIRECTORY = "sw_cr_creature"
ROOT_DIRECTORY = "sw_pt_root"
ARM = ("lbicep_g", "lforearm_g", "lhand_g")
HOOK = "rhand"
CHAIN_NODES = ("rootdummy", "torso_g", "rbicep_g", "rforearm_g", "rhand_g", HOOK) + ARM
CELL = 0.006


def bank_name(body: str) -> str:
    return BANK_PREFIX + body


def weapon_move(body: str, clip: str = RIFLE_CLIPS[0]) -> np.ndarray:
    moves = PISTOL_MOVES if clip in PISTOL_CLIPS else WEAPON_MOVES
    return np.array(moves.get(body, (0.0, 0.0, 0.0)))


def hand_shape(body: str) -> str:
    """Large-phenotype hand parts are placeholder boxes on the same skeleton; fit the normal hands."""
    return body[:3] + "0"


# ---------------------------------------------------------------- math
def quat_matrix(q) -> np.ndarray:
    x, y, z, w = q
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def matrix_quat(m) -> np.ndarray:
    t = np.trace(m)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s]
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s]
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s, (m[1, 0] - m[0, 1]) / s]
    q = np.array(q)
    return q / np.linalg.norm(q)


def axis_angle(q) -> tuple[float, float, float, float]:
    x, y, z, w = (float(v) for v in q)
    n = math.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    s = math.sqrt(x * x + y * y + z * z)
    if s < 1e-12:
        return 0.0, 0.0, 0.0, 0.0
    return x / s, y / s, z / s, 2 * math.atan2(s, w)


def transform(rotation=None, translation=None) -> np.ndarray:
    m = np.eye(4)
    if rotation is not None:
        m[:3, :3] = rotation
    if translation is not None:
        m[:3, 3] = translation
    return m


def slerp(a, b, w):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = float(np.dot(a, b))
    if d < 0:
        b, d = -b, -d
    if d > 0.9995:
        r = a + (b - a) * w
        return r / np.linalg.norm(r)
    angle = math.acos(min(1.0, d))
    return (math.sin((1 - w) * angle) * a + math.sin(w * angle) * b) / math.sin(angle)


def sample(controller, time, rotation=False):
    times, values = controller
    if time <= times[0]:
        return np.array(values[0], float)
    for index in range(1, len(times)):
        if time <= times[index]:
            w = (time - times[index - 1]) / max(1e-9, times[index] - times[index - 1])
            a, b = np.array(values[index - 1], float), np.array(values[index], float)
            return slerp(a, b, w) if rotation else a + (b - a) * w
    return np.array(values[-1], float)


def rotation_between(a, b) -> np.ndarray:
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    if c < -0.999999:
        raise ValueError("Opposed IK bone directions")
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k / (1 + c)


def angle_degrees(m) -> float:
    return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(m) - 1) / 2))))


# ---------------------------------------------------------------- models
class Library:
    """Compiled models in engine precedence: active HAK resources, then stock KEY/BIF."""

    def __init__(self, game_data: Path | None):
        self.active = tint.find_active_models()
        self.stock = tint.read_stock_key_models(game_data) if game_data else {}
        self.cache: dict[str, bytes | None] = {}

    def data(self, name: str) -> bytes | None:
        name = name.lower()
        if name not in self.cache:
            if name in self.active:
                self.cache[name] = self.active[name].read_bytes()
            elif name in self.stock:
                self.cache[name] = tint.extract_stock_bif_resource(*self.stock[name])
            else:
                self.cache[name] = None
        return self.cache[name]

    def model(self, name: str, clips=True) -> Model:
        data = self.data(name)
        if data is None or not mdl.binary(data):
            raise RuntimeError(f"Compiled model {name} is unavailable; supply --game-data for stock models")
        return Model(data, clips)

    def stock_owned(self, name: str) -> bool:
        return name.lower() not in self.active

    def inherited_parent(self, root: str) -> str:
        """The supermodel a root inherited before its rifle bank was spliced in."""
        parent = mdl.supermodel(self.data(root))
        if parent == bank_name(root):
            parent = mdl.supermodel(self.data(parent))
        return parent

    def clip(self, root: str, clip: str, start: str | None = None):
        """(owner, Model) of the first model in the chain that defines this clip."""
        name, seen = start if start is not None else mdl.supermodel(self.data(root)), set()
        while name and name not in seen:
            seen.add(name)
            data = self.data(name)
            if data is None:
                break
            model = Model(data)
            if clip in model.clips:
                return name, model
            name = model.parent
        raise RuntimeError(f"{root}: no model in the supermodel chain defines {clip}")


def animation_header(data: bytes, clip: str) -> dict:
    """Length, transition, animation root and events of a compiled clip."""
    uint = lambda offset: struct.unpack_from("<I", data, offset)[0]
    for index in range(uint(136)):
        offset = 12 + uint(12 + uint(132) + index * 4)
        if data[offset + 8:offset + 72].split(b"\0", 1)[0].decode().lower() != clip:
            continue
        length, transtime = struct.unpack_from("<2f", data, offset + 112)
        root = data[offset + 120:offset + 184].split(b"\0", 1)[0].decode()
        pointer, count = uint(offset + 184), uint(offset + 188)
        events = [(struct.unpack_from("<f", data, 12 + pointer + 36 * i)[0],
                   data[12 + pointer + 36 * i + 4:12 + pointer + 36 * i + 36].split(b"\0", 1)[0].decode())
                  for i in range(count)]
        return dict(length=length, transtime=transtime, root=root, events=events)
    raise KeyError(clip)


def hand_points(library: Library, prefix: str, side: str) -> np.ndarray:
    """Every mesh vertex of the default (001) hand part in its attachment frame."""
    name = f"{prefix}_hand{side}001"
    data = library.data(name)
    if data is None or not mdl.binary(data):
        raise RuntimeError(f"Missing compiled hand part {name}")
    base = 12
    raw = base + struct.unpack_from("<I", data, 4)[0]
    uint = lambda offset: struct.unpack_from("<I", data, base + offset)[0]
    model = Model(data, False)
    points = []

    def walk(pointer, parent_matrix):
        controllers = {}
        keys, key_count = uint(pointer + 0x54), uint(pointer + 0x58)
        values = uint(pointer + 0x60)
        for index in range(key_count):
            kind, rows, times, start, columns = struct.unpack_from("<IHHHB", data, base + keys + index * 12)
            if kind in (8, 20) and rows:
                controllers[kind] = struct.unpack_from(f"<{columns}f", data, base + values + start * 4)
        matrix = parent_matrix @ transform(quat_matrix(controllers.get(20, (0, 0, 0, 1))),
                                           np.array(controllers.get(8, (0, 0, 0)), float))
        if uint(pointer + 0x6C) & 0x20 and uint(pointer + 0xDC):
            count = struct.unpack_from("<H", data, base + pointer + 0x230)[0]
            vertices = np.array(struct.unpack_from(f"<{3 * count}f", data, raw + uint(pointer + 0x22C))).reshape(-1, 3)
            points.append((matrix[:3, :3] @ vertices.T).T + matrix[:3, 3])
        children, child_count = uint(pointer + 0x48), uint(pointer + 0x4C)
        for index in range(child_count):
            walk(uint(children + 4 * index), matrix)

    walk(uint(0x48), np.eye(4))
    if not points:
        raise RuntimeError(f"{name} has no rendered mesh")
    return np.vstack(points)


def skeleton_nodes(data: bytes) -> list[tuple[str, int | None, dict]]:
    """(name, parent index, rest controllers) of a compiled or ASCII model's geometry."""
    if mdl.binary(data):
        return [(name, parent, controllers) for name, parent, _, controllers, _ in Model(data, False).nodes]
    nodes, index = [], {}
    for _, name, props in mdl.parse_nodes(data.decode("latin1").split("endmodelgeom", 1)[0]):
        parent = props.get("parent", ["null"])[0].lower()
        controllers = {}
        if "position" in props:
            controllers[8] = ((0.0,), [tuple(float(v) for v in props["position"][:3])])
        if "orientation" in props:
            x, y, z, angle = (float(v) for v in props["orientation"][:4])
            length = math.sqrt(x * x + y * y + z * z)
            half = math.sin(angle / 2)
            controllers[20] = ((0.0,), [(0.0, 0.0, 0.0, 1.0) if length < 1e-12 else
                                        (x / length * half, y / length * half, z / length * half, math.cos(angle / 2))])
        index.setdefault(name, len(nodes))
        nodes.append((name, index.get(parent), controllers))
    return nodes


def animation_scale(data: bytes) -> float:
    """The wearer's animation scale; the engine multiplies clip position keys by it."""
    if mdl.binary(data):
        return struct.unpack_from("<f", data, 176)[0]
    match = re.search(r"(?im)^\s*setanimationscale\s+(\S+)", data.decode("latin1"))
    return float(match[1]) if match else 1.0


class Rig:
    """A body skeleton posed by a clip. Tracks follow node names, which the chain shares."""

    def __init__(self, skeleton: list, clip, scale: float = 1.0):
        self.nodes = skeleton
        self.scale = scale
        self.index = {}
        for i, node in enumerate(self.nodes):
            self.index.setdefault(node[0], i)
        self.tracks = {}
        for name, _, _, controllers, _ in clip[1]:
            self.tracks.setdefault(name, controllers)

    def local(self, name, time, override=None):
        track = self.tracks.get(name, {})
        controllers = {**self.nodes[self.index[name]][2], **track}
        position = sample(controllers[8], time) if 8 in controllers else np.zeros(3)
        if 8 in track:
            position = position * self.scale
        rotation = sample(controllers[20], time, True) if 20 in controllers else np.array([0, 0, 0, 1.0])
        if override and name in override:
            position = override[name].get("position", position)
            rotation = override[name].get("rotation", rotation)
        return transform(quat_matrix(rotation), position)

    def world(self, name, time, override=None, cache=None):
        cache = {} if cache is None else cache
        if name not in cache:
            parent = self.nodes[self.index[name]][1]
            matrix = self.local(name, time, override)
            if parent is not None:
                matrix = self.world(self.nodes[parent][0], time, override, cache) @ matrix
            cache[name] = matrix
        return cache[name]

    def hand_frames(self, time, override=None):
        cache = {}
        weapon = np.linalg.inv(self.world(HOOK, time, override, cache))
        return (weapon @ self.world("rhand_g", time, override, cache),
                weapon @ self.world("lhand_g", time, override, cache))


# ---------------------------------------------------------------- solving
def translate_fit(points, target, iterations=30) -> np.ndarray:
    """Weapon-space translation that best places one hand surface on another."""
    shift = target.mean(0) - points.mean(0)
    for _ in range(iterations):
        moved = points + shift
        distances = ((moved[:, None, :] - target[None, :, :]) ** 2).sum(-1)
        step = 0.5 * ((target[distances.argmin(1)] - moved).mean(0) + (target - moved[distances.argmin(0)]).mean(0))
        shift = shift + step
        if np.linalg.norm(step) < 1e-6:
            break
    return shift


def top_offset(reference, points) -> float:
    """Height that puts a support palm's upper contact surface on the reference's."""
    def tops(values):
        cells = {}
        for p in values:
            key = (round(p[0] / CELL), round(p[2] / CELL))
            cells[key] = max(cells.get(key, -1e9), p[1])
        return cells
    a, b = tops(reference), tops(points)
    shared = [a[key] - b[key] for key in a if key in b]
    return float(np.median(shared)) if shared else 0.0


def key_times(*clips) -> list[float]:
    times = set()
    for clip in clips:
        for name, _, _, controllers, _ in clip[1]:
            if name in CHAIN_NODES:
                for kind in (8, 20):
                    if kind in controllers:
                        times.update(round(t, 6) for t in controllers[kind][0])
    return sorted(times) or [0.0]


def placed(frame, points):
    return (frame[:3, :3] @ points.T).T + frame[:3, 3]


def reference_rig(library: Library, clip: str) -> tuple[Rig, Model]:
    """The male human posed by the stock clip he inherited before his own bank."""
    _, owner = library.clip(REFERENCE, clip, library.inherited_parent(REFERENCE))
    data = library.data(REFERENCE)
    return Rig(skeleton_nodes(data), owner.clips[clip], animation_scale(data)), owner


def solve(library: Library, body: str, clip: str) -> dict:
    reference, reference_owner = reference_rig(library, clip)
    owner, source = library.clip(body, clip, library.inherited_parent(body))
    rig = Rig(skeleton_nodes(library.data(body)), source.clips[clip], animation_scale(library.data(body)))
    HR0, LR0 = reference.hand_frames(0.0)
    HB0, LB0 = rig.hand_frames(0.0)
    reference_fist = placed(HR0, hand_points(library, REFERENCE, "r"))
    reference_palm = placed(LR0, hand_points(library, REFERENCE, "l"))
    # Reported only: the firing hand keeps the inherited hook (see module docstring).
    hook_shift = translate_fit(placed(HB0, hand_points(library, hand_shape(body), "r")), reference_fist)
    palm = placed(LB0, hand_points(library, hand_shape(body), "l"))
    palm_shift = translate_fit(palm, reference_palm)
    palm_shift[1] += top_offset(reference_palm, palm + palm_shift)
    tracks = {name: [] for name in ARM}
    targets = {}
    report = []
    override = None
    for time in key_times(reference_owner.clips[clip], source.clips[clip]):
        _, LR = reference.hand_frames(time)
        _, LB = rig.hand_frames(time)
        cache = {}
        weapon = rig.world(HOOK, time, override, cache)
        want = LB.copy()
        want[:3, 3] = LR[:3, 3] + SUPPORT_OFFSETS[clip] + LB0[:3, 3] + palm_shift - LR0[:3, 3] + weapon_move(body, clip)
        target = weapon @ want
        W1, W2, W3 = (rig.world(name, time, override, cache) for name in ARM)
        torso = rig.world(rig.nodes[rig.nodes[rig.index[ARM[0]]][1]][0], time, override, cache)
        S, E0, P0, P = W1[:3, 3], W2[:3, 3], W3[:3, 3], target[:3, 3]
        upper, lower = np.linalg.norm(E0 - S), np.linalg.norm(P0 - E0)
        reach = P - S
        distance = np.linalg.norm(reach)
        clamped = min(max(distance, abs(upper - lower) + 1e-4), upper + lower - 1e-4)
        direction = reach / distance
        along = (upper * upper - lower * lower + clamped * clamped) / (2 * clamped)
        radius = math.sqrt(max(0.0, upper * upper - along * along))
        pole = (E0 - S) - direction * np.dot(E0 - S, direction)
        pole /= np.linalg.norm(pole)
        E = S + direction * along + pole * radius
        D1 = rotation_between(E0 - S, E - S)
        R1 = D1 @ W1[:3, :3]
        D2 = rotation_between(D1 @ (P0 - E0), S + direction * clamped - E)
        R2 = D2 @ D1 @ W2[:3, :3]
        R3 = target[:3, :3]
        tracks["lbicep_g"].append((time, None, matrix_quat(torso[:3, :3].T @ R1)))
        tracks["lforearm_g"].append((time, None, matrix_quat(R1.T @ R2)))
        tracks["lhand_g"].append((time, None, matrix_quat(R2.T @ R3)))
        targets[round(time, 6)] = target
        report.append(dict(time=time, short_mm=(distance - clamped) * 1000,
                           shoulder=angle_degrees(D1), elbow=angle_degrees(D2)))
    if clip in PISTOL_CLIPS:
        tracks = own_key_tracks(rig, source.clips[clip], tracks, targets)
        report.append(dict(time=-1.0, short_mm=0.0, shoulder=0.0, elbow=0.0,
                           miss_mm=own_key_miss(rig, tracks, targets) * 1000))
    return dict(body=body, clip=clip, owner=owner, source=source, tracks=tracks, report=report,
                hook_shift=hook_shift, palm_shift=palm_shift)


def own_key_tracks(rig: Rig, clip, tracks: dict, targets: dict) -> dict:
    """The solved support arm keyed only at each joint's own times in the inherited clip.

    Robe banks carry a copy of the clip and take the new arm in place, so its keys must stay
    where they were. The pistol shot keys the upper arm only at its ends, which cannot follow
    the recoil, so those keys are refined (damped least squares) to keep the wrist nearest its
    target over the whole clip; at each forearm key the forearm is aimed at the target from the
    upper arm the engine interpolates, and the hand is turned to it.
    """
    own = {name: list(controllers[20][0]) for name, _, _, controllers, _ in clip[1]
           if name in ARM and 20 in controllers}
    if set(own) != set(ARM):
        raise ValueError("The clip must key every support arm joint")
    solved = {name: {round(time, 6): q for time, _, q in rows} for name, rows in tracks.items()}
    upper = [quat_matrix(solved[ARM[0]][round(time, 6)]) for time in own[ARM[0]]]

    def build(x):
        rows = [(time, None, matrix_quat(m @ rotation_vector(x[3 * i:3 * i + 3])))
                for i, (time, m) in enumerate(zip(own[ARM[0]], upper))]
        return arm_from_upper(rig, own, solved, rows, targets)

    def residual(x):
        return wrist_offsets(rig, build(x), targets).ravel()

    x = np.zeros(3 * len(upper))
    current = residual(x)
    damping = 1e-3
    for _ in range(30):
        jacobian = np.stack([(residual(x + step) - current) / 1e-4
                             for step in np.eye(len(x)) * 1e-4], axis=1)
        normal = jacobian.T @ jacobian
        delta = np.linalg.solve(normal + damping * np.diag(np.diag(normal) + 1e-9), -jacobian.T @ current)
        candidate = residual(x + delta)
        if candidate @ candidate < current @ current:
            x, current, damping = x + delta, candidate, damping * 0.3
            if np.linalg.norm(delta) < 1e-6:
                break
        else:
            damping *= 10
            if damping > 1e6:
                break
    return build(x)


def rotation_vector(v) -> np.ndarray:
    angle = np.linalg.norm(v)
    if angle < 1e-12:
        return np.eye(3)
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]) / angle
    return np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * k @ k


def wrist_offsets(rig: Rig, tracks: dict, targets: dict) -> np.ndarray:
    curves = {name: ([row[0] for row in rows], [row[2] for row in rows]) for name, rows in tracks.items()}
    result = []
    for time, target in sorted(targets.items()):
        override = {name: {"rotation": sample(curve, time, True)} for name, curve in curves.items()}
        result.append(rig.world(ARM[2], time, override, {})[:3, 3] - target[:3, 3])
    return np.array(result)


def arm_from_upper(rig: Rig, own: dict, solved: dict, upper_rows: list, targets: dict) -> dict:
    """The forearm and hand keyed at their own times, reaching from the given upper arm keys."""
    result = {ARM[0]: upper_rows}
    curve = lambda name: ([row[0] for row in result[name]], [row[2] for row in result[name]])
    result[ARM[1]] = []
    for time in own[ARM[1]]:
        override = {ARM[0]: {"rotation": sample(curve(ARM[0]), time, True)},
                    ARM[1]: {"rotation": solved[ARM[1]][round(time, 6)]}}
        cache = {}
        W1, W2, W3 = (rig.world(name, time, override, cache) for name in ARM)
        elbow = W2[:3, 3]
        aim = rotation_between(W3[:3, 3] - elbow, targets[round(time, 6)][:3, 3] - elbow)
        result[ARM[1]].append((time, None, matrix_quat(W1[:3, :3].T @ aim @ W2[:3, :3])))
    result[ARM[2]] = []
    for time in own[ARM[2]]:
        override = {ARM[0]: {"rotation": sample(curve(ARM[0]), time, True)},
                    ARM[1]: {"rotation": sample(curve(ARM[1]), time, True)}}
        W2 = rig.world(ARM[1], time, override, {})
        result[ARM[2]].append((time, None, matrix_quat(W2[:3, :3].T @ targets[round(time, 6)][:3, :3])))
    return result


def own_key_miss(rig: Rig, tracks: dict, targets: dict) -> float:
    """Largest distance (metres) between the support wrist and its target at any solved time."""
    return float(np.linalg.norm(wrist_offsets(rig, tracks, targets), axis=1).max())


def torso_frame(library: Library, body: str, clip: str, start: str | None = None) -> np.ndarray:
    _, owner = library.clip(body, clip, start)
    data = library.data(body)
    return Rig(skeleton_nodes(data), owner.clips[clip], animation_scale(data)).world("torso_g", 0.0)[:3, :3]


def torch_turn(library: Library, body: str) -> np.ndarray:
    """Torso-space turn that makes this body's idle torso the male human's."""
    reference = torso_frame(library, REFERENCE, TORCH_IDLE, library.inherited_parent(REFERENCE))
    return torso_frame(library, body, TORCH_IDLE).T @ reference


def body_clips(library: Library, body: str) -> tuple[str, ...]:
    """The clips this body's bank holds: the torch layer only where the idle torso is turned."""
    torch = angle_degrees(torch_turn(library, body)) > TORCH_TURN_LIMIT
    return RIFLE_CLIPS + PISTOL_CLIPS + (TORCH_CLIPS if torch else ())


def torch_rig(library: Library, body: str, layer) -> Rig:
    """The body in its idle with the torch layer's arm tracks over it, as the engine layers them."""
    idle = library.clip(body, TORCH_IDLE)[1].clips[TORCH_IDLE]
    arm = {node[0]: node[3] for node in layer[1] if node[0] in ARM}
    nodes = [(n[0], n[1], n[2], arm.get(n[0], n[3]), n[4]) for n in idle[1]]
    data = library.data(body)
    return Rig(skeleton_nodes(data), (idle[0], nodes), animation_scale(data))


def solve_torch(library: Library, body: str, clip: str) -> dict:
    """The torch layer re-solved so that, standing, this body holds the torch as the male human does.

    The torch hand takes his hand's orientation, and sits off this body's head as his sits off his,
    scaled by arm length. The layer's own key times are kept so robe banks take it in place.
    """
    owner, source = library.clip(body, clip, library.inherited_parent(body))
    layer = source.clips[clip]
    _, reference_source = library.clip(REFERENCE, clip, library.inherited_parent(REFERENCE))
    reference = torch_rig(library, REFERENCE, reference_source.clips[clip])
    rig = torch_rig(library, body, layer)
    length = lambda r, t: (np.linalg.norm(r.world(ARM[1], t)[:3, 3] - r.world(ARM[0], t)[:3, 3]) +
                           np.linalg.norm(r.world(ARM[2], t)[:3, 3] - r.world(ARM[1], t)[:3, 3]))
    times = {name: list(controllers[20][0]) for name, _, _, controllers, _ in layer[1]
             if name in ARM and 20 in controllers}
    if set(times) != set(ARM) or len({tuple(v) for v in times.values()}) != 1:
        raise ValueError(f"{body}/{clip}: the torch layer must key every arm joint at the same times")
    tracks = {name: [] for name in ARM}
    report = []
    for time in times[ARM[0]]:
        cache, reference_cache = {}, {}
        W1, W2, W3 = (rig.world(name, time, None, cache) for name in ARM)
        M3 = reference.world(ARM[2], time, None, reference_cache)
        scale = length(rig, time) / length(reference, time)
        S, E0, P0 = W1[:3, 3], W2[:3, 3], W3[:3, 3]
        # Placed from the head, so the torch stands beside the face as his does, not in front of it.
        head, reference_head = rig.world(TORCH_ANCHOR, time, None, cache), reference.world(TORCH_ANCHOR, time, None, reference_cache)
        P = head[:3, 3] + (M3[:3, 3] - reference_head[:3, 3]) * scale
        upper, lower = np.linalg.norm(E0 - S), np.linalg.norm(P0 - E0)
        reach = P - S
        distance = np.linalg.norm(reach)
        clamped = min(max(distance, abs(upper - lower) + 1e-4), upper + lower - 1e-4)
        direction = reach / distance
        along = (upper * upper - lower * lower + clamped * clamped) / (2 * clamped)
        radius = math.sqrt(max(0.0, upper * upper - along * along))
        pole = (E0 - S) - direction * np.dot(E0 - S, direction)
        pole /= np.linalg.norm(pole)
        E = S + direction * along + pole * radius
        D1 = rotation_between(E0 - S, E - S)
        R1 = D1 @ W1[:3, :3]
        D2 = rotation_between(D1 @ (P0 - E0), S + direction * clamped - E)
        R2 = D2 @ D1 @ W2[:3, :3]
        torso = rig.world(rig.nodes[rig.nodes[rig.index[ARM[0]]][1]][0], time, None, cache)
        tracks[ARM[0]].append((time, None, matrix_quat(torso[:3, :3].T @ R1)))
        tracks[ARM[1]].append((time, None, matrix_quat(R1.T @ R2)))
        tracks[ARM[2]].append((time, None, matrix_quat(R2.T @ M3[:3, :3])))
        report.append(dict(time=time, short_mm=(distance - clamped) * 1000,
                           shoulder=angle_degrees(D1), elbow=angle_degrees(D2)))
    return dict(body=body, clip=clip, owner=owner, source=source, tracks=tracks, report=report,
                hook_shift=np.zeros(3), palm_shift=np.zeros(3))


def body_rig(library: Library, body: str, clip: str) -> Rig:
    """The body posed by the clip it resolves now (its rifle bank once spliced)."""
    _, owner = library.clip(body, clip)
    data = library.data(body)
    return Rig(skeleton_nodes(data), owner.clips[clip], animation_scale(data))


def placement_error(library: Library, body: str, clip: str) -> tuple[np.ndarray, np.ndarray]:
    """Remaining (firing fist, support palm) weapon-space offsets from the target at clip start."""
    reference, _ = reference_rig(library, clip)
    rig = body_rig(library, body, clip)
    HR, LR = reference.hand_frames(0.0)
    HB, LB = rig.hand_frames(0.0)
    reference_palm = placed(LR, hand_points(library, REFERENCE, "l"))
    # Compare in the reference's stock frame, as solve() does, so the top-surface grid matches.
    palm = placed(LB, hand_points(library, hand_shape(body), "l")) - SUPPORT_OFFSETS[clip] - weapon_move(body, clip)
    palm_shift = translate_fit(palm, reference_palm)
    palm_shift[1] = top_offset(reference_palm, palm)
    fist_shift = translate_fit(placed(HB, hand_points(library, hand_shape(body), "r")),
                               placed(HR, hand_points(library, REFERENCE, "r")))
    return fist_shift, palm_shift


# ---------------------------------------------------------------- emission
def fmt(value) -> str:
    return format(float(value), ".17g")


def key_lines(kind, rows, indent="    "):
    return [f"{indent}{kind}key {len(rows)}"] + [indent + "  " + " ".join(fmt(v) for v in row) for row in rows]


def bank_geometry(supermodel: Model, results: list[dict]) -> list[tuple[str, int | None, dict]]:
    """The supermodel's skeleton plus every node the inherited clips animate beyond it.

    A clip can only name its own model's geometry nodes; without these the bank would
    drop the inherited cloak, belt and flap tracks.
    """
    nodes = [(name, parent, controllers) for name, parent, _, controllers, _ in supermodel.nodes]
    index = {name: i for i, (name, _, _) in enumerate(nodes)}
    for result in results:
        clip_nodes = result["source"].clips[result["clip"]][1]
        owner = {name: controllers for name, _, _, controllers, _ in result["source"].nodes}
        for name, parent, _, _, _ in clip_nodes[1:]:
            if name not in index:
                index[name] = len(nodes)
                nodes.append((name, 0 if parent == 0 else index[clip_nodes[parent][0]], owner.get(name, {})))
    # The compiler stores geometry depth first; keep the source in that order.
    children = {}
    for i, (_, parent, _) in enumerate(nodes):
        children.setdefault(parent, []).append(i)
    order, pending = [], [0]
    while pending:
        current = pending.pop()
        order.append(current)
        pending.extend(reversed(children.get(current, [])))
    position = {old: new for new, old in enumerate(order)}
    return [(nodes[i][0], None if nodes[i][1] is None else position[nodes[i][1]], nodes[i][2]) for i in order]


def geometry_lines(nodes: list[tuple[str, int | None, dict]], bank: str) -> list[str]:
    lines = [f"node dummy {bank}", "  parent NULL", "endnode"]
    for name, parent, controllers in nodes[1:]:
        parent_name = bank if parent == 0 else nodes[parent][0]
        lines += [f"node dummy {name}", f"  parent {parent_name}"]
        position = controllers.get(8, ((0,), [(0, 0, 0)]))[1][0]
        rotation = controllers.get(20, ((0,), [(0, 0, 0, 1)]))[1][0]
        lines.append("  position " + " ".join(fmt(v) for v in position))
        lines.append("  orientation " + " ".join(fmt(v) for v in axis_angle(rotation)))
        lines.append("endnode")
    return lines


def clip_lines(result: dict, bank: str) -> list[str]:
    clip = result["clip"]
    header = animation_header(result["source"].data, clip)
    nodes = result["source"].clips[clip][1]
    names = [node[0] for node in nodes[1:]]
    if len(set(names)) != len(names):
        raise ValueError(f"{result['owner']}/{clip}: repeated node names cannot be copied by name")
    lines = [f"newanim {clip} {bank}", f"  length {fmt(header['length'])}",
             f"  transtime {fmt(header['transtime'])}", f"  animroot {header['root']}"]
    lines += [f"  event {fmt(time)} {name}" for time, name in header["events"]]
    lines += [f"  node dummy {bank}", "    parent NULL", "  endnode"]
    emitted = []
    for index, (name, parent, _, controllers, _) in enumerate(nodes):
        if index == 0:
            continue
        unknown = set(controllers) - {8, 20}
        if unknown:
            raise ValueError(f"{result['owner']}/{clip}/{name}: unsupported controllers {sorted(unknown)}")
        emitted.append(name)
        parent_name = bank if parent == 0 else nodes[parent][0]
        lines += [f"  node dummy {name}", f"    parent {parent_name}"]
        if name in result["tracks"]:
            rows = result["tracks"][name]
            if rows[0][1] is not None:
                lines += key_lines("position", [(t, *p) for t, p, _ in rows])
            lines += key_lines("orientation", [(t, *axis_angle(q)) for t, _, q in rows])
        else:
            if 8 in controllers:
                times, values = controllers[8]
                lines += key_lines("position", [(t, *v) for t, v in zip(times, values)])
            if 20 in controllers:
                times, values = controllers[20]
                lines += key_lines("orientation", [(t, *axis_angle(v)) for t, v in zip(times, values)])
        lines.append("  endnode")
    missing = [name for name in result["tracks"] if name not in emitted]
    if missing:
        raise ValueError(f"{result['owner']}/{clip}: clip omits retargeted nodes {missing}")
    lines.append(f"doneanim {clip} {bank}")
    return lines


def bank_source(library: Library, body: str, results: list[dict]) -> str:
    bank = bank_name(body)
    parent = library.inherited_parent(body)
    # Not the authored-animation header: CompileModels.py would keep an ASCII copy in model_sources.
    lines = [f"# SWLOR rifle hold bank {bank}", f"newmodel {bank}", f"setsupermodel {bank} {parent}",
             "classification character", "setanimationscale 1", f"beginmodelgeom {bank}"]
    lines += geometry_lines(bank_geometry(library.model(parent, False), results), bank)
    lines.append(f"endmodelgeom {bank}")
    for result in results:
        lines += clip_lines(result, bank)
    lines.append(f"donemodel {bank}")
    return "\n".join(lines) + "\n"


def spliced_root(library: Library, body: str) -> bytes:
    """The body root for this run.

    A compiled root changes only its supermodel name, keeping every native part ID.
    An ASCII root is written against its inherited supermodel: the compiler numbers
    joints its parent lacks by chain depth, so compiling under the bank would renumber
    them. `--finalize` splices it after CompileModels.py compiles it.
    """
    data = library.data(body)
    if mdl.binary(data):
        result = bytearray(data)
        result[180:244] = bank_name(body).encode("ascii").ljust(64, b"\0")
        return bytes(result)
    text, count = re.subn(r"(?im)^(\s*setsupermodel\s+\S+\s+)\S+", lambda m: m[1] + library.inherited_parent(body),
                          data.decode("latin1"), count=1)
    if count != 1:
        raise ValueError(f"{body}: ASCII root has no supermodel line")
    return text.encode("latin1")


def generate(library: Library) -> dict[Path, bytes]:
    outputs = {}
    for body in BODIES:
        results = [(solve_torch if clip in TORCH_CLIPS else solve)(library, body, clip)
                   for clip in body_clips(library, body)]
        for result in results:
            worst = max(result["report"], key=lambda r: r["short_mm"])
            miss = [r["miss_mm"] for r in result["report"] if "miss_mm" in r]
            if miss:
                print(f"{body} {result['clip']:8s} support wrist within {miss[0]:.1f} mm of its target "
                      "between the inherited keys", flush=True)
            if result["clip"] in TORCH_CLIPS:
                print(f"{body} {result['clip']:8s} from {result['owner']:16s} torch arm re-solved to the male "
                      f"human's idle hold, reach shortfall {worst['short_mm']:.1f} mm", flush=True)
                continue
            print(f"{body} {result['clip']:8s} from {result['owner']:16s} support "
                  f"{np.round(result['palm_shift'] * 1000, 1)} mm, firing fist offset kept "
                  f"{np.round(result['hook_shift'] * 1000, 1)} mm, "
                  f"max reach shortfall {worst['short_mm']:.1f} mm", flush=True)
        outputs[ROOT / BANK_DIRECTORY / f"{bank_name(body)}.mdl"] = bank_source(library, body, results).encode("ascii")
        outputs[ROOT / ROOT_DIRECTORY / f"{body}.mdl"] = spliced_root(library, body)
    return outputs


def raw_controllers(data: bytes, node: int) -> list[tuple[int, int, int, int, int, int]]:
    """(kind, rows, time offset, value offset, columns, values base) of a compiled node's controllers."""
    uint = lambda offset: struct.unpack_from("<I", data, offset)[0]
    keys, count, values = uint(node + 84), uint(node + 88), 12 + uint(node + 96)
    result = []
    for index in range(count):
        kind, rows, times, start, columns = struct.unpack_from("<IHHHB", data, 12 + keys + index * 12)
        result.append((kind, rows, values + times * 4, values + start * 4, columns, values))
    return result


def restore_inherited_tracks(library: Library, body: str) -> bytes:
    """The compiled bank repeating every inherited clip node, part ID and float bit for bit.

    The engine maps clip tracks to the wearer's joints by native part ID, and the
    compiler numbers this bank's joints against its own parent, which differs from
    the clip owner's for cloak joints on large phenotypes. The legacy compiler's
    axis-angle conversion also moves some quaternions by one float ULP, and robe
    bridges hash copied garment tracks exactly.
    """
    data = bytearray(library.data(bank_name(body)))
    bank = Model(bytes(data))
    for clip in [clip for clip in CLIPS if clip in bank.clips]:
        _, source = library.clip(body, clip, library.inherited_parent(body))
        ours_nodes, their_nodes = bank.clips[clip][1][1:], source.clips[clip][1][1:]
        if [(n[0], n[1]) for n in ours_nodes] != [(n[0], n[1]) for n in their_nodes]:
            raise ValueError(f"{bank_name(body)}/{clip}: compiled nodes differ from the inherited clip")
        for (name, _, _, _, offset), (_, _, part, _, source_offset) in zip(ours_nodes, their_nodes):
            struct.pack_into("<i", data, offset + 28, part)
            if name in ARM:
                continue
            ours = raw_controllers(data, offset)
            theirs = raw_controllers(source.data, source_offset)
            if [(k, r, c) for k, r, _, _, c, _ in ours] != [(k, r, c) for k, r, _, _, c, _ in theirs]:
                raise ValueError(f"{bank_name(body)}/{clip}/{name}: compiled controllers differ from the inherited clip")
            for (_, rows, times, values, columns, _), (_, _, source_times, source_values, _, _) in zip(ours, theirs):
                data[times:times + rows * 4] = source.data[source_times:source_times + rows * 4]
                data[values:values + rows * columns * 4] = source.data[source_values:source_values + rows * columns * 4]
    return bytes(data)


def finalize(library: Library) -> None:
    for body in BODIES:
        path = ROOT / BANK_DIRECTORY / f"{bank_name(body)}.mdl"
        if not mdl.binary(path.read_bytes()):
            raise RuntimeError(f"Compile {path.name} with CompileModels.py --apply before finalizing")
        path.write_bytes(restore_inherited_tracks(library, body))
        library.cache.pop(bank_name(body), None)
        root = ROOT / ROOT_DIRECTORY / f"{body}.mdl"
        if not mdl.binary(root.read_bytes()):
            raise RuntimeError(f"Compile {root.name} with CompileModels.py --apply before finalizing")
        root.write_bytes(spliced_root(library, body))
        library.cache.pop(body, None)
        print("finalized", path.name, root.name)


def arm_rotations(data: bytes, clip: str) -> dict[str, tuple[int, int, int, int]]:
    """(rows, time offset, value offset, columns) of each support arm joint's rotation track in a clip."""
    tracks = {}
    for name, _, _, _, offset in Model(bytes(data)).clips[clip][1]:
        if name not in ARM:
            continue
        for kind, rows, times, values, columns, _ in raw_controllers(data, offset):
            if kind == 20:
                tracks[name] = (rows, times, values, columns)
    if set(tracks) != set(ARM):
        raise ValueError(f"{clip}: expected one rotation track for each of {ARM}")
    return tracks


def copy_arm_rotations(bridge: bytearray, before: bytes | dict[str, bytes], after: bytes, where: str) -> int:
    """Replace a robe bank's copy of the support arm in every retargeted clip; returns the clips that changed.

    The copy must still be the bank the robes were built against (`before`, or per clip the model that
    owned it then), so nothing else is overwritten.
    Compiling a bridge moves copied quaternions by a float ULP, hence the tolerance.
    """
    changed = 0
    held = Model(bytes(after)).clips
    for clip in [clip for clip in CLIPS if clip in held]:
        baseline = before[clip] if isinstance(before, dict) else before
        ours, old, new = arm_rotations(bridge, clip), arm_rotations(baseline, clip), arm_rotations(after, clip)
        differs = False
        for name in ARM:
            (rows, times, values, columns), (old_rows, old_times, old_values, _) = ours[name], old[name]
            new_rows, new_times, new_values, new_columns = new[name]
            if (rows, columns) != (old_rows, 4) or (new_rows, new_columns) != (rows, 4):
                raise ValueError(f"{where}/{clip}/{name}: the robe copy and the rifle banks key this joint differently")
            key_times = bytes(bridge[times:times + rows * 4])
            if key_times != baseline[old_times:old_times + rows * 4] or key_times != after[new_times:new_times + rows * 4]:
                raise ValueError(f"{where}/{clip}/{name}: key times differ")
            size = rows * 16
            current = np.frombuffer(bytes(bridge[values:values + size]), "<f4")
            replacement = after[new_values:new_values + size]
            if np.abs(current - np.frombuffer(replacement, "<f4")).max() <= 1e-6:
                continue  # already carried over
            if np.abs(current - np.frombuffer(baseline[old_values:old_values + size], "<f4")).max() > 1e-6:
                raise ValueError(f"{where}/{clip}/{name}: the robe copy is not the baseline rifle bank's; "
                                 "pass the revision the robes were last built against as --baseline")
            differs = True
            bridge[values:values + size] = replacement
        changed += differs
    return changed


def baseline_clips(library: Library, body: str, before: bytes) -> dict[str, bytes]:
    """Per clip, the model a robe copied it from: the baseline bank, or the inherited owner of a clip it lacked."""
    held = Model(before).clips
    return {clip: before if clip in held else library.clip(body, clip, library.inherited_parent(body))[1].data
            for clip in body_clips(library, body)}


def update_robe_banks(library: Library, baseline: str, apply: bool) -> None:
    """Carry regenerated support arms into the robe animation banks, in place, and record their new hashes."""
    import hashlib
    import json
    import subprocess

    import GenerateRobeRgbModels as generator
    import RobeAnimationBanks as banks

    manifest_path = ROOT / "tools" / "RobeRgbModels.json"
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    active = generator.fresh_active_models()
    bases = {}
    for key, head in manifest["animation_bridges"].items():
        bases.setdefault(head, set()).add(key.split("/")[0])
    outputs, records = {}, {}
    for head, record in sorted(manifest["animation_bank_sets"].items()):
        body = next(iter(bases.get(head, ())), None)
        if len(bases.get(head, ())) != 1 or body not in BODIES:
            continue
        relative = f"{BANK_DIRECTORY}/{bank_name(body)}.mdl"
        before = subprocess.run(["git", "show", f"{baseline}:{relative}"], cwd=ROOT, capture_output=True, check=True).stdout
        after = library.data(bank_name(body))
        if before == after:
            continue
        bridge = bytearray(generator.owned_animation_bytes(head, manifest, active))
        clips = copy_arm_rotations(bridge, baseline_clips(library, body, before), after, head)
        if not clips:
            continue
        parts = banks.split(bytes(bridge))
        if list(parts) != record["parts"]:
            raise ValueError(f"{head}: the update changed the bank layout")
        for name, part in parts.items():
            path = ROOT / generator.model_directory(name) / f"{name}.mdl"
            if path.read_bytes() != part:
                outputs[path] = (path.read_bytes(), part)
        records[head] = {**record, "source_sha256": hashlib.sha256(bytes(bridge)).hexdigest()}
        print(f"{head}: {clips} retargeted clips follow {bank_name(body)}", flush=True)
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
        # The robe catalog also records the rifle banks themselves, robe wearers or not, and the tools it trusts.
        for relative in [f"{BANK_DIRECTORY}/{bank_name(body)}.mdl" for body in BODIES] + ["tools/ExtendRobeAnimations.py"]:
            if relative in manifest["files"]:
                manifest["files"][relative] = generator.file_digest(ROOT / relative)
                if relative in manifest.get("validation_tool_files", {}):
                    manifest["validation_tool_files"][relative] = manifest["files"][relative]
        # Extension layers pin the base banks to a baseline revision; tell that check which tracks moved since.
        revision = {"clips": list(CLIPS), "joints": list(ARM), "tool": "GenerateRifleHoldAnimations.py --update-robe-banks"}
        for extension in manifest.get("animation_extensions", [])[-1:]:
            if revision not in extension.setdefault("base_rotation_revisions", []):
                extension["base_rotation_revisions"].append(revision)
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"{'Applied' if apply else 'Validated'} {len(outputs)} robe bank files in {len(records)} bank sets")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--game-data", type=Path, required=True, help="Installed EE data directory for stock roots and banks")
    parser.add_argument("--output", type=Path, help="Write into this staging directory instead of the HAK folders")
    parser.add_argument("--finalize", action="store_true",
                        help="After CompileModels.py --apply: restore exact inherited part IDs and tracks in the compiled banks")
    parser.add_argument("--update-robe-banks", action="store_true",
                        help="After --finalize: copy the regenerated support arms into the robe animation banks")
    parser.add_argument("--baseline", help="With --update-robe-banks: git revision of the rifle banks the robes hold now")
    parser.add_argument("--apply", action="store_true", help="With --update-robe-banks: write the banks and the robe manifest")
    args = parser.parse_args()
    library = Library(args.game_data)
    if args.finalize:
        finalize(library)
        return
    if args.update_robe_banks:
        if not args.baseline:
            parser.error("--update-robe-banks needs --baseline")
        update_robe_banks(library, args.baseline, args.apply)
        return
    outputs = generate(library)
    for path, data in outputs.items():
        destination = args.output / path.relative_to(ROOT) if args.output else path
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
        print("wrote", destination)


if __name__ == "__main__":
    main()
