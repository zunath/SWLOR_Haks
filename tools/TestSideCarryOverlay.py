"""The briefcase carry layers must hold only the bones they stand in for and leave the rest of their bank alone."""
import struct
import unittest

import CompileModels as mdl
import EnsureSideCarryOverlay as carry
from RobePoseAudit import Model

PATH = mdl.ROOT / "sw_cr_creature" / f"{carry.OWNER}.mdl"
TORCH = mdl.ROOT / "sw_cr_creature" / "a_ba_non_combat.mdl"


def without_overlays(data):
    """The bank before the layers went in: undo the append at the end of the model data."""
    model = Model(data)
    count, array = model.uint(136) - len(carry.NAMES), model.uint(132)
    result = bytearray(data[:12+array] + data[12+model.uint(4):])
    old_array = carry.animation_offset(model, carry.NO_HOLD) - 12 - count*4
    struct.pack_into("<I", result, 4, array)
    struct.pack_into("<III", result, 132, old_array, count, count)
    return bytes(result)


def turned(data, clip):
    """The bones a clip turns, as (name, part ID). A node without a part ID moves nothing."""
    return {(node[0], node[2]) for node in Model(data).clips[clip][1] if node[3] and node[2] >= 0}


class SideCarryOverlayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.installed = PATH.read_bytes()
        cls.source = carry.SOURCE.read_bytes()
        cls.recipes = carry.recipes(cls.source)

    def test_installed_layers_match_their_recipes_and_are_idempotent(self):
        carry.validate_overlays(self.installed, self.recipes)
        self.assertEqual(carry.append_overlays(self.installed, self.recipes), self.installed)
        before = without_overlays(self.installed)
        self.assertFalse(set(carry.NAMES) & set(Model(before).clips))
        self.assertEqual(carry.append_overlays(before, self.recipes), self.installed)

    def test_side_hold_turns_only_left_arm_bones_the_torch_hold_turns(self):
        side = turned(self.installed, carry.SIDE)
        self.assertEqual({name for name, _ in side}, {"lbicep_g", "lforearm_g", "lhand_g", "lhand"})
        self.assertLessEqual(side, turned(TORCH.read_bytes(), "torchl"))

    def test_weapon_layers_are_the_male_ones_and_leave_the_left_arm_alone(self):
        installed, source = Model(self.installed), Model(self.source)
        for name, base in carry.COPIES.items():
            with self.subTest(name):
                self.assertEqual(turned(self.installed, name), turned(self.source, base))
                self.assertFalse(carry.LEFT_ARM & {bone for bone, _ in turned(self.installed, name)})
                self.assertEqual(installed.clips[name][0], source.clips[base][0])

    def test_other_changes_are_rejected(self):
        before = without_overlays(self.installed)
        broken = bytearray(self.installed)
        broken[160] ^= 1
        with self.assertRaises(ValueError):
            carry.validate_preservation(before, bytes(broken), self.recipes)
        moved = bytearray(self.installed)
        node = next(node for node in Model(self.installed).clips[carry.SIDE][1] if node[0] == "lhand_g")
        struct.pack_into("<i", moved, node[4]+28, 9)
        with self.assertRaises(ValueError):
            carry.validate_overlays(bytes(moved), self.recipes)

    def test_a_body_bone_missing_from_the_skeleton_is_rejected(self):
        self.assertFalse(carry.CLOAK & {node[0] for node in Model(self.installed).nodes})
        for bone in ("lbicep_g", "rforearm_g"):
            with self.subTest(bone):
                renamed = bytearray(self.installed)
                node = next(node for node in Model(self.installed).nodes if node[0] == bone)
                renamed[node[4]+32:node[4]+64] = b"other_g".ljust(32, b"\0")
                with self.assertRaisesRegex(ValueError, f"skeleton: .*/{bone}"):
                    carry.validate_overlays(bytes(renamed), self.recipes)

    def test_a_rotation_that_is_not_a_number_is_rejected(self):
        broken = bytearray(self.installed)
        value = next(node for node in self.recipes[carry.SIDE].nodes if node.name == "lbicep_g").rotation[1][0]
        packed = struct.pack("<4f", *value)
        self.assertEqual(self.installed.count(packed), 1)
        struct.pack_into("<f", broken, self.installed.index(packed), float("nan"))
        with self.assertRaisesRegex(ValueError, "motion differs.*lbicep_g"):
            carry.validate_overlays(bytes(broken), self.recipes)


if __name__ == "__main__":
    unittest.main()
