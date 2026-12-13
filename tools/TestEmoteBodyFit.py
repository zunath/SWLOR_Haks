"""Fitted bodies play the emote clips with their arms fitted to their own proportions.

The checks that solve a fit need the installed game's data directory for the stock body
parts and the stock dwarf and half-orc banks: set NWN_GAME_DATA, or install the Steam
edition in its default location. They are skipped without it.
"""
import json
import os
from pathlib import Path
import unittest

import numpy as np

import CompileModels as mdl
import GenerateEmoteBodyFit as emote
from RobePoseAudit import Model

ROOT = Path(__file__).resolve().parents[1]
GAME_DATA = Path(os.environ.get(
    "NWN_GAME_DATA", r"C:\Program Files (x86)\Steam\steamapps\common\Neverwinter Nights\data"))
HAS_GAME_DATA = (GAME_DATA / "nwn_base.key").is_file()
# Female bodies whose whole emote chain lives in the HAKs; dwarves and half-orcs pass through a stock bank.
HAK_ONLY = ("pfh0", "pfe0", "pfz0")
# Male bodies inherit every emote clip from the reference's banks, the waltz and hug included.
MALE_HAK_ONLY = ("pme0", "pmz0")
# The female `a_fa_int` bank owns these; the fit must leave them alone.
OWN_CLIPS = ("custom49lp", "custom50lp", "custom50start")


def bank(body: str) -> Model:
    return Model((ROOT / emote.BANK_DIRECTORY / f"{emote.bank_name(body)}.mdl").read_bytes())


class EmoteBodyFitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.library = emote.Library(None)

    def test_each_bodys_lowest_bank_inherits_its_emote_bank(self):
        for body in emote.BODIES:
            with self.subTest(body=body):
                above = (ROOT / emote.BANK_DIRECTORY / f"{emote.splice_name(body)}.mdl").read_bytes()
                self.assertEqual(emote.bank_name(body), mdl.supermodel(above))
                self.assertNotIn(bank(body).parent, ("", emote.bank_name(body), emote.splice_name(body)))

    def test_the_emote_bank_goes_below_the_violin_bank_where_a_body_has_one(self):
        # The male Droid has no violin bank, so its rifle bank is the lowest bank it owns.
        self.assertEqual("a_rfl_pmz0", emote.splice_name("pmz0"))
        for body in emote.BODIES:
            if body != "pmz0":
                with self.subTest(body=body):
                    self.assertEqual("a_vio_" + body, emote.splice_name(body))

    def test_the_robe_manifest_records_every_emote_and_splice_bank(self):
        import GenerateRobeRgbModels as generator
        files = json.loads((ROOT / "tools" / "RobeRgbModels.json").read_bytes())["files"]
        for body in emote.BODIES:
            for name in (emote.splice_name(body), emote.bank_name(body)):
                with self.subTest(bank=name):
                    relative = f"{emote.BANK_DIRECTORY}/{name}.mdl"
                    self.assertEqual(generator.file_digest(ROOT / relative), files.get(relative))

    def test_every_playable_non_reference_body_is_fitted(self):
        # Human, Elf, Dwarf, Half-Orc and Droid rigs carry the playable species; the male human is the reference.
        expected = {f"p{gender}{race}0" for gender in "mf" for race in "hedoz"} - {emote.REFERENCE}
        self.assertEqual(expected, set(emote.BODIES))

    def test_banks_hold_only_emote_clips(self):
        names = {f"custom{number}{phase}" for number in emote.EMOTES for phase in emote.PHASES}
        for body in emote.BODIES:
            with self.subTest(body=body):
                clips = set(bank(body).clips)
                self.assertLessEqual(clips, names)
                self.assertIn("custom4lp", clips)

    def test_bodies_keep_the_emote_clips_they_own(self):
        for body in HAK_ONLY:
            with self.subTest(body=body):
                self.assertEqual(set(), set(OWN_CLIPS) & set(bank(body).clips))
                self.assertEqual(sorted(bank(body).clips), emote.emote_clips(self.library, body))
        for body in MALE_HAK_ONLY:
            with self.subTest(body=body):
                self.assertLessEqual(set(OWN_CLIPS), set(bank(body).clips))
                self.assertEqual(sorted(bank(body).clips), emote.emote_clips(self.library, body))

    def test_banks_repeat_the_inherited_clips_except_arm_rotations(self):
        # The engine maps tracks by native part ID and the robe banks copy them by name. A clip
        # reworked in the shared bank must be refitted here, or these bodies keep the old one.
        for body in emote.BODIES:
            for clip, (_, nodes) in bank(body).clips.items():
                with self.subTest(body=body, clip=clip):
                    _, source = self.library.clip(emote.REFERENCE, clip)
                    inherited = source.clips[clip][1]
                    self.assertEqual([node[:3] for node in inherited[1:]], [node[:3] for node in nodes[1:]])
                    for ours, theirs in zip(nodes[1:], inherited[1:]):
                        self.assertEqual(theirs[3].keys(), ours[3].keys(), ours[0])
                        for kind, track in ours[3].items():
                            if ours[0] in emote.JOINTS and kind == emote.ROTATION:
                                self.assertEqual(theirs[3][kind][0], track[0], ours[0])
                                lengths = np.linalg.norm(np.array(track[1], float), axis=1)
                                self.assertLess(np.abs(lengths - 1).max(), 1e-4, ours[0])
                            else:
                                self.assertEqual(theirs[3][kind], track, ours[0])

    def test_every_bank_refits_its_arms(self):
        for body in emote.BODIES:
            with self.subTest(body=body):
                _, source = self.library.clip(emote.REFERENCE, "custom4lp")
                inherited = emote.rotation_tracks(source.clips["custom4lp"])
                fitted = emote.rotation_tracks(bank(body).clips["custom4lp"])
                self.assertEqual(set(emote.JOINTS), set(fitted))
                for joint in emote.JOINTS:
                    self.assertNotEqual(inherited[joint][1], fitted[joint][1], joint)

    def robe_bank_sets(self):
        """(head, body, joined bank bytes) of every robe animation bank set built for a fitted body."""
        import GenerateRobeRgbModels as generator
        manifest = json.loads((ROOT / "tools" / "RobeRgbModels.json").read_bytes())
        active = generator.fresh_active_models()
        bases = {}
        for key, head in manifest["animation_bridges"].items():
            bases.setdefault(head, set()).add(key.split("/")[0])
        for head in sorted(manifest["animation_bank_sets"]):
            body = next(iter(bases.get(head, ())), None)
            if len(bases.get(head, ())) == 1 and body in emote.BODIES:
                yield head, body, generator.owned_animation_bytes(head, manifest, active)

    def test_robe_banks_carry_each_bodys_fitted_arms(self):
        checked = 0
        for head, body, bridge in self.robe_bank_sets():
            data = (ROOT / emote.BANK_DIRECTORY / f"{emote.bank_name(body)}.mdl").read_bytes()
            theirs = emote.joint_rotations(data)
            ours = emote.joint_rotations(bridge, set(theirs))
            for clip, joints in theirs.items():
                if clip not in ours:
                    continue
                for joint, (rows, _, values) in joints.items():
                    with self.subTest(head=head, clip=clip, joint=joint):
                        robe_rows, _, robe_values = ours[clip][joint]
                        self.assertEqual(rows, robe_rows)
                        a = np.frombuffer(bridge[robe_values:robe_values + rows * 16], "<f4")
                        b = np.frombuffer(data[values:values + rows * 16], "<f4")
                        self.assertLess(np.abs(a - b).max(), emote.TOLERANCE)
                        checked += 1
        self.assertGreater(checked, 0)

    def test_a_base_robe_bank_is_preserved_only_up_to_recorded_arm_rotations(self):
        import ExtendRobeAnimations as extend
        _, _, bridge = next(self.robe_bank_sets())
        record = {"base_rotation_revisions": [{"clips": ["custom4lp"], "joints": list(emote.JOINTS)}]}
        _, _, values = emote.joint_rotations(bridge, {"custom4lp"})["custom4lp"]["lbicep_g"]
        turned = bytearray(bridge)
        turned[values] ^= 1
        self.assertFalse(extend.base_bank_preserved(bridge, bytes(turned), {}))
        self.assertTrue(extend.base_bank_preserved(bridge, bytes(turned), record))
        # A clip the revision does not name, and any other byte, must still match the baseline.
        _, _, other = emote.joint_rotations(bridge, {"custom3lp"})["custom3lp"]["lbicep_g"]
        elsewhere = bytearray(bridge)
        elsewhere[other] ^= 1
        self.assertFalse(extend.base_bank_preserved(bridge, bytes(elsewhere), record))
        turned[200] ^= 1
        self.assertFalse(extend.base_bank_preserved(bridge, bytes(turned), record))

    @unittest.skipUnless(HAS_GAME_DATA, "Set NWN_GAME_DATA to the game's data directory")
    def test_installed_banks_are_the_generated_fit(self):
        # Also proves each fully keyed arm's palm sits on its target where a clip starts and settles.
        emote.check(emote.Library(GAME_DATA), emote.BODIES)

    @unittest.skipUnless(HAS_GAME_DATA, "Set NWN_GAME_DATA to the game's data directory")
    def test_crossed_arms_rest_on_the_opposite_arm_like_the_reference(self):
        # Inherited unfitted, a narrower body's crossed hands hang up to 10 cm in front of its arms.
        library = emote.Library(GAME_DATA)
        reference = emote.Body(library, emote.REFERENCE)
        clip = "custom4lp"
        reference_rig = reference.rig(library.clip(emote.REFERENCE, clip)[1].clips[clip])

        def clearance(body, rig, side):
            """Metres between a palm's centre and the surface of the other upper arm."""
            joint = f"{'r' if side == 'l' else 'l'}bicep_g"
            arm, hand = rig.world(joint, 0.0), rig.world(f"{side}hand_g", 0.0)
            palm = hand[:3, :3] @ body.palm[side] + hand[:3, 3]
            local = np.linalg.inv(arm) @ np.append(palm, 1.0)
            return emote.correspond(body.outlines[joint], body.outlines[joint], local[:3])[1]

        for name in emote.BODIES:
            body = emote.Body(library, name)
            rig = body.rig(bank(name).clips[clip])
            for side in "lr":
                with self.subTest(body=name, side=side):
                    self.assertLess(abs(clearance(body, rig, side) - clearance(reference, reference_rig, side)), 0.03)


if __name__ == "__main__":
    unittest.main()
