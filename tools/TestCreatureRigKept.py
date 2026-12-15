"""A replaced creature model keeps the skeleton and clips of the model it replaces.

Sixty creature appearances were replaced with generated models on rigs of their own: bones dropped, every joint
hung under the root, attack clips without a `hit` event. The creatures hobbled and slid. CheckCreatureRigKept
compares a changed model with the file it replaces; these tests cover what it reads from a model and what it
reports. Run the check itself for the changed models of a branch.
"""
import hashlib
import json
import unittest

import CheckCreatureRigKept as rig
from CheckCreatureGroundContact import CREATURES, HAKS

# parent of each node; the mesh hangs under the root and is weighted to the leg and the tail
SKELETON = {"c_test": None, "rootdummy": "c_test", "torso": "rootdummy", "leg": "torso", "foot": "leg", "tail": "torso", "body": "c_test"}
CLIPS = {"cwalk": (("snd_footstep",), ("leg", "foot")), "ca1slashl": (("hit",), ("torso",)), "cpause1": ((), ("tail",))}


def source(skeleton=SKELETON, clips=CLIPS, weights=("leg", "tail"), supermodel="NULL", mesh="body") -> bytes:
    """An ASCII creature model with the given node parents, clips (events, moved nodes) and skin bones."""
    lines = ["newmodel c_test", f"setsupermodel c_test {supermodel}", "beginmodelgeom c_test"]
    for name, parent in skeleton.items():
        lines += [f"node {'skin' if name == mesh else 'dummy'} {name}", f"  parent {parent or 'NULL'}"]
        if name == mesh and weights:
            lines += ["  verts 2", "    0 0 0", "    1 0 0", "  weights 2"] + ["    " + " ".join(f"{bone} 0.5" for bone in weights[:2])] * 2
        lines.append("endnode")
    lines.append("endmodelgeom c_test")
    for clip, (events, moved) in clips.items():
        lines += [f"newanim {clip} c_test", "  length 1.0"] + [f"  event 0.5 {event}" for event in events]
        for name, parent in skeleton.items():
            lines += [f"  node dummy {name}", f"    parent {parent or 'NULL'}"]
            if name in moved:
                lines += ["    orientationkey 2", "      0.0 0 0 1 0", "      1.0 0 0 1 0.5"]
            lines.append("  endnode")
        lines.append(f"doneanim {clip} c_test")
    return ("\n".join(lines + ["donemodel c_test"]) + "\n").encode("ascii")


def without(mapping: dict, *names: str) -> dict:
    return {key: value for key, value in mapping.items() if key not in names}


class AsciiRigTests(unittest.TestCase):
    def setUp(self):
        self.rig = rig.read_rig(source())

    def test_bones_are_moved_or_weighted_nodes_and_every_node_above_them(self):
        self.assertEqual(self.rig["bones"], {"c_test", "rootdummy", "torso", "leg", "foot", "tail"})

    def test_a_mesh_node_no_clip_moves_is_not_a_bone(self):
        self.assertNotIn("body", self.rig["bones"])
        self.assertEqual(self.rig["nodes"]["body"], "c_test")

    def test_clips_carry_their_events_and_whether_they_move_a_bone(self):
        self.assertEqual(self.rig["clips"]["ca1slashl"], {"events": {"hit"}, "moves": True})
        self.assertEqual(self.rig["clips"]["cwalk"]["events"], {"snd_footstep"})

    def test_a_clip_without_keys_moves_nothing(self):
        still = rig.read_rig(source(clips={"cpause1": ((), ())}))
        self.assertFalse(still["clips"]["cpause1"]["moves"])

    def test_supermodel_is_read(self):
        self.assertEqual(self.rig["supermodel"], "null")
        self.assertEqual(rig.read_rig(source(supermodel="c_cat"))["supermodel"], "c_cat")

    def test_with_a_supermodel_every_node_but_a_skin_is_a_bone(self):
        skeleton = {**SKELETON, "horn": "torso"}
        self.assertNotIn("horn", rig.read_rig(source(skeleton=skeleton))["bones"])
        inherited = rig.read_rig(source(skeleton=skeleton, clips={}, supermodel="c_cat"))
        self.assertEqual(inherited["bones"], set(skeleton) - {"body"})

    def test_a_weighted_bone_no_clip_moves_is_still_a_bone(self):
        self.assertIn("tail", rig.read_rig(source(clips={"cwalk": ((), ("leg",))}))["bones"])


class LostTests(unittest.TestCase):
    def lost(self, **changes):
        return rig.compare(source(), source(**changes))

    def test_the_same_rig_loses_nothing(self):
        self.assertEqual(self.lost(), [])

    def test_added_bones_and_clips_lose_nothing(self):
        skeleton = {**SKELETON, "toe": "foot"}
        clips = {**CLIPS, "cdead": ((), ("torso",))}
        self.assertEqual(self.lost(skeleton=skeleton, clips=clips), [])

    def test_a_renamed_mesh_node_loses_nothing(self):
        skeleton = {**without(SKELETON, "body"), "hide": "c_test"}
        self.assertEqual(self.lost(skeleton=skeleton, mesh="hide"), [])

    def test_a_dropped_bone_is_named(self):
        found = self.lost(skeleton=without(SKELETON, "foot"), clips={**CLIPS, "cwalk": (("snd_footstep",), ("leg",))})
        self.assertEqual(found, ["drops 1 of the 6 bones of the model it replaces: foot"])

    def test_a_flat_rig_is_named_bone_by_bone(self):
        flat = {name: (None if name == "c_test" else "c_test") for name in SKELETON}
        found = self.lost(skeleton=flat)
        self.assertEqual(len(found), 1)
        self.assertTrue(found[0].startswith("hangs 4 bones under another parent: foot (under c_test, was under leg)"), found[0])

    def test_a_long_list_is_cut_short_with_a_count(self):
        skeleton = {**SKELETON, **{f"spine{index:02d}": "torso" for index in range(12)}}
        clips = {"cwalk": ((), tuple(name for name in skeleton if name.startswith("spine")))}
        found = rig.compare(source(skeleton=skeleton, clips=clips), source(clips={"cwalk": ((), ("leg",))}))
        self.assertEqual(found, ["drops 12 of the 17 bones of the model it replaces: spine00, spine01, spine02, spine03, spine04, "
                                 "spine05, spine06, spine07 and 4 more"])

    def test_a_dropped_clip_is_named(self):
        self.assertEqual(self.lost(clips=without(CLIPS, "ca1slashl")), ["drops 1 of the 3 clips of the model it replaces: ca1slashl"])

    def test_a_lost_hit_event_is_named(self):
        found = self.lost(clips={**CLIPS, "ca1slashl": ((), ("torso",))})
        self.assertEqual(found, ["1 clips lost events: ca1slashl (hit)"])

    def test_an_added_event_loses_nothing(self):
        self.assertEqual(self.lost(clips={**CLIPS, "ca1slashl": (("hit", "snd_footstep"), ("torso",))}), [])

    def test_a_clip_that_stopped_moving_is_named(self):
        found = self.lost(clips={**CLIPS, "cpause1": ((), ())})
        self.assertEqual(found, ["1 clips no longer move any bone: cpause1"])

    def test_a_node_dropped_from_a_model_with_a_supermodel_is_named(self):
        skeleton = {**SKELETON, "horn": "torso"}
        found = rig.compare(source(skeleton=skeleton, clips={}, supermodel="c_cat"), source(clips={}, supermodel="c_cat"))
        self.assertEqual(found, ["drops 1 of the 7 bones of the model it replaces: horn"])

    def test_a_changed_supermodel_is_named(self):
        found = rig.compare(source(supermodel="c_cat"), source())
        self.assertEqual(found, ["supermodel changed from c_cat to null, which changes every clip it inherits"])

    def test_an_unreadable_file_is_a_finding(self):
        found = rig.compare(source(), b"\0\0\0\0 not a model")
        self.assertEqual(len(found), 1)
        self.assertTrue(found[0].startswith("cannot read the new model, so its skeleton and clips were not compared"), found[0])


class JudgeTests(unittest.TestCase):
    def setUp(self):
        self.original = source()
        self.flat = source(skeleton={name: (None if name == "c_test" else "c_test") for name in SKELETON})
        self.digest = hashlib.sha256(self.original).hexdigest()

    def test_a_kept_rig_has_no_problem(self):
        self.assertEqual(rig.judge("c_test", self.original, source(clips={**CLIPS, "cdead": ((), ("torso",))}), None), [])

    def test_a_changed_rig_fails_and_prints_the_entry_to_add(self):
        found = rig.judge("c_test", self.original, self.flat, None)
        self.assertEqual(len(found), 2)
        self.assertTrue(found[0].startswith("c_test: hangs 4 bones under another parent"))
        self.assertIn(f'"c_test": {{"replaces": "{self.digest}", "reason": "..."}}', found[1])

    def test_an_entry_for_this_replacement_accepts_it(self):
        entry = {"replaces": self.digest, "reason": "restores the skeleton the creature had before its replacement"}
        self.assertEqual(rig.judge("c_test", self.original, self.flat, entry), [])

    def test_an_entry_for_another_replacement_does_not(self):
        entry = {"replaces": "0" * 64, "reason": "an earlier replacement"}
        found = rig.judge("c_test", self.original, self.flat, entry)
        self.assertTrue(found[0].startswith("c_test: hangs 4 bones under another parent"))
        self.assertIn(f"covers another replacement; the file it replaces now is {self.digest}", found[-1])

    def test_an_entry_for_another_replacement_is_ignored_when_the_rig_is_kept(self):
        self.assertEqual(rig.judge("c_test", self.original, self.original, {"replaces": "0" * 64, "reason": "an earlier replacement"}), [])

    def test_an_entry_that_is_not_needed_fails(self):
        entry = {"replaces": self.digest, "reason": "was needed once"}
        found = rig.judge("c_test", self.original, source(clips={**CLIPS, "cdead": ((), ("torso",))}), entry)
        self.assertEqual(found, ["c_test: keeps the skeleton and clips of the model it replaces, so its entry in CreatureRigChanges.json is not needed"])

    def test_an_entry_without_a_reason_accepts_nothing(self):
        found = rig.judge("c_test", self.original, self.flat, {"replaces": self.digest, "reason": " "})
        self.assertTrue(found and found[0].startswith("c_test: hangs 4 bones under another parent"))


class ManifestTests(unittest.TestCase):
    def test_an_entry_needs_the_replaced_hash_and_a_reason(self):
        good = {"replaces": "a" * 64, "reason": "why"}
        self.assertEqual(rig.malformed({"c_a": good}), [])
        for bad in ({"reason": "why"}, {"replaces": "a" * 64}, {"replaces": "abc", "reason": "why"}, {"replaces": "a" * 64, "reason": ""}, "why"):
            self.assertEqual(len(rig.malformed({"c_a": bad})), 1, bad)

    def test_the_checked_in_manifest_is_well_formed(self):
        self.assertEqual(rig.malformed(json.loads(rig.MANIFEST.read_text(encoding="utf-8"))["models"]), [])


class BuildTests(unittest.TestCase):
    def test_the_hak_build_runs_the_check(self):
        self.assertIn("python -B tools/CheckCreatureRigKept.py", (HAKS / "BuildHaks.cmd").read_text())


class ChangedPathTests(unittest.TestCase):
    def test_paths_keep_their_case_and_leave_out_deleted_and_other_files(self):
        diff = ["sw_cr_creature/C_Iriaz.mdl", "sw_cr_creature/sw_gizka.dds"]
        status = [" M sw_cr_creature/c_gizka.mdl", "?? sw_cr_creature/c_new.mdl", " D sw_cr_creature/c_gone.mdl",
                  "R  sw_cr_creature/c_old.mdl -> sw_cr_creature/c_renamed.mdl", "A  sw_cr_creature/c_new.mtr"]
        self.assertEqual(rig.changed_paths(diff, status), ["sw_cr_creature/C_Iriaz.mdl", "sw_cr_creature/c_gizka.mdl",
                                                           "sw_cr_creature/c_new.mdl", "sw_cr_creature/c_renamed.mdl"])


class CompiledModelTests(unittest.TestCase):
    """The Gizka is a compiled model on its original skeleton: two toe chains per foot, a jaw and a tongue."""

    @classmethod
    def setUpClass(cls):
        cls.data = (CREATURES / "c_gizka.mdl").read_bytes()
        cls.rig = rig.read_rig(cls.data)

    def test_the_skeleton_is_read_with_its_parents(self):
        self.assertEqual(self.rig["nodes"]["rootdummy"], "cutscenedummy")
        for bone in ("rootdummy", "jaw_g", "head_g", "taillwr_g", "lfootlwr_g", "rfootlwr_g"):
            self.assertIn(bone, self.rig["bones"])

    def test_skin_meshes_are_not_bones(self):
        for mesh in ("rleg", "lleg", "body", "tongue"):
            self.assertIn(mesh, self.rig["nodes"])
            self.assertNotIn(mesh, self.rig["bones"])

    def test_attack_clips_carry_their_hit_event(self):
        for clip in ("ca1slashl", "ca1slashr", "ca1stab", "ccloseh", "cclosel", "creach"):
            self.assertIn("hit", self.rig["clips"][clip]["events"], clip)
            self.assertTrue(self.rig["clips"][clip]["moves"], clip)

    def test_supermodel_is_read(self):
        self.assertEqual(self.rig["supermodel"], "null")

    def test_a_model_keeps_its_own_rig(self):
        self.assertEqual(rig.compare(self.data, self.data), [])

    def test_a_compiled_model_is_compared_with_an_ascii_one(self):
        found = rig.compare(self.data, source())
        self.assertTrue(found[0].startswith(f"drops {len(self.rig['bones']) - 1} of the {len(self.rig['bones'])} bones"), found[0])


if __name__ == "__main__":
    unittest.main()
