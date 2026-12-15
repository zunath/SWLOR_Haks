"""A replaced creature model keeps the skeleton and clips of the model it replaces.

Sixty creature appearances were replaced with generated models on rigs of their own: bones dropped, every joint
hung under the root, attack clips without a `hit` event. The creatures hobbled and slid. CheckCreatureRigKept
compares a changed model with the file it replaces; these tests cover what it reads from a model and what it
reports. Run the check itself for the changed models of a branch.
"""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import CheckCreatureRigKept as rig
from CheckCreatureGroundContact import CREATURES, HAKS

# parent of each node; the mesh hangs under the root and is weighted to the leg and the tail
SKELETON = {"c_test": None, "rootdummy": "c_test", "torso": "rootdummy", "leg": "torso", "foot": "leg", "tail": "torso", "body": "c_test"}
CLIPS = {"cwalk": (("snd_footstep",), ("leg", "foot")), "ca1slashl": (("hit",), ("torso",)), "cpause1": ((), ("tail",))}


def source(skeleton=SKELETON, clips=CLIPS, weights=("leg", "tail"), supermodel="NULL", mesh="body", counted=True) -> bytes:
    """An ASCII creature model with the given node parents, clips (events, moved nodes, and optionally nodes held at
    one fixed value) and skin bones. `counted` writes key lists with their row count; without it they end in `endlist`."""
    lines = ["newmodel c_test", f"setsupermodel c_test {supermodel}", "beginmodelgeom c_test"]
    for name, parent in skeleton.items():
        lines += [f"node {'skin' if name == mesh else 'dummy'} {name}", f"  parent {parent or 'NULL'}"]
        if name == mesh and weights:
            lines += ["  verts 2", "    0 0 0", "    1 0 0", "  weights 2"] + ["    " + " ".join(f"{bone} 0.5" for bone in weights[:2])] * 2
        lines.append("endnode")
    lines.append("endmodelgeom c_test")
    for clip, (events, moved, *held) in clips.items():
        lines += [f"newanim {clip} c_test", "  length 1.0"] + [f"  event 0.5 {event}" for event in events]
        for name, parent in skeleton.items():
            lines += [f"  node dummy {name}", f"    parent {parent or 'NULL'}"]
            if name in moved:
                lines += ["    orientationkey 2" if counted else "    orientationkey", "      0.0 0 0 1 0", "      1.0 0 0 1 0.5"]
                lines += [] if counted else ["    endlist"]
            if held and name in held[0]:
                lines.append("    orientation 0 0 1 0.3")
            lines.append("  endnode")
        lines.append(f"doneanim {clip} c_test")
    return ("\n".join(lines + ["donemodel c_test"]) + "\n").encode("ascii")


def texts(original: bytes, new: bytes) -> list[str]:
    """What the check reports for a replacement, without the kind of each finding."""
    return [text for _, text in rig.compare(original, new)]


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
        self.assertEqual(self.rig["clips"]["ca1slashl"], {"events": {"hit": 1}, "posed": True, "moves": True})
        self.assertEqual(self.rig["clips"]["cwalk"]["events"], {"snd_footstep": 1})

    def test_repeated_events_are_counted(self):
        twice = rig.read_rig(source(clips={"ca1slashl": (("hit", "hit", "snd_footstep"), ("torso",))}))
        self.assertEqual(twice["clips"]["ca1slashl"]["events"], {"hit": 2, "snd_footstep": 1})

    def test_a_clip_without_keys_moves_nothing(self):
        still = rig.read_rig(source(clips={"cpause1": ((), ())}))
        self.assertEqual(still["clips"]["cpause1"], {"events": {}, "posed": False, "moves": False})

    def test_a_fixed_value_holds_a_bone_without_moving_it(self):
        held = rig.read_rig(source(clips={"cdead": ((), (), ("torso",))}))
        self.assertEqual(held["clips"]["cdead"], {"events": {}, "posed": True, "moves": False})
        self.assertIn("torso", held["bones"])

    def test_a_key_list_without_a_count_is_read_to_its_end(self):
        self.assertEqual(rig.read_rig(source(counted=False)), self.rig)

    def test_a_single_key_does_not_move_a_bone(self):
        text = source(clips={"cdead": ((), ("torso",))}).decode("ascii").replace("orientationkey 2\n      0.0 0 0 1 0\n      1.0 0 0 1 0.5", "orientationkey 1\n      0.0 0 0 1 0")
        self.assertEqual(rig.read_rig(text.encode("ascii"))["clips"]["cdead"], {"events": {}, "posed": True, "moves": False})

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
        return texts(source(), source(**changes))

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
        found = texts(source(skeleton=skeleton, clips=clips), source(clips={"cwalk": ((), ("leg",))}))
        self.assertEqual(found, ["drops 12 of the 17 bones of the model it replaces: spine00, spine01, spine02, spine03, spine04, "
                                 "spine05, spine06, spine07 and 4 more"])

    def test_a_dropped_clip_is_named(self):
        self.assertEqual(self.lost(clips=without(CLIPS, "ca1slashl")), ["drops 1 of the 3 clips of the model it replaces: ca1slashl"])

    def test_a_lost_hit_event_is_named(self):
        found = self.lost(clips={**CLIPS, "ca1slashl": ((), ("torso",))})
        self.assertEqual(found, ["1 clips lost events: ca1slashl (hit)"])

    def test_one_of_two_hit_events_lost_is_named(self):
        twice = {**CLIPS, "ca1slashl": (("hit", "hit"), ("torso",))}
        self.assertEqual(texts(source(clips=twice), source()), ["1 clips lost events: ca1slashl (hit)"])
        self.assertEqual(texts(source(clips=twice), source(clips={**CLIPS, "ca1slashl": ((), ("torso",))})),
                         ["1 clips lost events: ca1slashl (2 hit)"])

    def test_an_added_event_loses_nothing(self):
        self.assertEqual(self.lost(clips={**CLIPS, "ca1slashl": (("hit", "snd_footstep"), ("torso",))}), [])

    def test_a_clip_that_stopped_moving_is_named(self):
        found = self.lost(clips={**CLIPS, "cpause1": ((), ())})
        self.assertEqual(found, ["1 clips no longer move any bone: cpause1"])

    def test_a_clip_left_holding_a_fixed_pose_no_longer_moves(self):
        found = self.lost(clips={**CLIPS, "cpause1": ((), (), ("tail",))})
        self.assertEqual(found, ["1 clips no longer move any bone: cpause1"])

    def test_a_pose_clip_that_lost_its_pose_is_named(self):
        pose = {**CLIPS, "cdead": ((), (), ("torso", "leg"))}
        self.assertEqual(texts(source(clips=pose), source(clips=pose)), [])
        found = texts(source(clips=pose), source(clips={**CLIPS, "cdead": ((), ())}))
        self.assertEqual(found, ["1 clips no longer hold any bone in a pose: cdead"])

    def test_a_node_dropped_from_a_model_with_a_supermodel_is_named(self):
        skeleton = {**SKELETON, "horn": "torso"}
        found = texts(source(skeleton=skeleton, clips={}, supermodel="c_cat"), source(clips={}, supermodel="c_cat"))
        self.assertEqual(found, ["drops 1 of the 7 bones of the model it replaces: horn"])

    def test_a_changed_supermodel_is_named(self):
        found = texts(source(supermodel="c_cat"), source())
        self.assertEqual(found, ["supermodel changed from c_cat to null, which changes every clip it inherits"])

    def test_every_finding_carries_its_kind(self):
        skeleton = {name: (None if name == "c_test" else "c_test") for name in without(SKELETON, "foot")}
        clips = {"cwalk": ((), ("leg",)), "cpause1": ((), ())}
        found = rig.compare(source(), source(skeleton=skeleton, clips=clips, supermodel="c_cat"))
        self.assertEqual([kind for kind, _ in found], ["bones", "parents", "clips", "events", "motion", "supermodel"])
        self.assertEqual(rig.compare(source(), b"\0\0\0\0 not a model")[0][0], "unreadable")

    def test_an_unreadable_file_is_a_finding(self):
        found = texts(source(), b"\0\0\0\0 not a model")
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
        self.assertIn(f'"c_test": {{"replaces": "{self.digest}", "allows": ["parents"], "reason": "..."}}', found[1])

    def test_an_entry_for_this_replacement_accepts_it(self):
        entry = {"replaces": self.digest, "allows": ["parents"], "reason": "restores the skeleton the creature had before its replacement"}
        self.assertEqual(rig.judge("c_test", self.original, self.flat, entry), [])

    def test_an_entry_excuses_only_the_kinds_it_allows(self):
        new = source(skeleton={name: (None if name == "c_test" else "c_test") for name in SKELETON}, clips={**CLIPS, "ca1slashl": ((), ("torso",))})
        entry = {"replaces": self.digest, "allows": ["events"], "reason": "the new strike makes no sound"}
        found = rig.judge("c_test", self.original, new, entry)
        self.assertEqual(len(found), 2)
        self.assertTrue(found[0].startswith("c_test: hangs 4 bones under another parent"), found[0])
        self.assertIn("allows only events", found[1])
        self.assertIn('"allows": ["parents", "events"]', found[1])
        self.assertEqual(rig.judge("c_test", self.original, new, {**entry, "allows": ["events", "parents"]}), [])

    def test_an_allowed_kind_that_is_kept_fails(self):
        entry = {"replaces": self.digest, "allows": ["parents", "bones", "clips"], "reason": "a new rig"}
        found = rig.judge("c_test", self.original, self.flat, entry)
        self.assertEqual(found, ["c_test: its entry in CreatureRigChanges.json allows bones, clips, which this replacement keeps; take that out"])

    def test_an_entry_for_another_replacement_does_not(self):
        entry = {"replaces": "0" * 64, "allows": ["parents"], "reason": "an earlier replacement"}
        found = rig.judge("c_test", self.original, self.flat, entry)
        self.assertTrue(found[0].startswith("c_test: hangs 4 bones under another parent"))
        self.assertIn(f"c_test: its entry in CreatureRigChanges.json covers another replacement; the file it replaces now is {self.digest}", found)

    def test_an_entry_for_another_replacement_is_ignored_when_the_rig_is_kept(self):
        entry = {"replaces": "0" * 64, "allows": ["bones"], "reason": "an earlier replacement"}
        self.assertEqual(rig.judge("c_test", self.original, self.original, entry), [])

    def test_an_entry_that_is_not_needed_fails(self):
        entry = {"replaces": self.digest, "allows": ["bones"], "reason": "was needed once"}
        found = rig.judge("c_test", self.original, source(clips={**CLIPS, "cdead": ((), ("torso",))}), entry)
        self.assertEqual(found, ["c_test: keeps the skeleton and clips of the model it replaces, so its entry in CreatureRigChanges.json is not needed"])

    def test_a_supermodel_names_the_creatures_under_it(self):
        found = rig.judge("c_root", self.original, self.flat, None, ["c_b", "c_a"])
        self.assertEqual(found[1], "c_root: 2 creature models inherit their clips from it: c_a, c_b")
        self.assertEqual(rig.judge("c_root", self.original, self.original, None, ["c_a"]), [])

    def test_an_entry_can_name_more_than_one_replaced_file(self):
        entry = {"replaces": ["0" * 64, self.digest], "allows": ["parents", "bones"], "reason": "one model now stands in for two"}
        self.assertEqual(rig.malformed({"c_test": entry}), [])
        self.assertEqual(rig.judge("c_test", self.original, self.flat, entry), [])
        self.assertEqual(len(rig.malformed({"c_test": {**entry, "replaces": []}})), 1)
        self.assertEqual(len(rig.malformed({"c_test": {**entry, "replaces": ["abc"]}})), 1)

    def test_a_repointed_row_names_the_model_it_showed_before(self):
        found = rig.judge("c_new", self.original, self.flat, None, replaced="c_old, the model its appearance row showed before")
        self.assertIn("keep the skeleton and clips of c_old, the model its appearance row showed before", found[-1])
        dropped = rig.judge("c_new", self.original, source(skeleton=without(SKELETON, "foot"), clips={**CLIPS, "cwalk": (("snd_footstep",), ("leg",))}),
                            None, replaced="c_old, the model its appearance row showed before")
        self.assertEqual(dropped[0], "c_new: drops 1 of the 6 bones of c_old, the model its appearance row showed before: foot")

    def test_an_entry_without_a_reason_accepts_nothing(self):
        found = rig.judge("c_test", self.original, self.flat, {"replaces": self.digest, "allows": ["parents"], "reason": " "})
        self.assertTrue(found and found[0].startswith("c_test: hangs 4 bones under another parent"))


class ManifestTests(unittest.TestCase):
    def test_an_entry_needs_the_replaced_hash_the_kinds_allowed_and_a_reason(self):
        good = {"replaces": "a" * 64, "allows": ["bones", "clips"], "reason": "why"}
        self.assertEqual(rig.malformed({"c_a": good}), [])
        for bad in (without(good, "replaces"), without(good, "allows"), without(good, "reason"), {**good, "replaces": "abc"},
                    {**good, "reason": ""}, {**good, "allows": []}, {**good, "allows": ["everything"]}, {**good, "allows": ["bones", "bones"]},
                    {**good, "allows": "bones"}, "why"):
            self.assertEqual(len(rig.malformed({"c_a": bad})), 1, bad)

    def test_the_checked_in_manifest_is_well_formed(self):
        self.assertEqual(rig.malformed(json.loads(rig.MANIFEST.read_text(encoding="utf-8"))["models"]), [])


class BuildTests(unittest.TestCase):
    def test_the_hak_build_runs_the_check_and_marks_a_build_that_succeeded(self):
        lines = [line.strip() for line in (HAKS / "BuildHaks.cmd").read_text().splitlines()]
        self.assertIn("python -B tools/CheckCreatureRigKept.py", lines)
        # the mark is the last step, so only a build that got through every check and the packing moves it
        self.assertEqual(lines[-1], "python -B tools/CheckCreatureRigKept.py --built")
        self.assertEqual(lines[-3], "if errorlevel 1 exit /b %errorlevel%")

    def test_the_build_mark_belongs_to_one_working_tree(self):
        self.assertTrue(rig.BUILD_REF.startswith("refs/worktree/"))


class AppearanceRowTests(unittest.TestCase):
    TABLE = "2DA V2.0\n\n   LABEL  STRING_REF  NAME  RACE  ENVMAP\n{rows}\n"

    def table(self, *rows: str) -> dict:
        return rig.row_models(self.TABLE.format(rows="\n".join(rows)))

    def test_each_row_gives_its_model_in_lower_case(self):
        found = self.table('10040 "[SWLOR] Gizka" **** c_gizka C_Gizka ****', "10041 Empty **** **** **** ****", '5 "Two words" 12 x P_Body default')
        self.assertEqual(found, {"10040": "c_gizka", "5": "p_body"})

    def test_a_table_without_a_model_column_gives_nothing(self):
        self.assertEqual(rig.row_models("2DA V2.0\n\n   LABEL  NAME\n0 a b\n"), {})

    def test_a_row_pointed_at_another_model_pairs_it_with_the_one_before(self):
        before = self.table("1 a 0 n c_old e", "2 b 0 n c_same e", "3 c 0 n c_gone e", "4 d 0 n c_old e")
        after = self.table("1 a 0 n c_new e", "2 b 0 n c_same e", "4 d 0 n c_new e", "9 z 0 n c_added e")
        self.assertEqual(rig.repointed(before, after), [("c_new", "c_old")])

    def test_the_shipped_table_is_read(self):
        found = rig.row_models((HAKS / rig.APPEARANCE).read_text(encoding="latin-1"))
        self.assertEqual(found["10040"], "c_gizka")
        self.assertEqual(found["10339"], "c_gizka")


class ChangedPathTests(unittest.TestCase):
    def test_paths_keep_their_case_and_leave_out_deleted_and_other_files(self):
        diff = ["M\tsw_cr_creature/C_Iriaz.mdl", "M\tsw_cr_creature/sw_gizka.dds", "A\tsw_cr_creature/c_added.mdl"]
        status = [" M sw_cr_creature/c_gizka.mdl", "?? sw_cr_creature/c_new.mdl", " D sw_cr_creature/c_gone.mdl", "A  sw_cr_creature/c_new.mtr"]
        self.assertEqual(rig.replaced_paths(diff, status), {path: path for path in (
            "sw_cr_creature/C_Iriaz.mdl", "sw_cr_creature/c_added.mdl", "sw_cr_creature/c_gizka.mdl", "sw_cr_creature/c_new.mdl")})

    def test_a_renamed_model_is_compared_with_the_path_it_was_renamed_from(self):
        diff = ["R087\tsw_cr_creature/c_old.mdl\tsw_cr_creature/c_new.mdl"]
        self.assertEqual(rig.replaced_paths(diff, []), {"sw_cr_creature/c_new.mdl": "sw_cr_creature/c_old.mdl"})
        self.assertEqual(rig.replaced_paths([], ["R  sw_cr_creature/c_old.mdl -> sw_cr_creature/c_new.mdl"]),
                         {"sw_cr_creature/c_new.mdl": "sw_cr_creature/c_old.mdl"})

    def test_a_rename_in_the_working_tree_after_a_committed_one_keeps_the_first_path(self):
        diff = ["R090\tsw_cr_creature/c_first.mdl\tsw_cr_creature/c_second.mdl"]
        status = ["R  sw_cr_creature/c_second.mdl -> sw_cr_creature/c_third.mdl", " M sw_cr_creature/c_second.mdl"]
        found = rig.replaced_paths(diff, status)
        self.assertEqual(found["sw_cr_creature/c_third.mdl"], "sw_cr_creature/c_first.mdl")
        self.assertEqual(found["sw_cr_creature/c_second.mdl"], "sw_cr_creature/c_first.mdl")

    def test_a_model_is_found_whatever_the_case_of_its_file_name(self):
        mixed = next(path.name for path in CREATURES.iterdir() if path.suffix.lower() == ".mdl" and path.name != path.name.lower())
        name = mixed[:-4]
        self.assertEqual(rig.tree_path(name.lower()), f"sw_cr_creature/{mixed}")
        self.assertEqual(rig.tree_path(name.upper()), f"sw_cr_creature/{mixed}")
        self.assertEqual(rig.tree_path(name.lower(), "HEAD"), f"sw_cr_creature/{mixed}")
        self.assertIsNone(rig.tree_path("c_no_such_model"))
        self.assertIsNone(rig.tree_path("c_no_such_model", "HEAD"))


class SupermodelTests(unittest.TestCase):
    """A model outside the creature folder matters when creature models inherit their clips from it."""

    def test_creatures_are_listed_under_every_supermodel_above_them(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for path, parent in (("sw_cr_creature/c_a.mdl", "c_mid"), ("sw_cr_creature/C_B.mdl", "c_mid"), ("sw_cr_creature/c_alone.mdl", "NULL"),
                                 ("sw_pt_root/c_mid.mdl", "c_root"), ("sw_pt_root/c_root.mdl", "NULL"), ("sw_pt_root/p_other.mdl", "c_root"),
                                 ("sw_cr_creature/c_loop.mdl", "c_loop")):
                (root / path).parent.mkdir(exist_ok=True)
                (root / path).write_bytes(source(supermodel=parent))
            found = rig.inheriting(rig.model_files(root), root / "sw_cr_creature")
        self.assertEqual(found, {"c_mid": {"c_a", "c_b"}, "c_root": {"c_a", "c_b"}})

    def test_the_supermodel_of_a_compiled_model_is_read_from_its_header(self):
        data = (CREATURES / "c_gizka.mdl").read_bytes()
        self.assertEqual(rig.supermodel_of(data[:rig.HEADER]), "null")
        patched = data[:180] + b"c_cat".ljust(64, b"\0") + data[244:]
        self.assertEqual(rig.supermodel_of(patched[:rig.HEADER]), "c_cat")
        self.assertEqual(texts(data, patched)[-1], "supermodel changed from null to c_cat, which changes every clip it inherits")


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
        self.assertEqual(texts(self.data, self.data), [])

    def test_a_compiled_model_is_compared_with_an_ascii_one(self):
        found = texts(self.data, source())
        self.assertTrue(found[0].startswith(f"drops {len(self.rig['bones']) - 1} of the {len(self.rig['bones'])} bones"), found[0])


if __name__ == "__main__":
    unittest.main()
