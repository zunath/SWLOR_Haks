"""A replaced creature model keeps the clips the creature had, on whatever skeleton it stands.

The engine asks a creature for clips by name and times a strike by the `hit` event of the attack clip.
CheckCreatureClipsKept compares a changed model with the file it replaces; these tests cover what it reads from a
model and what it reports. A new skeleton is not a fault and must not fail, and no clip but an attack has to move.
Run the check itself for the changed models of a branch.
"""
import hashlib
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import CheckCreatureClipsKept as rig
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
    """What fails for a replacement, without the kind of each finding."""
    return [text for kind, text in rig.compare(original, new) if kind != rig.NOTE]


def noted(original: bytes, new: bytes) -> list[str]:
    """What the check prints for a replacement without failing it."""
    return [text for kind, text in rig.compare(original, new) if kind == rig.NOTE]


FLAT = {name: (None if name == "c_test" else "c_test") for name in SKELETON}
NO_STRIKE = {name: clip for name, clip in CLIPS.items() if name != "ca1slashl"}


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
        self.assertEqual(self.rig["clips"]["ca1slashl"], {"events": {"hit": 1}, "moves": True})
        self.assertEqual(self.rig["clips"]["cwalk"]["events"], {"snd_footstep": 1})

    def test_repeated_events_are_counted(self):
        twice = rig.read_rig(source(clips={"ca1slashl": (("hit", "hit", "snd_footstep"), ("torso",))}))
        self.assertEqual(twice["clips"]["ca1slashl"]["events"], {"hit": 2, "snd_footstep": 1})

    def test_a_clip_without_keys_moves_nothing(self):
        still = rig.read_rig(source(clips={"cpause1": ((), ())}))
        self.assertEqual(still["clips"]["cpause1"], {"events": {}, "moves": False})

    def test_a_fixed_value_holds_a_bone_without_moving_it(self):
        held = rig.read_rig(source(clips={"cdead": ((), (), ("torso",))}))
        self.assertEqual(held["clips"]["cdead"], {"events": {}, "moves": False})
        self.assertIn("torso", held["bones"])

    def test_a_key_list_without_a_count_is_read_to_its_end(self):
        self.assertEqual(rig.read_rig(source(counted=False)), self.rig)

    def test_a_single_key_does_not_move_a_bone(self):
        text = source(clips={"cdead": ((), ("torso",))}).decode("ascii").replace("orientationkey 2\n      0.0 0 0 1 0\n      1.0 0 0 1 0.5", "orientationkey 1\n      0.0 0 0 1 0")
        self.assertEqual(rig.read_rig(text.encode("ascii"))["clips"]["cdead"], {"events": {}, "moves": False})

    def test_keys_that_repeat_one_value_do_not_move_a_bone(self):
        frozen = source(clips={"cwalk": ((), ("leg",))}).decode("ascii").replace("1.0 0 0 1 0.5", "1.0 0 0 1 0")
        self.assertEqual(rig.read_rig(frozen.encode("ascii"))["clips"]["cwalk"], {"events": {}, "moves": False})
        listed = source(clips={"cwalk": ((), ("leg",))}, counted=False).decode("ascii").replace("1.0 0 0 1 0.5", "1.0 0 0 1 0")
        self.assertEqual(rig.read_rig(listed.encode("ascii"))["clips"]["cwalk"]["moves"], False)
        strike = source().decode("ascii").replace("1.0 0 0 1 0.5", "1.0 0 0 1 0")
        self.assertEqual(texts(source(), strike.encode("ascii")), ["1 attack clips no longer move any bone: ca1slashl"])

    def test_keys_differ_when_any_value_does(self):
        self.assertFalse(rig.varies([]))
        self.assertFalse(rig.varies([(0.0, 0.0, 1.0)]))
        self.assertFalse(rig.varies([(0.0, 0.0, 1.0), (0.0, 0.0, 1.0 + 1e-7)]))
        self.assertTrue(rig.varies([(0.0, 0.0, 1.0), (0.0, 0.0, 1.0), (0.0, 0.1, 1.0)]))

    def test_a_quaternion_and_its_negative_are_the_same_turn(self):
        self.assertTrue(rig.varies([(0.0, 0.0, 0.6, 0.8), (0.0, 0.0, -0.6, -0.8)]))
        self.assertFalse(rig.varies([(0.0, 0.0, 0.6, 0.8), (0.0, 0.0, -0.6, -0.8)], turning=True))
        self.assertTrue(rig.varies([(0.0, 0.0, 0.6, 0.8), (0.0, 0.6, 0.0, 0.8)], turning=True))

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

    def test_the_same_model_loses_nothing(self):
        self.assertEqual(rig.compare(source(), source()), [])

    def test_added_bones_and_clips_lose_nothing(self):
        skeleton = {**SKELETON, "toe": "foot"}
        clips = {**CLIPS, "cdead": ((), ("torso",))}
        self.assertEqual(rig.compare(source(), source(skeleton=skeleton, clips=clips)), [])

    def test_a_new_skeleton_is_a_note_not_a_fault(self):
        renamed = {"c_test": None, "root": "c_test", "spine": "root", "hip": "spine", "paw": "hip", "tailbase": "spine", "body": "c_test"}
        clips = {"cwalk": (("snd_footstep",), ("hip", "paw")), "ca1slashl": (("hit",), ("spine",)), "cpause1": ((), ("tailbase",))}
        new = source(skeleton=renamed, clips=clips, weights=("hip", "tailbase"))
        self.assertEqual(texts(source(), new), [])
        self.assertEqual(noted(source(), new), ["note: stands on another skeleton than the model it replaces (1 of 6 bones kept in place), "
                                                "so the old clips cannot have been reused as they were: film every clip"])
        self.assertEqual(rig.judge("c_test", source(), new, None), [])

    def test_a_dropped_or_moved_bone_is_a_note(self):
        self.assertEqual(self.lost(skeleton=without(SKELETON, "foot"), clips={**CLIPS, "cwalk": (("snd_footstep",), ("leg",))}), [])
        self.assertEqual(self.lost(skeleton=FLAT), [])
        self.assertIn("(2 of 6 bones kept in place)", noted(source(), source(skeleton=FLAT))[0])

    def test_a_dropped_clip_is_named(self):
        self.assertEqual(self.lost(clips=NO_STRIKE), ["drops 1 of the 3 clips of the model it replaces: ca1slashl"])

    def test_a_long_list_is_cut_short_with_a_count(self):
        many = {**CLIPS, **{f"cextra{index:02d}": ((), ("torso",)) for index in range(12)}}
        self.assertEqual(texts(source(clips=many), source()), ["drops 12 of the 15 clips of the model it replaces: cextra00, cextra01, cextra02, "
                                                               "cextra03, cextra04, cextra05, cextra06, cextra07 and 4 more"])

    def test_an_attack_clip_without_its_hit_event_is_named(self):
        found = self.lost(clips={**CLIPS, "ca1slashl": (("snd_footstep",), ("torso",))})
        self.assertEqual(found, ["1 attack clips lost their hit event: ca1slashl"])

    def test_a_new_strike_may_have_fewer_hits_and_other_sounds(self):
        twice = {**CLIPS, "ca1slashl": (("hit", "hit", "snd_footstep"), ("torso",))}
        self.assertEqual(texts(source(clips=twice), source()), [])
        self.assertEqual(self.lost(clips={**CLIPS, "cwalk": ((), ("leg", "foot"))}), [])
        self.assertEqual(self.lost(clips={**CLIPS, "ca1slashl": (("hit", "snd_footstep"), ("torso",))}), [])

    def test_an_attack_clip_that_stopped_moving_is_named(self):
        self.assertEqual(self.lost(clips={**CLIPS, "ca1slashl": (("hit",), ())}), ["1 attack clips no longer move any bone: ca1slashl"])
        self.assertEqual(self.lost(clips={**CLIPS, "ca1slashl": (("hit",), (), ("torso",))}), ["1 attack clips no longer move any bone: ca1slashl"])

    def test_any_other_clip_may_hold_still(self):
        # a knocked-down, dead or sleeping pose holds still, and so may an idle: how a creature moves is judged on film
        self.assertEqual(self.lost(clips={**CLIPS, "cpause1": ((), ())}), [])
        self.assertEqual(self.lost(clips={**CLIPS, "cpause1": ((), (), ("tail",))}), [])
        self.assertEqual(self.lost(clips={**CLIPS, "cwalk": (("snd_footstep",), ())}), [])

    def test_a_changed_supermodel_is_a_note(self):
        self.assertEqual(texts(source(supermodel="c_cat"), source()), [])
        self.assertEqual(noted(source(supermodel="c_cat"), source()),
                         ["note: supermodel changed from c_cat to null; the clips it inherits are not compared"])

    def test_every_finding_carries_its_kind(self):
        clips = {"ca1slashl": ((), ()), "cpause1": ((), ())}
        found = rig.compare(source(), source(skeleton=FLAT, clips=clips, supermodel="c_cat"))
        self.assertEqual([kind for kind, _ in found], ["note", "clips", "hit", "motion", "note"])
        self.assertEqual(rig.compare(source(), b"\0\0\0\0 not a model")[0][0], "unreadable")

    def test_an_unreadable_file_is_a_finding(self):
        found = texts(source(), b"\0\0\0\0 not a model")
        self.assertEqual(len(found), 1)
        self.assertTrue(found[0].startswith("cannot read the new model, so its clips were not compared"), found[0])


class JudgeTests(unittest.TestCase):
    def setUp(self):
        self.original = source()
        self.bad = source(clips=NO_STRIKE)
        self.digest = hashlib.sha256(self.original).hexdigest()

    def test_a_model_that_keeps_its_clips_has_no_problem(self):
        self.assertEqual(rig.judge("c_test", self.original, source(clips={**CLIPS, "cdead": ((), ("torso",))}), None), [])

    def test_a_new_skeleton_with_every_clip_has_no_problem(self):
        self.assertEqual(rig.judge("c_test", self.original, source(skeleton=FLAT), None), [])
        self.assertEqual(rig.notes("c_test", rig.compare(self.original, source(skeleton=FLAT)))[0][:60],
                         "c_test: note: stands on another skeleton than the model it r")

    def test_a_dropped_clip_fails_and_prints_the_entry_to_add(self):
        found = rig.judge("c_test", self.original, self.bad, None)
        self.assertEqual(len(found), 2)
        self.assertEqual(found[0], "c_test: drops 1 of the 3 clips of the model it replaces: ca1slashl")
        self.assertIn(f'"c_test": {{"replaces": "{self.digest}", "allows": ["clips"], "reason": "..."}}', found[1])

    def test_an_entry_for_this_replacement_accepts_it(self):
        entry = {"replaces": self.digest, "allows": ["clips"], "reason": "the creature no longer strikes; its blueprint has no attack"}
        self.assertEqual(rig.judge("c_test", self.original, self.bad, entry), [])

    def test_an_entry_excuses_only_the_kinds_it_allows(self):
        new = source(clips={"ca1slashl": ((), ("torso",)), "cpause1": ((), ("tail",))})
        entry = {"replaces": self.digest, "allows": ["hit"], "reason": "the strike is a roar now"}
        found = rig.judge("c_test", self.original, new, entry)
        self.assertEqual(len(found), 2)
        self.assertEqual(found[0], "c_test: drops 1 of the 3 clips of the model it replaces: cwalk")
        self.assertIn("allows only hit", found[1])
        self.assertIn('"allows": ["clips", "hit"]', found[1])
        self.assertEqual(rig.judge("c_test", self.original, new, {**entry, "allows": ["hit", "clips"]}), [])

    def test_an_allowed_kind_that_is_kept_fails(self):
        entry = {"replaces": self.digest, "allows": ["clips", "hit", "motion"], "reason": "a new clip set"}
        found = rig.judge("c_test", self.original, self.bad, entry)
        self.assertEqual(found, ["c_test: its entry in CreatureClipChanges.json allows hit, motion, which this replacement keeps; take that out"])

    def test_an_entry_for_another_replacement_does_not(self):
        entry = {"replaces": "0" * 64, "allows": ["clips"], "reason": "an earlier replacement"}
        found = rig.judge("c_test", self.original, self.bad, entry)
        self.assertEqual(found[0], "c_test: drops 1 of the 3 clips of the model it replaces: ca1slashl")
        self.assertIn(f"c_test: its entry in CreatureClipChanges.json covers another replacement; the file it replaces now is {self.digest}", found)

    def test_an_entry_for_another_replacement_is_ignored_when_the_clips_are_kept(self):
        entry = {"replaces": "0" * 64, "allows": ["clips"], "reason": "an earlier replacement"}
        self.assertEqual(rig.judge("c_test", self.original, self.original, entry), [])

    def test_an_entry_that_is_not_needed_fails(self):
        entry = {"replaces": self.digest, "allows": ["clips"], "reason": "was needed once"}
        found = rig.judge("c_test", self.original, source(clips={**CLIPS, "cdead": ((), ("torso",))}), entry)
        self.assertEqual(found, ["c_test: keeps the clips of the model it replaces, so its entry in CreatureClipChanges.json is not needed"])

    def test_a_supermodel_names_the_creatures_under_it(self):
        found = rig.judge("c_root", self.original, self.bad, None, ["c_b", "c_a"])
        self.assertEqual(found[1], "c_root: 2 creature models inherit their clips from it: c_a, c_b")
        self.assertEqual(rig.judge("c_root", self.original, self.original, None, ["c_a"]), [])

    def test_an_entry_can_name_more_than_one_replaced_file(self):
        entry = {"replaces": ["0" * 64, self.digest], "allows": ["clips", "hit"], "reason": "one model now stands in for two"}
        self.assertEqual(rig.malformed({"c_test": entry}), [])
        self.assertEqual(rig.judge("c_test", self.original, self.bad, entry), [])
        self.assertEqual(len(rig.malformed({"c_test": {**entry, "replaces": []}})), 1)
        self.assertEqual(len(rig.malformed({"c_test": {**entry, "replaces": ["abc"]}})), 1)

    def test_a_repointed_row_names_the_model_it_showed_before(self):
        found = rig.judge("c_new", self.original, self.bad, None, replaced="c_old, the model its appearance row showed before")
        self.assertEqual(found[0], "c_new: drops 1 of the 3 clips of c_old, the model its appearance row showed before: ca1slashl")
        self.assertIn("keep the clips of c_old, the model its appearance row showed before, on whatever skeleton", found[-1])

    def test_an_entry_without_a_reason_accepts_nothing(self):
        found = rig.judge("c_test", self.original, self.bad, {"replaces": self.digest, "allows": ["clips"], "reason": " "})
        self.assertEqual(found[0], "c_test: drops 1 of the 3 clips of the model it replaces: ca1slashl")


class ManifestTests(unittest.TestCase):
    def test_an_entry_needs_the_replaced_hash_the_kinds_allowed_and_a_reason(self):
        good = {"replaces": "a" * 64, "allows": ["clips", "hit"], "reason": "why"}
        self.assertEqual(rig.malformed({"c_a": good}), [])
        for bad in (without(good, "replaces"), without(good, "allows"), without(good, "reason"), {**good, "replaces": "abc"},
                    {**good, "reason": ""}, {**good, "allows": []}, {**good, "allows": ["everything"]}, {**good, "allows": ["bones"]},
                    {**good, "allows": ["clips", "clips"]}, {**good, "allows": "clips"}, "why"):
            self.assertEqual(len(rig.malformed({"c_a": bad})), 1, bad)

    def test_the_checked_in_manifest_is_well_formed(self):
        self.assertEqual(rig.malformed(json.loads(rig.MANIFEST.read_text(encoding="utf-8"))["models"]), [])


class BuildTests(unittest.TestCase):
    def test_the_hak_build_runs_the_check_and_marks_a_build_that_succeeded(self):
        lines = [line.strip() for line in (HAKS / "BuildHaks.cmd").read_text().splitlines()]
        self.assertIn("python -B tools/CheckCreatureClipsKept.py", lines)
        # the mark is the last step, so only a build that got through every check and the packing moves it
        self.assertEqual(lines[-1], "python -B tools/CheckCreatureClipsKept.py --built")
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

    def test_deleted_and_renamed_models_are_listed_as_gone(self):
        diff = ["D\tsw_pt_root/pme0.mdl", "R100\tsw_pt_root/pfa0.mdl\tsw_pt_root/pfa1.mdl", "M\tsw_cr_creature/c_gizka.mdl", "D\tsw_pt_root/pme0.dds"]
        status = [" D sw_cr_creature/c_gone.mdl", "R  sw_pt_root/a.mdl -> sw_pt_root/b.mdl", "?? sw_cr_creature/c_new.mdl"]
        self.assertEqual(rig.removed_paths(diff, status), {"sw_cr_creature/c_gone.mdl": None, "sw_pt_root/a.mdl": "sw_pt_root/b.mdl",
                                                           "sw_pt_root/pfa0.mdl": "sw_pt_root/pfa1.mdl", "sw_pt_root/pme0.mdl": None})
        self.assertEqual(rig.removed_paths([], []), {})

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

    def test_a_supermodel_that_is_gone_fails_and_names_the_creatures_under_it(self):
        original = source()
        digest = hashlib.sha256(original).hexdigest()
        found = rig.gone("pme0", original, None, ["c_a", "c_b"], None)
        self.assertEqual(found[0], "pme0: was deleted while 2 creature models still inherit their clips from it: c_a, c_b")
        self.assertIn(f'"pme0": {{"replaces": "{digest}", "allows": ["clips"], "reason": "..."}}', found[1])
        renamed = rig.gone("pme0", original, "sw_pt_root/PME1.mdl", ["c_a"], None)
        self.assertEqual(renamed[0], "pme0: was renamed to pme1 while 1 creature models still inherit their clips from it: c_a")
        entry = {"replaces": digest, "allows": ["clips"], "reason": "the base game model serves these creatures now"}
        self.assertEqual(rig.gone("pme0", original, None, ["c_a"], entry), [])

    def test_a_creature_is_listed_under_a_supermodel_that_has_no_file(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "sw_cr_creature").mkdir()
            (root / "sw_cr_creature/c_a.mdl").write_bytes(source(supermodel="pme0"))
            self.assertEqual(rig.inheriting(rig.model_files(root), root / "sw_cr_creature"), {"pme0": {"c_a"}})

    def test_the_supermodel_of_a_compiled_model_is_read_from_its_header(self):
        data = (CREATURES / "c_gizka.mdl").read_bytes()
        self.assertEqual(rig.supermodel_of(data[:rig.HEADER]), "null")
        patched = data[:180] + b"c_cat".ljust(64, b"\0") + data[244:]
        self.assertEqual(rig.supermodel_of(patched[:rig.HEADER]), "c_cat")
        self.assertEqual(texts(data, patched), [])
        self.assertEqual(noted(data, patched), ["note: supermodel changed from null to c_cat; the clips it inherits are not compared"])


class StepTests(unittest.TestCase):
    """Commit-by-commit checking is used only when the steps lead from the baseline's file to the working one."""

    def test_steps_must_join_the_baseline_to_the_working_file(self):
        a, b, c = source(), source(clips=NO_STRIKE), source(skeleton=FLAT)
        self.assertTrue(rig.chained([(a, b, {}), (b, c, {})], a, c))
        self.assertFalse(rig.chained([(a, b, {})], a, b), "one step is the direct comparison")
        self.assertFalse(rig.chained([(b, a, {}), (a, c, {})], a, c), "the baseline holds another file than the first step starts from")
        self.assertFalse(rig.chained([(a, b, {}), (a, c, {})], a, c), "a gap between two steps")
        self.assertFalse(rig.chained([(a, b, {}), (b, a, {})], a, c), "the last step does not end at the working file")
        self.assertFalse(rig.chained([], a, c))


class BuildMarkTests(unittest.TestCase):
    """The build mark holds what was packed. These run in a repository of their own, so the real one is never touched."""

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)
        self.haks, self.base = rig.HAKS, rig.base_ref
        rig.HAKS, rig.base_ref = self.root, lambda requested: None
        self.addCleanup(lambda: (setattr(rig, "HAKS", self.haks), setattr(rig, "base_ref", self.base)))
        (self.root / "sw_cr_creature").mkdir()
        self.model = self.root / "sw_cr_creature/c_test.mdl"
        self.model.write_bytes(source())
        self.run_git("init", "-q", "-b", "main")
        self.commit("first")

    def run_git(self, *arguments: str) -> str:
        result = subprocess.run(["git", "-C", str(self.root), "-c", "user.name=test", "-c", "user.email=test@localhost", "-c", "core.autocrlf=false",
                                 *arguments], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout.strip()

    def commit(self, message: str) -> str:
        self.run_git("add", "-A")
        self.run_git("commit", "-q", "-m", message)
        return self.run_git("rev-parse", "HEAD")

    def test_a_clean_build_is_marked_by_its_commit(self):
        self.assertEqual(rig.checkpoint(), self.run_git("rev-parse", "HEAD"))

    def test_a_build_of_uncommitted_models_is_marked_by_what_it_packed(self):
        head = self.run_git("rev-parse", "HEAD")
        packed = source(clips={**CLIPS, "cdead": ((), ("torso",))})
        self.model.write_bytes(packed)
        (self.root / "sw_cr_creature/c_new.mdl").write_bytes(source())
        (self.root / "notes.txt").write_text("not part of a build")
        mark = rig.checkpoint()
        self.assertNotEqual(mark, head)
        self.assertEqual(self.run_git("rev-parse", f"{mark}^"), head)
        self.assertEqual(rig.file_at(mark, "sw_cr_creature/c_test.mdl"), packed)
        self.assertEqual(rig.file_at(mark, "sw_cr_creature/c_new.mdl"), source())
        self.assertIsNone(rig.file_at(mark, "notes.txt"))
        # the checkout itself is as it was: nothing staged, nothing committed
        self.assertEqual(self.run_git("rev-parse", "HEAD"), head)
        self.assertEqual(sorted(self.run_git("status", "--porcelain").split("\n")),
                         ["?? notes.txt", "?? sw_cr_creature/c_new.mdl", "M sw_cr_creature/c_test.mdl"])

    def test_the_next_build_compares_with_the_exact_commit_that_was_built(self):
        first = self.run_git("rev-parse", "HEAD")
        self.run_git("switch", "-q", "-c", "a")
        self.model.write_bytes(source(clips={**CLIPS, "cdead": ((), ("torso",))}))
        built = self.commit("a adds a clip")
        self.run_git("update-ref", rig.BUILD_REF, built)
        self.run_git("switch", "-q", "main")
        self.model.write_bytes(source(skeleton=FLAT))
        self.commit("main changes the skeleton")
        # the clip the build on branch a packed is missing here, though this branch never had it
        self.assertEqual(rig.baselines(None), [built])
        self.assertNotEqual(built, first)
        count, problems, _ = rig.check(built, {}, set(), {})
        self.assertEqual(count, 1)
        self.assertEqual(problems[0], "c_test: drops 1 of the 4 clips of the model it replaces: cdead")

    def test_a_clip_packed_uncommitted_and_then_removed_is_caught(self):
        packed = source(clips={**CLIPS, "cdead": ((), ("torso",))})
        self.model.write_bytes(packed)
        self.run_git("update-ref", rig.BUILD_REF, rig.checkpoint())
        self.model.write_bytes(source())
        count, problems, _ = rig.check(rig.baselines(None)[0], {}, set(), {})
        self.assertEqual((count, problems[0]), (1, "c_test: drops 1 of the 4 clips of the model it replaces: cdead"))

    def test_a_deleted_supermodel_fails_for_the_creatures_under_it(self):
        (self.root / "sw_pt_root").mkdir()
        (self.root / "sw_pt_root/pme0.mdl").write_bytes(source())
        self.model.write_bytes(source(supermodel="pme0"))
        base = self.commit("a creature under a supermodel")
        (self.root / "sw_pt_root/pme0.mdl").unlink()
        count, problems, _ = rig.check(base, {}, set(), {})
        self.assertEqual(count, 1)
        self.assertEqual(problems[0], "pme0: was deleted while 1 creature models still inherit their clips from it: c_test")
        (self.root / "sw_pt_root/pme0.mdl").write_bytes(source())
        self.run_git("mv", "sw_pt_root/pme0.mdl", "sw_pt_root/pme1.mdl")
        count, problems, _ = rig.check(base, {}, set(), {})
        self.assertEqual(problems[0], "pme0: was renamed to pme1 while 1 creature models still inherit their clips from it: c_test")

    def test_changes_made_step_by_step_pass_when_each_step_does(self):
        base = self.run_git("rev-parse", "HEAD")
        first = hashlib.sha256(source()).hexdigest()
        (self.root / "tools").mkdir()
        manifest = self.root / "tools" / rig.MANIFEST.name
        self.model.write_bytes(source(clips=NO_STRIKE))
        manifest.write_text(json.dumps({"models": {"c_test": {"replaces": first, "allows": ["clips"], "reason": "no strike"}}}))
        self.commit("drop the strike, with its reason")
        self.model.write_bytes(source(clips=NO_STRIKE, skeleton=FLAT))
        manifest.write_text(json.dumps({"models": {}}))
        self.commit("a new skeleton; the entry is no longer kept")
        self.assertEqual(rig.check(base, {}, set(), {})[1], [])
        self.model.write_bytes(source(clips={"cpause1": CLIPS["cpause1"]}, skeleton=FLAT))
        self.assertEqual(rig.check(base, {}, set(), {})[1][0], "c_test: drops 2 of the 3 clips of the model it replaces: ca1slashl, cwalk")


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
        self.assertTrue(found[0].startswith(f"drops {len(self.rig['clips']) - 3} of the {len(self.rig['clips'])} clips"), found[0])
        self.assertIn("another skeleton", noted(self.data, source())[0])


if __name__ == "__main__":
    unittest.main()
