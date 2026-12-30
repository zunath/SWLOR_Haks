"""Creature feet stay on the ground while the creature stands or strikes.

The Greyspine, Rhydel, Quillstalker and Bol shipped with idle loops that bobbed on all four feet and strikes that
left the ground or slid across it. CheckCreatureGroundContact measures that from the compiled models; these tests
cover its measurement and its model reader. Run the check itself for the listed creatures.
"""
import hashlib
import json
import unittest

import numpy as np

import CheckCreatureGroundContact as ground


def creature(feet_shift=(0.0, 0.0, 0.0), body_shift=(0.0, 0.0, 0.0)):
    """A two metre long, one metre tall box on four feet, as posed vertices."""
    feet = []
    for x in (-0.3, 0.3):
        for y in (-0.8, 0.8):
            for dx in (0.0, 0.05):
                for dy in (0.0, 0.05):
                    feet.append((x + dx, y + dy, 0.0))
    body = [(x, y, 1.0) for x in (-0.3, 0.3) for y in (-1.0, 1.0)] + [(0.0, 0.0, 0.6)]
    return np.vstack([np.array(feet) + np.array(feet_shift), np.array(body) + np.array(body_shift)])


class GroundContactMetricTests(unittest.TestCase):
    def setUp(self):
        self.rest = creature()
        self.limit = ground.limits(1.0, 2.0)

    def measure(self, *poses):
        return ground.measure_frames(self.rest, [self.rest, *poses, self.rest])

    def test_standing_still_is_clean(self):
        result = self.measure(creature(body_shift=(0.0, 0.1, -0.1)))
        self.assertEqual(result["patches"], 4)
        for kind in ("hover", "slide", "sink"):
            self.assertLessEqual(result[kind], self.limit[kind])

    def test_all_feet_leaving_the_ground_is_hover(self):
        result = self.measure(creature(feet_shift=(0.0, 0.0, 0.03), body_shift=(0.0, 0.0, 0.03)))
        self.assertAlmostEqual(result["hover"], 0.03, places=3)
        self.assertGreater(result["hover"], self.limit["hover"])

    def test_one_raised_foot_is_not_hover(self):
        pose = creature()
        pose[:4, 2] += 0.4
        self.assertLessEqual(self.measure(pose)["hover"], self.limit["hover"])

    def test_feet_moving_on_the_ground_is_slide(self):
        result = self.measure(creature(feet_shift=(0.0, 0.05, 0.0)), creature(feet_shift=(0.0, 0.1, 0.0)))
        self.assertAlmostEqual(result["slide"], 0.1, places=3)
        self.assertGreater(result["slide"], self.limit["slide"])

    def test_going_below_the_ground_is_sink(self):
        result = self.measure(creature(feet_shift=(0.0, 0.0, -0.05)))
        self.assertAlmostEqual(result["sink"], 0.05, places=3)
        self.assertGreater(result["sink"], self.limit["sink"])

    def test_a_dragging_tail_is_not_a_foot(self):
        tail = np.array([(x, -1.5 + y, 0.0) for x in (0.0, 0.05) for y in (0.0, 0.05)])
        rest = np.vstack([self.rest, tail])
        swept = np.vstack([self.rest, tail + np.array([0.3, 0.0, 0.0])])
        owners = ["foot"] * 16 + ["body"] * 5 + ["tail"] * 4
        self.assertGreater(ground.measure_frames(rest, [rest, swept, rest], owners)["slide"], 0.25)
        self.assertLessEqual(ground.measure_frames(rest, [rest, swept, rest], owners, frozenset({"tail"}))["slide"], self.limit["slide"])

    def test_a_foot_under_a_resting_belly_is_still_measured(self):
        # The Kinrath mother's hind feet sit in one ground part with the abdomen that rests beside them.
        belly = np.array([(-0.3 + x, -0.8 + y, 0.0) for x in (0.1, 0.15) for y in (0.0, 0.05)])
        rest = np.vstack([self.rest, belly])
        owners = ["foot"] * 16 + ["body"] * 5 + ["belly"] * 4
        slid = rest.copy()
        slid[:4] += np.array([0.0, 0.1, 0.0])
        self.assertAlmostEqual(ground.measure_frames(rest, [rest, slid, rest], owners, frozenset({"belly"}))["slide"], 0.1, places=3)
        swept = rest.copy()
        swept[-4:] += np.array([0.1, 0.0, 0.0])
        self.assertLessEqual(ground.measure_frames(rest, [rest, swept, rest], owners, frozenset({"belly"}))["slide"], self.limit["slide"])

    def test_a_creature_without_feet_is_only_checked_for_sinking(self):
        slither = creature(feet_shift=(0.0, 0.3, 0.0), body_shift=(0.0, 0.3, 0.0))
        problems: list[str] = []
        every = ground.dragging_bones("snake", {"no_feet": "a snake"}, problems)
        self.assertEqual(problems, [])
        self.assertEqual(ground.measure_frames(self.rest, [self.rest, slither], ["body"] * len(self.rest), every)["slide"], 0.0)
        sunk = creature(feet_shift=(0.0, 0.0, -0.1), body_shift=(0.0, 0.0, -0.1))
        self.assertAlmostEqual(ground.measure_frames(self.rest, [self.rest, sunk], ["body"] * len(self.rest), every)["sink"], 0.1, places=3)
        self.assertTrue(ground.dragging_bones("snake", {"no_feet": " "}, problems) and problems)

    def test_a_footed_model_with_no_foot_on_the_ground_fails(self):
        hung = creature()
        hung[:16, 2] += np.linspace(0.0, 0.9, 16)          # no four vertices share the ground
        results = {"cpause1": ground.measure_frames(hung, [hung, hung])}
        self.assertEqual(results["cpause1"]["patches"], 0)
        problems = ground.footless("ghost", results, frozenset())
        self.assertEqual(len(problems), 1)
        self.assertIn("no foot was found", problems[0])
        self.assertEqual(ground.footless("slug", results, ground.EVERY_BONE), [])
        self.assertEqual(ground.footless("box", {"cpause1": self.measure()}, frozenset()), [])
        self.assertEqual(ground.footless("empty", {}, frozenset()), [])

    def test_an_allowance_needs_a_reason_and_a_fault(self):
        clean = {"cpause1": dict(self.measure(), )}
        self.assertTrue(any("reason" in line for line in ground.faults("m", clean, {"cpause1": {"slide": 0.1}})))
        self.assertTrue(any("no longer needed" in line for line in ground.faults("m", clean, {"cpause1": {"slide": 0.1, "reason": "x"}})))


class IdleLiftTests(unittest.TestCase):
    """The Bol's idle raised both front hooves 18 cm while its hind feet stood: no hover, and its front still floated."""

    FRONT = [4, 5, 6, 7, 12, 13, 14, 15]

    def setUp(self):
        self.rest = creature()

    def clip(self, name, pose):
        return {name: ground.measure_frames(self.rest, [self.rest, pose, self.rest])}

    def reared(self, height=0.2):
        pose = creature()
        pose[self.FRONT, 2] += height
        return pose

    def test_both_front_feet_in_the_air_is_a_lift_and_not_a_hover(self):
        result = self.clip("cpause1", self.reared())["cpause1"]
        self.assertAlmostEqual(result["lift"], 0.2, places=3)
        self.assertAlmostEqual(result["hover"], 0.0, places=3)

    def test_an_idle_or_ready_clip_with_a_lifted_end_fails(self):
        for name in ("cpause1", "creadyl", "pause1", "nwreadyr", "2hreadyl"):
            faults = ground.faults("box", self.clip(name, self.reared()), {})
            self.assertEqual(len(faults), 1, name)
            self.assertIn("the front or the rear feet are off the ground", faults[0])

    def test_a_strike_or_a_taunt_may_rear_up(self):
        for name in ("ccloseh", "ctaunt", "cdodges", "1hslashl"):
            self.assertEqual(ground.faults("box", self.clip(name, self.reared()), {}), [], name)

    def test_one_hoof_pawing_the_ground_is_not_a_lift(self):
        pose = creature()
        pose[4:8, 2] += 0.5
        self.assertEqual(ground.faults("box", self.clip("creadyl", pose), {}), [])

    def test_all_feet_in_the_air_is_reported_once_as_a_hover(self):
        pose = creature(feet_shift=(0.0, 0.0, 0.2), body_shift=(0.0, 0.0, 0.2))
        faults = ground.faults("box", self.clip("cpause1", pose), {})
        self.assertEqual(len(faults), 1)
        self.assertIn("every foot is off the ground", faults[0])

    def test_a_biped_shifting_its_weight_is_not_a_lift(self):
        feet = [(x + dx, dy, 0.0) for x in (-0.2, 0.2) for dx in (0.0, 0.05) for dy in (0.0, 0.05)]
        rest = np.array(feet + [(x, y, 2.0) for x in (-0.3, 0.3) for y in (-0.4, 0.4)])
        self.assertEqual(ground.body_ends(rest, ground.contact_patches(rest, 0.0, 2.0, 0.8)), [[0, 1]])
        pose = rest.copy()
        pose[:4, 2] += 0.3
        self.assertEqual(ground.faults("biped", {"cpause1": ground.measure_frames(rest, [rest, pose, rest])}, {}), [])

    def test_a_dragging_tail_is_not_an_end_of_the_body(self):
        tail = np.array([(x, -1.5 + y, 0.0) for x in (0.0, 0.05) for y in (0.0, 0.05)])
        rest = np.vstack([self.rest, tail])
        raised = rest.copy()
        raised[-4:, 2] += 0.4
        owners = ["foot"] * 16 + ["body"] * 5 + ["tail"] * 4
        self.assertAlmostEqual(ground.measure_frames(rest, [rest, raised, rest], owners, frozenset({"tail"}))["lift"], 0.0, places=3)

    def test_a_lift_may_be_allowed_with_a_reason(self):
        results = self.clip("cpause1", self.reared())
        self.assertEqual(ground.faults("box", results, {"cpause1": {"lift": 0.21, "reason": "It rears to sniff the air."}}), [])


class CombatStepTests(unittest.TestCase):
    def setUp(self):
        self.rest = creature()

    def step(self, pose):
        return {"ccwalkl": ground.step_result("ccwalkl", ground.measure_frames(self.rest, [self.rest, pose, self.rest]))}

    def test_feet_may_travel_in_a_combat_step(self):
        self.assertEqual(ground.faults("box", self.step(creature(feet_shift=(0.3, 0.0, 0.0))), {}), [])

    def test_a_hop_in_a_combat_step_fails(self):
        faults = ground.faults("box", self.step(creature(feet_shift=(0.0, 0.0, 0.2), body_shift=(0.0, 0.0, 0.2))), {})
        self.assertEqual(len(faults), 1)
        self.assertIn("off the ground", faults[0])

    def test_a_dip_below_the_ground_in_a_combat_step_fails(self):
        faults = ground.faults("box", self.step(creature(feet_shift=(0.0, 0.0, -0.2), body_shift=(0.0, 0.0, -0.2))), {})
        self.assertEqual(len(faults), 1)
        self.assertIn("sinks", faults[0])

    def test_the_same_hop_in_a_standing_clip_has_the_tighter_limit(self):
        pose = creature(feet_shift=(0.0, 0.0, 0.02), body_shift=(0.0, 0.0, 0.02))
        standing = {"cpause1": ground.measure_frames(self.rest, [self.rest, pose, self.rest])}
        self.assertEqual(len(ground.faults("box", standing, {})), 1)
        self.assertEqual(ground.faults("box", self.step(pose), {}), [])

    def test_a_step_far_from_the_ready_stance_fails(self):
        stride = creature(body_shift=(0.0, 0.9, 0.0))
        result = ground.step_result("ccwalkl", ground.measure_frames(self.rest, [self.rest, stride, self.rest]), self.rest, [self.rest, stride, self.rest])
        faults = ground.faults("box", {"ccwalkl": result}, {})
        self.assertEqual(len(faults), 1)
        self.assertIn("snaps away from the ready stance", faults[0])
        shuffle = creature(body_shift=(0.0, 0.1, 0.0))
        result = ground.step_result("ccwalkl", ground.measure_frames(self.rest, [self.rest, shuffle, self.rest]), self.rest, [self.rest, shuffle, self.rest])
        self.assertEqual(ground.faults("box", {"ccwalkl": result}, {}), [])

    def test_a_creature_without_feet_has_no_hover_in_a_combat_step(self):
        hop = creature(feet_shift=(0.0, 0.0, 0.2), body_shift=(0.0, 0.0, 0.2))
        result = ground.step_result("ccwalkl", ground.measure_frames(self.rest, [self.rest, hop, self.rest], dragging=ground.EVERY_BONE), feet=False)
        self.assertEqual(ground.faults("slug", {"ccwalkl": result}, {}), [])
        dip = creature(feet_shift=(0.0, 0.0, -0.2), body_shift=(0.0, 0.0, -0.2))
        result = ground.step_result("ccwalkl", ground.measure_frames(self.rest, [self.rest, dip, self.rest], dragging=ground.EVERY_BONE), feet=False)
        faults = ground.faults("slug", {"ccwalkl": result}, {})
        self.assertEqual(len(faults), 1)
        self.assertIn("sinks", faults[0])

    def test_a_belly_on_the_ground_does_not_make_lifted_feet_stand(self):
        # The Kinrath mother's abdomen and the tick's belly rest on the ground: they stayed down while the feet hopped.
        belly = np.array([(x, y, 0.0) for x in (0.0, 0.05) for y in (0.0, 0.05)])
        rest = np.vstack([self.rest, belly])
        hop = np.vstack([creature(feet_shift=(0.0, 0.0, 0.2)), belly])
        owners = ["foot"] * 16 + ["body"] * 5 + ["belly"] * 4
        whole = ground.step_result("ccwalkl", ground.measure_frames(rest, [rest, hop, rest], owners))
        self.assertEqual(ground.faults("tick", {"ccwalkl": whole}, {}), [])
        feet = ground.step_result("ccwalkl", ground.measure_frames(rest, [rest, hop, rest], owners, frozenset({"belly"})))
        faults = ground.faults("tick", {"ccwalkl": feet}, {})
        self.assertEqual(len(faults), 1)
        self.assertIn("off the ground", faults[0])
        stepping = np.vstack([creature(), belly + np.array([0.1, 0.0, 0.0])])
        steady = ground.step_result("ccwalkl", ground.measure_frames(rest, [rest, stepping, rest], owners, frozenset({"belly"})))
        self.assertEqual(ground.faults("tick", {"ccwalkl": steady}, {}), [])

    def test_a_step_is_compared_with_a_pause_loop_when_there_is_no_ready_loop(self):
        # The two droid models have all four combat steps and cpause1 only: their steps were compared with nothing.
        self.assertEqual(ground.stance_loop({"cpause1", "creadyr", "ccwalkl"}), "creadyr")
        self.assertEqual(ground.stance_loop({"cpause1", "creadyl", "ccwalkl"}), "creadyl")
        self.assertEqual(ground.stance_loop({"cpause1", "ccwalkl"}), "cpause1")
        self.assertIsNone(ground.stance_loop({"ccwalkl"}))

    def test_a_step_with_no_loop_to_compare_with_fails(self):
        result = {**ground.step_result("ccwalkl", ground.measure_frames(self.rest, [self.rest, self.rest])), "snap": float("inf")}
        faults = ground.faults("droid", {"ccwalkl": result}, {})
        self.assertEqual(len(faults), 1)
        self.assertIn("no ready or pause loop to compare the step with", faults[0])

    def test_a_standing_clip_has_no_snap(self):
        result = ground.step_result("cpause1", ground.measure_frames(self.rest, [self.rest, self.rest]), self.rest, [self.rest])
        self.assertNotIn("snap", result)

    def test_creature_models_are_measured_on_their_combat_steps(self):
        self.assertTrue(set(ground.STEPS) <= set(ground.clips_for("c_dan_icebol", set())[1]))


class PoseFlashTests(unittest.TestCase):
    """A move that is over within a few frames reads as a glitch even when every foot stays planted."""

    def setUp(self):
        self.rest = creature()

    def clip(self, frames):
        return {"ccloseh": {**ground.measure_frames(self.rest, frames), **ground.pops(frames)}}

    def test_a_steady_move_has_no_flash(self):
        result = ground.pops([creature(body_shift=(0.0, 0.05 * step, 0.0)) for step in range(8)])
        self.assertAlmostEqual(result["flash"], 0.0, places=6)
        self.assertAlmostEqual(result["burst"], 0.0, places=6)

    def test_a_one_frame_pop_is_a_flash(self):
        pop = creature(body_shift=(0.0, 0.0, 0.3))
        faults = ground.faults("box", self.clip([self.rest, self.rest, pop, self.rest, self.rest]), {})
        self.assertTrue(any("pops out of the motion for one frame" in fault for fault in faults), faults)

    def test_a_strike_that_lands_and_stays_is_not_a_flash(self):
        out = creature(body_shift=(0.0, 0.6, 0.0))
        result = ground.pops([self.rest, self.rest, out, out, out])
        self.assertAlmostEqual(result["flash"], 0.0, places=6)
        self.assertAlmostEqual(result["burst"], 0.0, places=6)

    def test_a_rear_up_that_is_over_in_four_frames_is_a_burst(self):
        half, top = creature(body_shift=(0.0, 0.0, 0.2)), creature(body_shift=(0.0, 0.0, 0.4))
        faults = ground.faults("box", self.clip([self.rest, self.rest, half, top, half, self.rest, self.rest]), {})
        self.assertTrue(any("out and back within four frames" in fault for fault in faults), faults)

    def test_the_same_rear_up_spread_over_more_frames_passes(self):
        rise = [creature(body_shift=(0.0, 0.0, 0.4 * step / 8)) for step in range(9)]
        frames = rise + [creature(body_shift=(0.0, 0.0, 0.4))] + rise[::-1]
        self.assertEqual(ground.faults("box", self.clip(frames), {}), [])

    def test_the_limits_grow_with_the_creature(self):
        small, large = ground.limits(1.0, 2.0), ground.limits(4.0, 6.0)
        self.assertAlmostEqual(large["flash"], 4 * small["flash"])
        self.assertAlmostEqual(large["burst"], 4 * small["burst"])

    def test_a_long_low_creature_is_sized_by_half_its_length(self):
        self.assertAlmostEqual(ground.limits(0.5, 4.0)["flash"], 0.03 * 2.0)

    def test_a_pop_may_be_allowed_with_a_reason(self):
        pop = creature(body_shift=(0.0, 0.0, 0.3))
        results = self.clip([self.rest, self.rest, pop, self.rest, self.rest])
        allow = {"ccloseh": {"flash": 0.2, "burst": 0.2, "hover": 0.0, "reason": "a test creature that blinks"}}
        self.assertEqual(ground.faults("box", results, allow), [])


class ShortClipTests(unittest.TestCase):
    """The brown lizard's dodge lasts 0.04 s with five keys: posed at 30 frames a second it was two frames, its two
    ends, and whatever the limbs did in between was never measured."""

    def test_a_clip_of_normal_length_is_posed_every_frame(self):
        times = ground.sample_times(1.0, [0.0, 0.013, 0.5, 1.0])
        self.assertEqual(len(times), 31)
        self.assertNotIn(0.013, times)

    def test_a_short_clip_is_posed_at_its_own_keys_too(self):
        self.assertEqual(ground.sample_times(0.04, [0.0, 0.01, 0.02, 0.03, 0.04]), [0.0, 0.01, 0.02, 0.03, 0.04])
        self.assertEqual(ground.sample_times(0.1, [0.0, 0.05, 0.1]), [0.0, 0.03333, 0.05, 0.06667, 0.1])

    def test_a_clip_without_length_still_gives_two_poses(self):
        self.assertEqual(ground.sample_times(0.0, [0.0]), [0.0, 0.0])

    def test_a_pop_between_the_ends_of_a_short_clip_is_found(self):
        rest = creature()
        hop = creature(feet_shift=(0.0, 0.0, 0.2), body_shift=(0.0, 0.0, 0.2))
        ends_only = [rest, rest]
        with_keys = [rest, hop, rest]
        self.assertEqual(ground.pops(ends_only)["flash"], 0.0)
        self.assertGreater(ground.pops(with_keys)["flash"], ground.limits(1.0, 2.0)["flash"])
        self.assertGreater(ground.measure_frames(rest, with_keys)["hover"], ground.limits(1.0, 2.0)["hover"])


class AttackCutTests(unittest.TestCase):
    """The Gizka dropped into a crouch on the first frame of every bite and stood up again on the frame after it:
    the client does not blend a strike in from the ready stance, so the clip has to start and end there."""

    def setUp(self):
        self.rest = creature()
        self.crouch = creature(body_shift=(0.0, 0.0, -0.3))

    def strike(self, frames, stance, name="ccloseh"):
        return {name: {**ground.measure_frames(self.rest, frames), "cut": ground.cut(frames, stance)}}

    def test_a_strike_that_starts_and_ends_in_the_stance_has_no_cut(self):
        results = self.strike([self.rest, self.crouch, self.rest], [self.rest])
        self.assertAlmostEqual(results["ccloseh"]["cut"], 0.0, places=6)
        self.assertEqual(ground.faults("box", results, {}), [])

    def test_a_strike_that_starts_in_a_crouch_fails(self):
        faults = ground.faults("box", self.strike([self.crouch, self.crouch, self.rest], [self.rest]), {})
        self.assertEqual(len(faults), 1)
        self.assertIn("the attack starts or ends away from the ready stance", faults[0])

    def test_a_strike_that_ends_in_a_crouch_fails(self):
        faults = ground.faults("box", self.strike([self.rest, self.crouch, self.crouch], [self.rest], "2hslashl"), {})
        self.assertEqual(len(faults), 1)
        self.assertIn("the attack starts or ends away from the ready stance", faults[0])

    def test_any_pose_of_the_ready_loops_is_a_place_to_start_from(self):
        sway = creature(body_shift=(0.2, 0.0, 0.0))
        self.assertAlmostEqual(ground.cut([sway, self.crouch, self.rest], [self.rest, sway]), 0.0, places=6)
        self.assertGreater(ground.cut([sway, self.crouch, self.rest], [self.rest]), 0.05)

    def test_a_strike_is_compared_with_the_ready_loops_of_its_own_hold(self):
        self.assertEqual(ground.ready_loops("ccloseh"), ("creadyr", "creadyl"))
        self.assertEqual(ground.ready_loops("2hslashl"), ("2hreadyr", "2hreadyl"))
        self.assertEqual(ground.ready_loops("nwkickl"), ("nwreadyr", "nwreadyl"))
        for clip in ("cpause1", "creadyr", "ctaunt", "cdodges", "ccwalkf", "pause1"):
            self.assertEqual(ground.ready_loops(clip), (), clip)

    def test_the_limit_grows_with_the_creature(self):
        small = ground.clip_limits("ccloseh", {"height": 1.0, "length": 1.0})["cut"]
        large = ground.clip_limits("ccloseh", {"height": 4.0, "length": 4.0})["cut"]
        self.assertAlmostEqual(small, 0.03)
        self.assertAlmostEqual(large, 0.12)

    def test_a_model_without_ready_loops_is_compared_with_its_pause_loops(self):
        # The sandworm has cpause1, ccloseh and ca1stab but no creadyr: its attacks were never compared with anything.
        self.assertEqual(ground.ready_loops("ccloseh", {"cpause1", "ccloseh"}), ("cpause1",))
        self.assertEqual(ground.ready_loops("ccloseh", {"cpause1", "creadyl", "ccloseh"}), ("creadyl",))
        self.assertEqual(ground.ready_loops("1hslashl", {"pause1", "pause2", "1hslashl"}), ("pause1", "pause2"))
        self.assertEqual(ground.ready_loops("ccloseh", {"ccloseh"}), ())
        self.assertEqual(ground.ready_loops("cpause1", {"cpause1"}), ())

    def test_an_attack_with_no_loop_to_start_from_fails(self):
        still = creature()
        result = {**ground.measure_frames(still, [still, still]), "cut": float("inf")}
        faults = ground.faults("worm", {"ccloseh": result}, {})
        self.assertEqual(len(faults), 1)
        self.assertIn("no ready or pause loop", faults[0])

    def test_a_cut_may_be_allowed_with_a_reason(self):
        results = self.strike([self.crouch, self.crouch, self.rest], [self.rest])
        allowed = {"ccloseh": {"cut": 0.5, "reason": "bursts out of the ground"}}
        self.assertEqual(ground.faults("box", results, allowed), [])
        self.assertIn("an allowance needs a reason", ground.faults("box", results, {"ccloseh": {"cut": 0.5}})[0])


class ClipSetTests(unittest.TestCase):
    def test_a_model_type_f_creature_is_measured_on_the_humanoid_clips(self):
        # The Kwi play pause1, 1hslashl and dodges; their creature clips never run, so measuring those proved nothing.
        humanoid = ground.humanoid_models()
        self.assertIn("c_sahuagin", humanoid)
        self.assertNotIn("c_monster_a", humanoid)
        kind, clips = ground.clips_for("c_sahuagin", humanoid)
        self.assertEqual(kind, "humanoid")
        for clip in ("pause1", "1hreadyr", "1hslashl", "2wslasho", "plstab", "nwcloseh", "dodges", "damageb", "1hparryl"):
            self.assertIn(clip, clips)
        self.assertNotIn("ccloseh", clips)
        self.assertEqual(ground.clips_for("c_monster_a", humanoid), ("creature", ground.STANDING + ground.ATTACK + ground.STEPS))

    def test_the_spasm_reaction_is_a_standing_clip(self):
        self.assertIn("cspasm", ground.clips_for("c_monster_a", set())[1])
        self.assertIn("spasm", ground.clips_for("c_sahuagin", {"c_sahuagin"})[1])

    def test_the_listed_humanoid_creatures_have_those_clips(self):
        manifest = json.loads(ground.MANIFEST.read_text(encoding="utf-8"))
        humanoid = ground.humanoid_models()
        for name, entry in manifest["models"].items():
            self.assertEqual(entry.get("clip_set", "creature"), ground.clips_for(name, humanoid)[0], name)


class HoldLayerTests(unittest.TestCase):
    """The Kwi slid along in their idle pose: every holding layer keyed the whole body, and the client plays a
    holding layer over the walk and run."""

    HIERARCHY = {"model": None, "rootdummy": "model", "pelvis": "rootdummy", "spine": "pelvis", "head": "spine",
                 "rarm": "spine", "rhand": "rarm", "larm": "spine", "lthigh": "pelvis", "lshin": "lthigh",
                 "lfoot": "lshin", "rthigh": "pelvis", "rshin": "rthigh", "rfoot": "rshin"}
    FLAT = {"model": None, "rootdummy": "model", "chest": "rootdummy", "rarm": "rootdummy", "lfoot": "rootdummy",
            "rfoot": "rootdummy", "lshin": "rootdummy"}

    def test_the_legs_of_a_jointed_rig_run_from_each_foot_to_the_hips(self):
        legs = ground.leg_nodes(self.HIERARCHY, {"lfoot", "rfoot"})
        self.assertEqual(legs, {"lthigh", "lshin", "lfoot", "rthigh", "rshin", "rfoot"})

    def test_the_legs_of_a_flat_rig_are_its_feet(self):
        self.assertEqual(ground.leg_nodes(self.FLAT, {"lfoot", "rfoot"}), {"lfoot", "rfoot"})

    def test_a_model_without_feet_has_no_legs(self):
        self.assertEqual(ground.leg_nodes(self.HIERARCHY, set()), set())

    def test_a_layer_that_keys_a_leg_fails(self):
        legs = ground.leg_nodes(self.HIERARCHY, {"lfoot", "rfoot"})
        found = ground.held_legs("kwi", {"plpause1": {"rarm", "rshin"}, "walk_swordr": {"pelvis", "lfoot"}}, legs)
        self.assertEqual(len(found), 2)
        self.assertIn("kwi plpause1", found[0])
        self.assertIn("rshin", found[0])
        self.assertIn("lfoot", found[1])

    def test_a_layer_that_keys_the_holding_arm_passes(self):
        legs = ground.leg_nodes(self.HIERARCHY, {"lfoot", "rfoot"})
        keyed = {"plpause1": {"rarm", "rhand", "larm"}, "walk_swordr": {"rarm", "rhand"}, "sw_nohold": set()}
        self.assertEqual(ground.held_legs("kwi", keyed, legs), [])

    def test_clips_that_are_not_layers_may_key_the_legs(self):
        legs = ground.leg_nodes(self.HIERARCHY, {"lfoot", "rfoot"})
        self.assertEqual(ground.held_legs("kwi", {"walk": legs, "pause1": legs}, legs), [])

    def test_the_layers_the_client_keeps_are_checked(self):
        for clip in ("plpause1", "xbowr", "torchl", "sw_nohold", "sw_case_side", "sw_case_walk", "sw_case_run",
                     "walk_swordr", "walk_swordl", "walk_shieldl", "walk_bowl", "run_swordr", "run_swordl", "run_shieldl",
                     "run_bowl"):
            self.assertIn(clip, ground.HOLD_LAYERS)

    def test_the_listed_humanoid_creatures_keep_their_legs_out_of_their_layers(self):
        manifest = json.loads(ground.MANIFEST.read_text(encoding="utf-8"))
        humanoid = [name for name, entry in manifest["models"].items() if entry.get("clip_set") == "humanoid"]
        self.assertIn("c_sahuagin_l", humanoid)
        for name in humanoid:
            model = ground.Model((ground.CREATURES / f"{name}.mdl").read_bytes())
            parents = {node: info["parent"] for node, info in model.nodes.items()}
            legs = ground.leg_nodes(parents, ground.foot_bones(model, frozenset()))
            self.assertTrue(legs, name)
            keyed = {clip: set(model.clips[clip]["tracks"]) for clip in ground.HOLD_LAYERS if clip in model.clips}
            self.assertTrue(keyed, name)
            self.assertEqual(ground.held_legs(name, keyed, legs), [], name)


class ChangedModelRuleTests(unittest.TestCase):
    def test_the_requested_base_is_used_when_it_exists(self):
        self.assertEqual(ground.base_ref("release", lambda ref: ref == "release"), "release")

    def test_a_missing_requested_base_is_not_replaced_by_another(self):
        self.assertIsNone(ground.base_ref("release", lambda ref: ref == "origin/master"))

    def test_the_first_usual_base_is_the_default(self):
        self.assertEqual(ground.base_ref(None, lambda ref: True), "origin/master")
        self.assertEqual(ground.base_ref(None, lambda ref: ref in ("main", "origin/HEAD")), "main")

    def test_the_rule_fails_when_no_base_is_found(self):
        self.assertIsNone(ground.base_ref(None, lambda ref: False))
        problems = ground.unlisted(None, None, set())
        self.assertEqual(len(problems), 1)
        self.assertIn("cannot run", problems[0])
        self.assertIn("release", ground.unlisted(None, "release", set())[0])

    def test_a_changed_creature_model_must_be_listed(self):
        name = sorted(json.loads(ground.MANIFEST.read_text(encoding="utf-8"))["models"])[0]
        problems = ground.unlisted("base", None, set(), lambda base: {name})
        self.assertEqual(len(problems), 1)
        self.assertIn("not listed", problems[0])
        self.assertEqual(ground.unlisted("base", None, {name}, lambda base: {name}), [])


    def test_a_changed_model_with_any_measured_clip_is_a_creature(self):
        # A dragon with only ca1stab and creach, and no idle or ready clip, used to slip past the rule.
        changed = lambda base: {"beast"}
        for clips in (("creach", "ca1stab"), ("cspasm",), ("ccwalkl",), ("cwalk", "cpause1")):
            self.assertEqual(len(ground.unlisted("base", None, set(), changed, lambda name: clips, set())), 1, clips)
        for clips in ((), ("cwalk", "crun", "cdead"), ("pause1", "1hslashl")):
            self.assertEqual(ground.unlisted("base", None, set(), changed, lambda name: clips, set()), [], clips)

    def test_a_changed_model_type_f_creature_is_known_by_its_humanoid_clips(self):
        changed = lambda base: {"guard"}
        problems = ground.unlisted("base", None, set(), changed, lambda name: ("pause1", "1hslashl", "walk"), {"guard"})
        self.assertEqual(len(problems), 1)
        self.assertIn("not listed", problems[0])
        self.assertEqual(ground.unlisted("base", None, set(), changed, lambda name: ("cpause1", "walk"), {"guard"}), [])
        self.assertEqual(ground.unlisted("base", None, {"guard"}, changed, lambda name: ("pause1",), {"guard"}), [])

    def test_a_renamed_or_copied_model_is_a_changed_model(self):
        diff = ["sw_cr_creature/c_new_name.mdl", "sw_cr_creature/c_edited.mdl", "sw_cr_creature/notes.txt"]
        status = ["R  sw_cr_creature/c_old.mdl -> sw_cr_creature/c_moved.mdl", " M sw_cr_creature/c_touched.mdl", "?? sw_cr_creature/c_fresh.mdl",
                  " D sw_cr_creature/c_gone.mdl", "D  sw_cr_creature/c_staged_gone.mdl", "C  sw_cr_creature/c_a.mdl -> sw_cr_creature/C_Copy.MDL"]
        self.assertEqual(ground.changed_names(diff, status), {"c_new_name", "c_edited", "c_moved", "c_touched", "c_fresh", "c_copy"})

    def test_a_missing_or_ascii_model_has_no_clips(self):
        self.assertEqual(ground.model_clips("no_such_creature_model"), ())


class StoredHashTests(unittest.TestCase):
    def test_a_model_without_settings_is_stored_under_its_file_hash(self):
        self.assertEqual(ground.measured_digest(b"model", {}), hashlib.sha256(b"model").hexdigest())
        self.assertEqual(ground.measured_digest(b"model", {"sha256": "x", "clip_set": "humanoid"}), hashlib.sha256(b"model").hexdigest())

    def test_a_changed_file_is_measured_again(self):
        self.assertNotEqual(ground.measured_digest(b"model", {}), ground.measured_digest(b"other", {}))

    def test_changed_settings_are_measured_again(self):
        plain = ground.measured_digest(b"model", {})
        allowed = ground.measured_digest(b"model", {"allow": {"cpause1": {"slide": 0.1, "reason": "a shuffle"}}})
        self.assertNotEqual(plain, allowed)
        self.assertNotEqual(allowed, ground.measured_digest(b"model", {"allow": {"cpause1": {"slide": 0.2, "reason": "a shuffle"}}}))
        self.assertNotEqual(plain, ground.measured_digest(b"model", {"dragging": {"bones": ["tail"], "reason": "sweeps"}}))
        self.assertNotEqual(plain, ground.measured_digest(b"model", {"no_feet": "a slug"}))
        self.assertEqual(ground.measured_digest(b"model", {"allow": {"a": {"x": 1}, "b": {"y": 2}}}), ground.measured_digest(b"model", {"allow": {"b": {"y": 2}, "a": {"x": 1}}}))


class CompiledModelTests(unittest.TestCase):
    def test_a_listed_creature_is_read_with_its_skin_and_clips(self):
        manifest = json.loads(ground.MANIFEST.read_text(encoding="utf-8"))
        name = sorted(manifest["models"])[0]
        model = ground.Model((ground.CREATURES / f"{name}.mdl").read_bytes())
        model.skin()
        rest = model.pose(None, 0.0)
        self.assertGreater(len(rest), 100)
        self.assertEqual(len(model.owners), len(rest))
        self.assertTrue(set(ground.clips_for(name, ground.humanoid_models())[1]) & set(model.clips))
        standing = model.pose("cpause1", 0.0) if "cpause1" in model.clips else rest
        self.assertLess(abs(float(standing[:, 2].min() - rest[:, 2].min())), 0.5)

    def test_every_listed_creature_exists(self):
        manifest = json.loads(ground.MANIFEST.read_text(encoding="utf-8"))
        for name in manifest["models"]:
            self.assertTrue((ground.CREATURES / f"{name}.mdl").exists(), f"{name} is listed but has no model")


if __name__ == "__main__":
    unittest.main()
