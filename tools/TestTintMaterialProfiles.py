#!/usr/bin/env python3
"""Guard native PLT selection independently from retained authored MTR inputs."""

from pathlib import Path
import hashlib
import json
import re
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import GenerateTintMapAssets as g


class MaterialProfileTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.parts = self.root / "sw_pt_lshin"
        self.parts.mkdir()
        self.output = self.root / "sw_tint_mtr"
        self.output.mkdir()
        self.profiles = {}
        for name, value in (
            ("_MATERIAL_SOURCES", self.profiles), ("_MATERIAL_BITMAP_ALIASES", {}),
            ("_MTR_PATHS_BY_RESREF", {}), ("_SOURCE_MTR_PATHS_BY_RESREF", {}),
            ("_PROFILE_SIGNATURES", {}), ("_PROFILE_ALIASES", {}), ("_PRESERVED_MATERIALS", {}),
            ("OUTPUT_MTR_DIRECTORY", self.output), ("_NATIVE_MODULAR_PALETTES", set()),
            ("_SHOULDER_MATERIALS", {}),
        ):
            mock = patch.object(g, name, value)
            mock.start()
            self.addCleanup(mock.stop)

    def model(self, bitmap="shin", material=""):
        path = self.parts / "pme0_shinl249.mdl"
        path.write_text(f"newmodel {path.stem}\nnode trimesh {path.stem}\n bitmap {bitmap}\n materialname {material or 'NULL'}\nendnode\n")
        return path

    def choices(self, path):
        return g.native_modular_material_choices(path, {"pmh0_shinl249": {"layers": [7]}})

    def test_shoulder_wrappers_follow_final_normal_body_bindings_only(self):
        rows = {("pfh0_shol003", "plain_alias", (2,)), ("pmh0_shor019", "mapped", (2,)),
                ("pmh2_shol003", "large", (2,)), ("pmh0_shol002", "empty", (2,)),
                ("pfh0_shinl003", "shin", (2,))}
        g._SHOULDER_MATERIALS = g.shoulder_material_sides(rows)
        self.assertEqual(g._SHOULDER_MATERIALS, {"plain_alias": "l", "mapped": "r"})
        with self.assertRaisesRegex(ValueError, "independent"):
            g.shoulder_material_sides(rows | {("pfh0_shor003", "plain_alias", (2,))})
        for material, side, suffix, inputs in (("mapped", "r", "_nm", ["texture1 pad_n"]),
                                               ("plain_alias", "l", "", [])):
            with self.subTest(material=material):
                path = self.output / f"{material}.mtr"
                profile = (material, inputs)
                text = g.tint_material_text(path, material, "mask", 64, 64, "mapped", profile)
                self.assertIn(f"customshaderVS sw_sh_{side}{suffix}\n", text)
                self.assertIn(f"customshaderFS fs_plt_tinter{suffix}\n", text)
                self.assertEqual(text.count("parameter float swSh"), 3)
                for field in ("Move 0 0 0 1", "Rotate 0 0 0 0", "Scale 1 1 1 0"):
                    self.assertIn(f"parameter float swSh{side.upper()}{field}\n", text)
                path.write_text(text)
                self.assertEqual(g.check_tint_mtr_structure(path), [])
                self.assertEqual(g.tint_material_text(path, material, "mask", 64, 64, "mapped", profile), text)

    def test_fresh_shoulder_source_gets_its_final_side_without_becoming_an_alias(self):
        entries = {"pmh0_shol003": {"texture": "mask", "width": 16, "height": 16}}
        g._SHOULDER_MATERIALS = {"pmh0_shol003": "l"}
        with (
            patch.object(g, "build_model_material_plan", return_value=([], {}, {})),
            patch.object(g, "refresh_native_attachment_assets"),
        ):
            changed, aliases = g.synchronize_model_material_aliases(entries, preserve_legacy_aliases=False)
        self.assertEqual((changed, aliases), (0, {}))
        self.assertNotIn("aliases", entries["pmh0_shol003"])
        self.assertIn("customshaderVS sw_sh_l\n", (self.output / "pmh0_shol003.mtr").read_text())

    def test_shoulder_transform_is_local_to_the_material_and_does_not_rename_aliases(self):
        path = self.output / "pad.mtr"
        before = g.material_profile_signature("pad")
        g._PROFILE_SIGNATURES.clear()
        g._SHOULDER_MATERIALS = {"pad": "l"}
        original = g.tint_material_text(path, "pad", "mask", 16, 16)
        path.write_text(original)
        self.assertEqual(g.material_profile_signature("pad"), before)
        self.assertEqual(g.tint_material_text(path, "pad", "mask", 16, 16), original)
        alias = g.tint_material_text(self.output / "other.mtr", "other", "mask", 16, 16, "pad")
        self.assertNotIn("sw_sh_", alias)
        self.assertNotIn("swSh", alias)

    def test_shoulder_teeth_keep_their_side_specific_fixed_material(self):
        self.profiles["teeth_mat"] = {"lines": ["texture0 teeth"]}
        for side in "lr":
            directory = self.root / f"sw_pt_{side}shoul"
            directory.mkdir()
            name = f"pmh0_sho{side}019"
            material = f"sw_sh_{side}_teeth"
            path = directory / f"{name}.mdl"
            path.write_text(f"node trimesh {name}\n bitmap teeth_mat\n materialname {material}\nendnode\n")
            choices = g.native_modular_material_choices(path, {name: {"layers": [7]}})
            self.assertEqual(choices[f"@node:{name}"][:2], (None, material))

    def test_unmapped_bitmap_does_not_inherit_canonical_normal_maps(self):
        (self.output / "pmh0_shinl249.mtr").write_text("texture1 canonical_n\ntexture2 canonical_s\n")
        choice = self.choices(self.model())["@node:pme0_shinl249"]
        self.assertEqual(choice, ("pmh0_shinl249", "", []))
        self.assertNotEqual(g.material_profile_signature(choice[0]), g.material_profile_signature(choice[0], (choice[1], choice[2])))
        text = g.tint_material_text(self.output / "alias.mtr", "alias", "mask", 128, 128, choice[0], (choice[1], choice[2]))
        self.assertIn("customshaderFS fs_plt_tinter\n", text)
        self.assertNotIn("canonical_n", text)

    def test_original_mapped_inputs_win_over_canonical_palette_inputs(self):
        self.profiles["authored"] = {"lines": ["texture1 authored_n", "texture2 authored_s", "parameter float Roughness 0.7"]}
        source, name, lines = self.choices(self.model("authored"))["@node:pme0_shinl249"]
        text = g.tint_material_text(self.output / "alias.mtr", "alias", "mask", 128, 128, source, (name, lines))
        self.assertIn("texture1 authored_n\n", text)
        self.assertIn("texture2 authored_s\n", text)
        self.assertIn("parameter float Roughness 0.7\n", text)
        self.assertIn("customshaderFS fs_plt_tinter_nm\n", text)

    def test_fixed_diffuse_keeps_authored_custom_shader_outside_tint_catalog(self):
        self.profiles["fixed"] = {"lines": ["texture0 fixed", "customshaderFS fsFlowmap", "texture6 flow_south"]}
        path = self.model("fixed", "pmh0_shinl249")
        with (
            patch.object(g, "find_active_models", return_value={path.stem: path}),
            patch.object(g, "find_modular_human_material_fallbacks", return_value={}),
            patch.object(g, "find_authored_texture_overrides", return_value={}),
            patch.object(g, "find_active_render_surfaces", return_value={"fixed"}),
        ):
            rows, pending, aliases = g.build_model_material_plan({"pmh0_shinl249": {"layers": [7]}})
        self.assertEqual(rows, [])
        self.assertEqual(aliases, {})
        target = pending[path]["@node:pme0_shinl249"]
        self.assertEqual(g._PRESERVED_MATERIALS[target][1], self.profiles["fixed"]["lines"])

    def test_missing_explicit_diffuse_still_suppresses_native_plt(self):
        self.profiles["missing"] = {"lines": ["texture0 absent_raster"], "resolvedTexture0": None}
        self.assertIsNone(self.choices(self.model("missing"))["@node:pme0_shinl249"][0])

    def test_converted_explicit_palette_uses_tint_map_and_preserves_auxiliary_maps(self):
        self.profiles["mapped"] = {"lines": ["texture0 original_plt", "texture1 face_n", "texture2 face_s"], "resolvedTexture0": None}
        entries = {"pmh0_shinl249": {"layers": [7]}, "original_plt": {"layers": [0, 1]}}
        choice = g.native_modular_material_choices(self.model("mapped"), entries)["@node:pme0_shinl249"]
        self.assertEqual(choice, ("original_plt", "mapped", self.profiles["mapped"]["lines"]))
        text = g.tint_material_text(self.output / "alias.mtr", "alias", "packed", 16, 16, choice[0], choice[1:])
        self.assertIn("texture0 plt_white\n", text)
        self.assertIn("texture7 packed\n", text)
        self.assertIn("texture1 face_n\n", text)
        self.assertIn("texture2 face_s\n", text)
        self.assertNotIn("texture0 original_plt\n", text)

    def test_real_authored_raster_wins_even_when_a_converted_palette_shares_its_name(self):
        self.profiles["mapped"] = {"lines": ["texture0 pmh0_shinl249"], "resolvedTexture0": "sw_pt_lshin/pmh0_shinl249.dds"}
        self.assertIsNone(self.choices(self.model("mapped"))["@node:pme0_shinl249"][0])

    def test_inherited_authored_diffuse_is_preserved_with_its_maps_outside_tint_catalog(self):
        self.profiles["pmh0_shinl249"] = {
            "lines": ["texture1 authored_n", "texture2 authored_s"],
            "implicitTexture0": "pmh0_shinl249",
        }
        path = self.model("pmh0_shinl249")
        with (
            patch.object(g, "find_active_models", return_value={path.stem: path}),
            patch.object(g, "find_modular_human_material_fallbacks", return_value={}),
            patch.object(g, "find_authored_texture_overrides", return_value={}),
            patch.object(g, "find_active_render_surfaces", return_value={"pmh0_shinl249"}),
        ):
            rows, pending, aliases = g.build_model_material_plan({"pmh0_shinl249": {"layers": [7]}})
        self.assertEqual(rows, [])
        self.assertEqual(aliases, {})
        target = pending[path]["@node:pme0_shinl249"]
        self.assertEqual(g._PRESERVED_MATERIALS[target], ("pmh0_shinl249", [
            "texture1 authored_n", "texture2 authored_s", "texture0 pmh0_shinl249",
        ]))

    def test_explicit_null_diffuse_does_not_inherit_a_same_name_raster(self):
        self.profiles["mapped"] = {"lines": ["texture0 NULL"], "implicitTexture0": "mapped"}
        self.assertEqual(self.choices(self.model("mapped"))["@node:pme0_shinl249"][0], "pmh0_shinl249")

    def test_null_diffuse_retains_native_palette_and_authored_other_maps(self):
        self.profiles["mapped"] = {"lines": ["texture0 NULL", "texture1 skin_n"]}
        self.assertEqual(self.choices(self.model("mapped"))["@node:pme0_shinl249"][0], "pmh0_shinl249")

    def test_raw_null_bitmap_does_not_autoload_invented_same_name_material(self):
        self.profiles["pme0_shinl249"] = {"lines": ["texture0 fixed"]}
        self.assertEqual(self.choices(self.model("NULL"))["@node:pme0_shinl249"], ("pmh0_shinl249", "", []))

    def test_retired_bitmap_alias_recovers_original_mapped_profile(self):
        self.profiles["authored"] = {"lines": ["texture1 authored_n"]}
        g._MATERIAL_BITMAP_ALIASES["old_alias"] = "authored"
        self.assertEqual(self.choices(self.model("old_alias"))["@node:pme0_shinl249"][1:], ("authored", ["texture1 authored_n"]))

    def test_normal_alpha_cutout_survives_profile_conversion(self):
        text = g.tint_material_text(self.output / "alias.mtr", "alias", "mask", 16, 16, "palette", ("authored_neck", ["customshaderFS pfh0_neck199", "texture1 own_neck_n", "transparencyhint 1"]))
        self.assertIn("texture1 own_neck_n\n", text)
        self.assertIn("parameter float useTexture1Alpha 1.0\n", text)

    def test_audit_rejects_missing_or_modified_preserved_original_material(self):
        g._PRESERVED_MATERIALS["original_alias"] = ("original", ["texture0 original", "customshaderFS fsFlowmap"])
        with patch.object(g, "REPOSITORY_ROOT", self.root):
            self.assertIn("missing preserved authored", g.preserved_material_errors()[0])
            item = self.root / "sw_item"
            item.mkdir()
            path = item / "original_alias.mtr"
            path.write_text("texture0 original\ncustomshaderFS fsFlowmap\n")
            self.assertEqual(g.preserved_material_errors(), [])
            path.write_text("texture0 plt_white\ncustomshaderFS fs_plt_tinter\n")
            self.assertIn("differs from its original", g.preserved_material_errors()[0])


class BaseBodyPaletteTests(unittest.TestCase):
    def test_original_inherited_diffuses_keep_artwork_and_receive_rgb(self):
        from GenerateAuthoredDiffuseTintMaps import SOURCES
        entries = g.load_source_manifest()
        models = g.find_active_models()
        for name, (relative, layer) in SOURCES.items():
            with self.subTest(name=name):
                entry = entries[g.AUTHORED_DIFFUSE_SOURCES[name]]
                self.assertEqual(entry["authoredDiffuse"], name)
                self.assertEqual(entry["layers"], [layer])
                self.assertEqual(entry["diffuseSha256"], hashlib.sha256((g.REPOSITORY_ROOT / relative).read_bytes()).hexdigest())
                choices = g.native_modular_material_choices(models[name], entries)
                self.assertIn(g.AUTHORED_DIFFUSE_SOURCES[name], [source for source, _, _ in choices.values()])
                text = g.mtr_path(g.AUTHORED_DIFFUSE_SOURCES[name]).read_text()
                self.assertIn(f"texture0 {name}\n", text)
                self.assertIn("parameter float useAuthoredDiffuse 1.0\n", text)
                self.assertIn(f"texture1 {name}_n\n", text.lower())
                self.assertIn(f"texture2 {name}_s\n", text.lower())
                decoded = g.decode_dds_layers(g.packed_dds_path(name, entry), 4, 4)
                self.assertTrue((decoded == layer).all())
        catalog = {line.split()[1] for line in g.OUTPUT_2DA.read_text().splitlines()[3:] if len(line.split()) == 4}
        self.assertIn("helm_101", catalog)

    @staticmethod
    def mesh_materials(path, data):
        """Yield (node, texture offset, bitmap, material, skinned) for each binary mesh."""
        import struct
        header = g.FILE_HEADER_SIZE
        pending, seen = [struct.unpack_from("<I", data, header + 72)[0]], set()
        while pending:
            pointer = pending.pop()
            if pointer in seen:
                continue
            seen.add(pointer)
            node = header + pointer
            children, count = struct.unpack_from("<II", data, node + 72)
            content = struct.unpack_from("<I", data, node + 108)[0]
            pending.extend(struct.unpack_from("<I", data, header + children + 4 * i)[0] for i in range(count))
            if not content & 0x20:
                continue
            mesh = node + g.NODE_HEADER_SIZE
            mesh += g.LIGHT_HEADER_SIZE if content & 0x02 else 0
            mesh += g.EMITTER_HEADER_SIZE if content & 0x04 else 0
            mesh += g.REFERENCE_HEADER_SIZE if content & 0x10 else 0
            def read(offset, length=64):
                return data[offset:offset + length].split(b"\0", 1)[0].decode("ascii").lower()
            yield (read(node + 32, 32), mesh + g.MESH_TEXTURE0_OFFSET, read(mesh + g.MESH_TEXTURE0_OFFSET),
                   read(mesh + g.MESH_MATERIAL_NAME_OFFSET), bool(content & 0x40))

    def test_neck012_respirator_shows_its_undyed_artwork_on_every_playable_body(self):
        # Every neck 012 model shares one skinned respirator mesh whose UVs fit the
        # authored p?h0_neck012 art; the legacy PLT atlas is an unrelated torso skin.
        # The male human mesh was exported with bitmap "pmh0_neck012.001" and the
        # elf, dwarf and half-orc copies had none or their own name, so they drew
        # the atlas instead of the art (the authored control landed on the throat).
        models = g.find_active_models()
        catalog = set()
        for line in g.OUTPUT_2DA.read_text().splitlines()[3:]:
            fields = line.split()
            if len(fields) == 4:
                catalog.add((fields[1].lower(), fields[2].lower(), fields[3]))
        for gender in "mf":
            for family in "hedo":
                model = f"p{gender}{family}0_neck012"
                with self.subTest(model=model):
                    path = models[model]
                    data = path.read_bytes()
                    skins = [
                        material for _, _, _, material, skinned in self.mesh_materials(path, data)
                        if skinned
                    ]
                    self.assertEqual(len(skins), 1)
                    self.assertEqual(skins[0], "ad_fh_neck012" if gender == "f" else "ad_mh_mask012")
                    text = g.mtr_path(skins[0]).read_text().lower()
                    self.assertIn(f"texture0 p{gender}h0_neck012\n", text)
                    self.assertIn("parameter float useauthoreddiffuse 1.0\n", text)
                    # The server writes skin, hair and tattoo colors to every material of a
                    # creature, so an exact RGB skin once recolored the whole respirator.
                    # Its selector must be an equipment layer, and tintmap.2da must not
                    # offer the material, or the armor's own dye would reach it instead.
                    mask = re.search(r"^texture7 (\S+)$", text, re.MULTILINE).group(1)
                    layers = set(g.decode_dds_layers(g.tint_directory(mask) / f"{mask}.dds", 4, 4).flat)
                    self.assertEqual(len(layers), 1)
                    self.assertTrue(layers.isdisjoint({0, 1, 8, 9}), layers)
                    self.assertFalse([row for row in catalog if row[:2] == (model, skins[0])])

    def test_neck012_throats_keep_their_materials_and_dye_layers(self):
        # The bare throat is a separate mesh. Five bodies draw it with the skin color.
        # The other three are pinned to what they draw today, so that changing them is
        # deliberate: the half-orc throats sample Cloth 2, and the male human throat
        # draws the respirator's raster, recolored by an exact RGB skin. The respirator
        # beside it must not take the skin, so the two use different materials. The throat
        # keeps the name ad_mh_neck012: a saved color is stored under its material's name,
        # so a new name would drop the colors players already saved for it.
        from CoplanarFaces import binary_meshes
        female, male = "pfh0_n_ne_86150b", "pmh0_n_ne_d4bef5"
        expected = {
            "pfh0": (female, 0), "pfe0": (female, 0), "pfd0": (female, 0), "pfo0": (female, 5),
            "pmh0": ("ad_mh_neck012", 0), "pme0": (male, 0), "pmd0": (male, 0), "pmo0": (male, 5),
        }
        models = g.find_active_models()
        entries = g.load_source_manifest()
        catalog = {tuple(line.split()[1:4]) for line in g.OUTPUT_2DA.read_text().splitlines()[3:]}
        for body, (material, layer) in expected.items():
            model = f"{body}_neck012"
            with self.subTest(model=model):
                data = models[model].read_bytes()
                bound = [name for node, _, _, name, _ in self.mesh_materials(models[model], data)
                         if "neck001g" in node]
                self.assertEqual(bound, [material])
                text = g.mtr_path(material).read_text()
                authored = material == "ad_mh_neck012"
                self.assertIn((model, material, "0" if authored else "0,5"), catalog)
                self.assertEqual("parameter float useAuthoredDiffuse 1.0\n" in text, authored)
                self.assertIn(f"texture0 {'pmh0_neck012' if authored else 'plt_white'}\n", text)
                mask = re.search(r"^texture7 (\S+)$", text, re.MULTILINE).group(1)
                entry = next(e for e in entries.values() if e["texture"] == mask)
                width, height = entry["width"], entry["height"]
                layers = g.decode_dds_layers(g.tint_directory(mask) / f"{mask}.dds", width, height)
                throat, = [mesh for mesh in binary_meshes(data) if "neck001g" in mesh.name]
                # Vertices, edge midpoints and centre of every face, in texels.
                corners = throat.uvs[np.array(throat.faces)] % 1
                weights = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [.5, .5, 0], [0, .5, .5], [.5, 0, .5], [1 / 3] * 3])
                points = np.einsum("wc,fcd->fwd", weights, corners).reshape(-1, 2)
                sampled = layers[(points[:, 1] * height).astype(int), (points[:, 0] * width).astype(int)]
                self.assertEqual(set(sampled.tolist()), {layer})

    def test_authored_controls_do_not_replace_shared_legacy_palette_sources(self):
        from GenerateAuthoredDiffuseTintMaps import SOURCES, validate
        entries = g.load_source_manifest()
        original = {e["model"]: e for e in json.loads(subprocess.check_output(
            ["git", "show", "295c9b215ff7539d45f0db8723cbc510e3d4ec35:tools/TintMapSources.json"], cwd=g.REPOSITORY_ROOT))}
        self.assertEqual(validate(entries), [])
        for name in SOURCES:
            for key in ("sourceSha256", "layers", "width", "height", "texture", "shadeSha256", "layerSha256"):
                self.assertEqual(entries[name][key], original[name][key], f"{name}/{key}")
        models = g.find_active_models()
        for name in ("pfd0_shinl264", "pfe0_shinl264", "pfo0_shinl264"):
            choices = g.native_modular_material_choices(models[name], entries)
            self.assertTrue(choices)
            self.assertTrue(all(source == "pfh0_shinl264" for source, _, _ in choices.values()))

    def test_imported_stock_body_parts_preserve_geometry_and_have_skin_bindings(self):
        records = json.loads(Path(__file__).with_name("StockBodyTintModels.json").read_text())
        models = g.find_active_models()
        self.assertEqual(len(records), 475)
        self.assertIn("pfe0_pelvis001", records)
        catalog = {}
        for line in (g.REPOSITORY_ROOT / "sw_2da/tintmap.2da").read_text().splitlines()[3:]:
            _, model, material, layers = line.split()
            catalog.setdefault(model, {})[material] = layers.split(",")
        for model, record in records.items():
            with self.subTest(model=model):
                path = models[model]
                geometry = bytearray(path.read_bytes())
                for bitmap_offset, _, material_offset, _ in g.read_binary_model_material_fields(path, geometry):
                    geometry[bitmap_offset:bitmap_offset + 64] = bytes(64)
                    geometry[material_offset:material_offset + 64] = bytes(64)
                self.assertEqual(hashlib.sha256(geometry).hexdigest(), record["geometrySha256"])
                bindings = g.read_model_material_bindings(path)
                self.assertTrue(bindings)
                for _, material in bindings:
                    self.assertIn(material, catalog.get(model, {}))
                    self.assertIn("0", catalog[model][material], "exposed skin must receive the creature's skin color")

    def test_female_wookiee_harness_keeps_fur_separate_from_equipment(self):
        original = subprocess.check_output(
            ["git", "show", "de1e6b21f00^:sw_pt_chest/pfe0_chest209.plt"],
            cwd=g.REPOSITORY_ROOT)
        male = subprocess.check_output(
            ["git", "show", "de1e6b21f00^:sw_pt_chest/pme0_chest209.plt"],
            cwd=g.REPOSITORY_ROOT)
        corrected = bytearray(original)
        for offset in range(25, len(corrected), 2):
            if original[offset] == 1 and male[offset] in range(2, 8):
                corrected[offset] = male[offset]
        self.assertEqual(corrected[:24], original[:24])
        self.assertEqual(corrected[24::2], original[24::2], "female shading must remain untouched")
        # Leather straps in the common UV atlas must never sample the fur color.
        straps = [i for i in range(25, len(male), 2) if male[i] == 7]
        self.assertEqual(len(straps), 69364)
        self.assertTrue(all(corrected[i] == 7 for i in straps))
        self.assertTrue(all(corrected[i] == original[i] for i in range(25, len(male), 2)
                            if male[i] == 1 or original[i] != 1))
        entry = g.load_source_manifest()["pfe0_chest209"]
        self.assertEqual(entry["sourceSha256"], hashlib.sha256(corrected).hexdigest())
        expected = g.np.frombuffer(corrected[25::2], dtype=g.np.uint8).reshape(768, 768)
        decoded = g.decode_dds_layers(g.packed_dds_path("pfe0_chest209", entry), 768, 768)
        g.np.testing.assert_array_equal(decoded, expected)

    def test_stock_neck_two_exposes_skin_and_cloth_for_both_sexes_and_phenotypes(self):
        entries = g.load_source_manifest()
        catalog = {}
        for line in (g.REPOSITORY_ROOT / "sw_2da/tintmap.2da").read_text().splitlines()[3:]:
            _, model, material, layers = line.split()
            catalog.setdefault(model, {})[material] = set() if layers == "****" else {int(layer) for layer in layers.split(",")}
        for gender in "fm":
            source = f"p{gender}h0_neck002"
            self.assertEqual(entries[source]["layers"], [0, 4])
            for race in "adegho":
                for phenotype in (0, 2):
                    name = f"p{gender}{race}{phenotype}_neck002"
                    with self.subTest(model=name):
                        path = g.REPOSITORY_ROOT / "sw_pt_neck" / f"{name}.mdl"
                        self.assertTrue(path.is_file(), "stock neck meshes need explicit tint bindings")
                        bindings = g.read_model_material_bindings(path)
                        self.assertTrue(bindings)
                        for _, material in bindings:
                            self.assertEqual(catalog[name][material], {0, 4})
                            text = g.mtr_path(material).read_text()
                            self.assertIn(f"texture7 {entries[source]['texture']}\n", text)
                            self.assertIn("customshaderFS fs_plt_tinter\n", text)

    def test_reported_heads_bind_their_existing_tint_maps(self):
        entries = g.load_source_manifest()
        for name in ("pfh0_head232", "pmh0_head231"):
            with self.subTest(name=name):
                bindings = g.read_model_material_bindings(g.REPOSITORY_ROOT / "sw_pt_head" / f"{name}.mdl")
                self.assertTrue(bindings)
                self.assertEqual({material for _, material in bindings}, {name})
                text = g.mtr_path(name).read_text()
                self.assertIn("texture0 plt_white\n", text)
                self.assertIn(f"texture7 {entries[name]['texture']}\n", text)
                self.assertIn(f"texture1 {name}_n\n", text)
                self.assertIn("texture2 null\n", text)
                self.assertIn(f"texture9 {name}_a\n", text)

    def test_right_thigh_265_retains_its_recovered_original_palette(self):
        entry = g.load_source_manifest()["pmh0_legr265"]
        self.assertEqual(entry["sourceSha256"], "940c846cb05ea6859b644c646c779c73df5a6de5b5e1a999c1c58823fe8f4137")
        self.assertEqual((entry["width"], entry["height"]), (1024, 1024))
        self.assertEqual(entry["layers"], [2, 4, 5, 6])
        self.assertIsNone(g.check_dds(g.packed_dds_path("pmh0_legr265", entry), 1024, 1024))

    def test_restored_master_hand_models_use_their_original_full_size_palettes(self):
        # The hand meshes/UVs were restored from master; the earlier stock mask
        # is 64px and lays the hand shading out differently despite sharing Skin.
        entries = g.load_source_manifest()
        for name in ("pmh0_handl001", "pmh0_handr001"):
            with self.subTest(name=name):
                entry = entries[name]
                self.assertEqual(entry["sourceSha256"], "2d71bdc7106ac85a2d28d08824e7e7f2193210a3fc5aa5bfde0f8b4e075983c8")
                self.assertEqual((entry["width"], entry["height"]), (256, 256))
                self.assertEqual(entry["layers"], [0])
                path = g.packed_dds_path(name, entry)
                self.assertIsNone(g.check_dds(path, 256, 256))
                self.assertEqual(path.with_suffix(".txi").read_text().strip(), "mipmap 1")
                for material in [name] + entry.get("aliases", []):
                    lines = g.mtr_path(material).read_text().splitlines()
                    self.assertIn("parameter float tintMapWidth 256.0", lines)
                    self.assertIn("parameter float tintMapHeight 256.0", lines)
                    self.assertIn(f"texture7 {entry['texture']}", lines)

    def test_mip_block_with_more_layers_than_bc4_can_encode_still_writes(self):
        layer = np.kron(np.arange(16, dtype=np.uint8).reshape(4, 4) % 9, np.ones((4, 4), dtype=np.uint8))
        shade = np.zeros((16, 16), dtype=np.uint8)
        with self.assertRaises(ValueError):
            g.packed_level(*g.packed_mip_levels(shade, layer)[2])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tm_nine_layers.dds"
            g.write_packed_dds(path, 16, 16, shade, layer)
            self.assertIsNone(g.check_dds_payload(path, 16, 16))
            np.testing.assert_array_equal(g.decode_dds_layers(path, 16, 16), layer)

    def test_odd_sized_mip_levels_average_the_whole_image(self):
        shade = np.full((5, 7), 10, dtype=np.uint8)
        shade[-1, :] = 200
        shade[:, -1] = 200
        levels = g.packed_mip_levels(shade, np.zeros((5, 7), dtype=np.uint8))
        self.assertEqual(int(levels[-1][0][0, 0]), round(float(shade.mean())))

    def test_even_sized_mip_levels_average_each_two_by_two_block(self):
        shade = np.array([[0, 2, 10, 10], [2, 4, 10, 10]], dtype=np.uint8)
        level = g.packed_mip_levels(shade, np.zeros((2, 4), dtype=np.uint8))[1][0]
        np.testing.assert_array_equal(level, [[2, 10]])

    def test_stock_foot_models_retain_their_matching_stock_palettes(self):
        entries = g.load_source_manifest()
        for name in ("pmh0_footl001", "pmh0_footr001"):
            with self.subTest(name=name):
                self.assertEqual(entries[name]["sourceSha256"], "c24bb70dcc7e06c20af52193b908f36da048381712e23c1979cfe480de8af1d5")
                self.assertEqual((entries[name]["width"], entries[name]["height"]), (64, 64))


class RevanHelmetTests(unittest.TestCase):
    """Helmet 223's mask always shows KOTOR's artwork and reflection; its hood takes Cloth 1 dyes."""

    def test_material_binds_the_recorded_artwork_and_reflection(self):
        entry = g.load_source_manifest()["helm_223"]
        artwork = g.REPOSITORY_ROOT / f"sw_pt_helm/{g.REVAN_DIFFUSE}.dds"
        self.assertEqual(entry["authoredDiffuse"], g.REVAN_DIFFUSE)
        self.assertEqual(entry["diffuseSha256"], hashlib.sha256(artwork.read_bytes()).hexdigest())
        path = g.mtr_path("helm_223")
        self.assertEqual(g.check_tint_mtr_structure(path), [])
        lines = path.read_text().splitlines()
        for line in (f"customshaderFS {g.REVAN_FRAGMENT_SHADER}", f"texture0 {g.REVAN_DIFFUSE}",
                     f"texture9 {g.REVAN_ENVIRONMENT}", f"texture7 {entry['texture']}"):
            self.assertIn(line, lines)
        # useAuthoredDiffuse would stop the hood from taking preset dyes.
        self.assertNotIn("parameter float useAuthoredDiffuse 1.0", lines)
        # The generator reproduces the shipped material.
        text = g.tint_material_text(path, "helm_223", entry["texture"], entry["width"], entry["height"],
                                    native_palette=True)
        self.assertEqual(text.splitlines(), lines)

    def test_only_the_hood_is_cloth_1(self):
        entry = g.load_source_manifest()["helm_223"]
        layers = g.decode_dds_layers(g.REPOSITORY_ROOT / entry["output"], entry["width"], entry["height"])
        # The hood's UVs end at row 154 and the mask's start at row 215. A stray
        # Cloth 1 texel on the mask would show the hood's dye as a speckle.
        self.assertEqual(set(layers[:184].flat), {4})
        self.assertEqual(set(layers[184:].flat), {3, 6})

    def test_only_the_hood_is_offered_for_dyeing(self):
        self.assertEqual(g.offered_layers("helm_223", g.load_source_manifest()["helm_223"]), [4])
        rows = [line.split()[1:] for line in g.OUTPUT_2DA.read_text().splitlines() if "helm_223" in line]
        self.assertEqual(rows, [["helm_223", "helm_223", "4"]])

    # Everything fs_rv_kotor223 adds to main(): every layer but Cloth 1 outputs the
    # artwork over its reflection, at full palette coverage, and no palette color.
    STATIC_MASK = """\
    // Only the hood (Cloth 1, layer 4) keeps its dye. The mask shows the artwork.
    vec4 artwork = texture2D(texUnit0, vVertexTexCoords);
    vec3 ray = mat3(m_view_inv) * reflect(normalize(vPosView.xyz), normalize(vVertexNormal));
    if (layer < 3.5 || layer > 4.5)
        paletteColor = vec4(mix(SampleAuthoredMetal(ray), artwork.rgb, artwork.a), 1.0);
"""
    # The whole helper: any change to how a direction picks its face and texel must update this.
    REFLECTION = """\
// Sample six 64px environment faces packed as +X -X +Y -Y / +Z -Z.
vec3 SampleAuthoredMetal(vec3 r)
{
    vec3 a = abs(r);
    vec2 uv;
    vec2 tile;
    if (a.x >= max(a.y, a.z))
    {
        uv = vec2(-sign(r.x)*r.z, -r.y) / a.x;
        tile = vec2(r.x > 0.0 ? 0.0 : 1.0, 0.0);
    }
    else if (a.y >= a.z)
    {
        uv = vec2(r.x, sign(r.y)*r.z) / a.y;
        tile = vec2(r.y > 0.0 ? 2.0 : 3.0, 0.0);
    }
    else
    {
        uv = vec2(sign(r.z)*r.x, -r.y) / a.z;
        tile = vec2(r.z > 0.0 ? 0.0 : 1.0, 1.0);
    }
    vec2 face = clamp(uv * 0.5 + 0.5, vec2(0.5/64.0), vec2(63.5/64.0));
    return texture2D(texUnit9, (tile + face) / vec2(4.0, 2.0)).rgb;
}

"""

    @staticmethod
    def shader_code(name):
        text = (g.REPOSITORY_ROOT / f"sw_shader/{name}.shd").read_text().replace("\r\n", "\n")
        return text[text.index("#define SHADER_TYPE"):]

    def assert_static_mask(self, revan):
        start, main = revan.index("// Sample six 64px environment faces"), revan.index("void main ()")
        self.assertEqual(revan[start:main], self.REFLECTION, "the mask reflects the texture9 faces by direction")
        revan = revan[:start] + revan[main:]
        start = revan.index("    // Only the hood (Cloth 1, layer 4) keeps its dye.")
        end = revan.index("    vec3 vTint = paletteColor.rgb;")
        self.assertEqual(revan[start:end], self.STATIC_MASK, "the mask must output its artwork, not a dye")
        self.assertEqual(revan[:start] + revan[end:], self.shader_code(g.TINT_MAPPED_FRAGMENT_SHADER),
                         "port the fs_plt_tinter_nm change to fs_rv_kotor223")

    def test_shader_is_the_mapped_tint_shader_plus_the_static_mask(self):
        self.assert_static_mask(self.shader_code(g.REVAN_FRAGMENT_SHADER))

    def test_static_mask_check_rejects_a_mask_that_does_not_draw_its_artwork(self):
        revan = self.shader_code(g.REVAN_FRAGMENT_SHADER)
        output = "paletteColor = vec4(mix(SampleAuthoredMetal(ray), artwork.rgb, artwork.a), 1.0);"
        for before, after in ((output, "{ }"), (output, "paletteColor = paletteColor;"),
                              ("texture2D(texUnit0, vVertexTexCoords);\n    vec3 ray", "paletteColor;\n    vec3 ray"),
                              ("    vec2 face = clamp(uv", "    tile = vec2(0.0);\n    vec2 face = clamp(uv"),
                              ("    vec2 face = clamp(uv", "    uv = tile = vec2(0.0);\n    vec2 face = clamp(uv"),
                              ("return texture2D(texUnit9, (tile + face) / vec2(4.0, 2.0)).rgb;", "return vec3(0.0);")):
            with self.subTest(after=after):
                self.assertEqual(revan.count(before), 1)
                with self.assertRaises(AssertionError):
                    self.assert_static_mask(revan.replace(before, after))


if __name__ == "__main__":
    unittest.main()
