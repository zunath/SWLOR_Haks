"""Every Freelancer ship model in sw_cr_vehicle must name textures that exist.

The repair ship, mining ship, small transport, heavy lifter and four other
c_fl_* ships drew flat white because their meshes named utility_panels_0x,
utility_screen_bit and utility_windows_128: longer than a 16-character resref
and present in no HAK. This checks every c_fl_* model's bitmaps, lightmaps,
emitter textures and material texture slots against the configured HAK folders.
"""
import json
from pathlib import Path
import re
import unittest

from AuditModelTextures import EMPTY, TEXTURES, model_surfaces

ROOT = Path(__file__).resolve().parents[1]
RESREF_LIMIT = 16
# Base-game textures (nwn_base.key) the ships use.
STOCK_TEXTURES = {"fxpa_flare"}


def hak_resources():
    """Return ({(name, extension): path}, [configured HAK folders not checked out]).

    Earlier HAKs in hakbuilder.json win, as they do in the module's HAK list.
    """
    resources, missing = {}, []
    for hak in json.loads((ROOT / "hakbuilder.json").read_text())["HakList"]:
        directory = ROOT / hak["Path"]
        if not directory.is_dir():
            missing.append(hak["Path"])
            continue
        for path in directory.iterdir():
            if path.is_file():
                resources.setdefault((path.stem.lower(), path.suffix[1:].lower()), path)
    return resources, missing


def freelancer_models():
    return sorted(path for path in (ROOT / "sw_cr_vehicle").glob("*.mdl")
                  if path.stem.lower().startswith("c_fl_"))


class FreelancerShipTextureTests(unittest.TestCase):
    def test_every_freelancer_ship_texture_resolves(self):
        resources, missing_folders = hak_resources()
        models = freelancer_models()
        self.assertGreater(len(models), 0, "no c_fl_* models found in sw_cr_vehicle")

        def resolves(name):
            return name in STOCK_TEXTURES or any((name, ext) in resources for ext in TEXTURES)

        problems = []
        for path in models:
            model = path.stem.lower()

            def check(node, kind, name):
                name = name.lower()
                if name in EMPTY:
                    return
                if len(name) > RESREF_LIMIT:
                    problems.append(f"{model} {node} {kind} '{name}' is longer than {RESREF_LIMIT} characters")
                elif not resolves(name):
                    problems.append(f"{model} {node} {kind} '{name}' is in no HAK")

            for node, bitmap, material, lightmap, emitter in model_surfaces(path.read_bytes()):
                check(node, "bitmap", bitmap)
                check(node, "lightmap", lightmap)
                check(node, "emitter", emitter)
                if material in EMPTY:
                    continue
                material_path = resources.get((material, "mtr"))
                if material_path is None:
                    problems.append(f"{model} {node} material '{material}' is in no HAK")
                    continue
                text = material_path.read_text(encoding="latin-1")
                for slot, name in re.findall(r"(?im)^\s*(texture\d+)\s+(\S+)", text):
                    check(node, f"{material}.mtr {slot}", name)

        if problems and missing_folders:
            problems.append("HAK folders not checked out (sparse checkout?): " + ", ".join(missing_folders))
        self.assertEqual(problems, [], "\n".join(problems))


if __name__ == "__main__":
    unittest.main()
