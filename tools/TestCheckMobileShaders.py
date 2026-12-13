"""Mobile NWN:EE compiles shaders as GLSL ES 1.00; a failing one blanks the 3D view."""
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import CheckMobileShaders as mobile

try:
    GLSLANG = mobile.find_glslang(None)
except SystemExit:
    GLSLANG = None

# Beamdog's engine includes are read from the local install, never committed.
# The harness tests use small stand-ins; only the tests that compile real
# shaders need the install.
try:
    ENGINE = mobile.load_engine_includes(mobile.DEFAULT_GAME_DATA)
except FileNotFoundError:
    ENGINE = None
NEEDS_INSTALL = "needs glslang and an NWN:EE install (NWN_GAME_DATA)"


def fixture(root: Path, shaders: dict, materials: dict | None = None) -> Path:
    (root / "sw_shader").mkdir()
    (root / "sw_item").mkdir()
    (root / "hakbuilder.json").write_text(json.dumps(
        {"HakList": [{"Name": "sw_shader", "Path": "./sw_shader/"}, {"Name": "sw_item", "Path": "./sw_item/"}]}))
    for name, text in shaders.items():
        (root / "sw_shader" / f"{name}.shd").write_bytes(text.replace("\n", "\r\n").encode("latin-1"))
    for name, text in (materials or {}).items():
        (root / "sw_item" / f"{name}.mtr").write_text(text)
    return root


FRAGMENT = "#define SHADER_TYPE 2\nuniform float level;\n{body}\nvoid main()\n{{\n{main}\n}}\n"


def fragment(body: str = "", main: str = "    gl_FragColor = vec4(level);") -> str:
    return FRAGMENT.format(body=body, main=main)


class CheckMobileShadersTests(unittest.TestCase):
    def run_check(self, root: Path, compiler=None):
        out = io.StringIO()
        with patch.object(mobile, "find_glslang", lambda explicit: GLSLANG or "glslang"):
            if compiler is None:
                failures = mobile.check(root, {}, out=out)
            else:
                with patch.object(mobile, "compile_source", compiler), \
                        patch.object(mobile, "limits_config", lambda glslang, work: None):
                    failures = mobile.check(root, {}, out=out)
        return failures, out.getvalue()

    def test_header_declares_mobile_es_100_and_every_engine_macro(self):
        source = mobile.header("frag", mobile.configurations()[0])
        self.assertTrue(source.startswith("#version 100\nprecision mediump float;\n"))
        self.assertIn("\n#define MOBILE\n", source)
        for macro in ["SHADER_QUALITY_MODE", "FRAGMENT_LIGHTING", "KEYHOLING_ENABLED",
                      "GAMMA_CORRECTION", "MAX_NUM_LIGHTS", "BUILD_VERSION", "BUILD_REVISION"]:
            self.assertIn(f"#define {macro} ", source)
        self.assertNotIn("precision", mobile.header("vert", mobile.configurations()[0]))
        self.assertEqual(24, len(mobile.configurations()))

    def test_includes_take_shipped_shaders_before_engine_includes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = fixture(Path(directory), {"inc_shared": "float Ours() { return 1.0; }"})
            engine = {"inc_shared": "float Engine() { return 0.0; }",
                      "inc_other": '#include "inc_shared"\nfloat Other() { return 2.0; }'}
            shaders = mobile.shipped_shaders(root)
            text = mobile.expand('#include "inc_other"\n', shaders, engine)
            self.assertIn("Ours()", text)
            self.assertIn("Other()", text)
            self.assertNotIn("Engine()", text)

    def test_missing_include_fails_instead_of_passing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = fixture(Path(directory), {"fs_broken": '#include "inc_gone"\n' + fragment()})
            with self.assertRaisesRegex(FileNotFoundError, "inc_gone"):
                self.run_check(root, compiler=lambda *args: (True, ""))

    def test_engine_spelling_patch_must_still_match_the_installed_include(self):
        with self.assertRaisesRegex(ValueError, "ENGINE_ES_SPELLINGS"):
            mobile.resolve("inc_target", {}, {"inc_target": "float t = 0.5;"})

    def test_a_missing_install_skips_the_compile_with_a_message(self):
        out = io.StringIO()
        with tempfile.TemporaryDirectory() as directory, patch("sys.stdout", out), \
                patch.object(mobile, "check", lambda **kwargs: self.fail("compiled without an install")):
            status = mobile.main(["--game-data", directory])
        self.assertEqual(0, status)
        self.assertIn("SKIPPED: shaders not compiled for mobile", out.getvalue())
        self.assertIn("NWN_GAME_DATA", out.getvalue())

    def test_a_haks_build_fails_without_an_install(self):
        out = io.StringIO()
        with tempfile.TemporaryDirectory() as directory, patch("sys.stdout", out), \
                patch.object(mobile, "check", lambda **kwargs: self.fail("compiled without an install")):
            status = mobile.main(["--game-data", directory, "--require-install"])
        self.assertEqual(1, status)
        self.assertIn("FAILED: shaders not compiled for mobile", out.getvalue())
        self.assertIn("--require-install", Path(mobile.ROOT, "BuildHaks.cmd").read_text())

    def test_a_single_shader_run_still_checks_materials(self):
        with tempfile.TemporaryDirectory() as directory, patch("sys.stdout", io.StringIO()), \
                patch.object(mobile, "check", lambda **kwargs: []), \
                patch.object(mobile, "load_engine_includes", lambda game_data: {}), \
                patch.object(mobile, "check_materials", lambda root, shaders: ["sw_item/x.mtr (fs_tint): rowSkin"]):
            self.assertEqual(1, mobile.main(["--shader", "fs_tint", "--game-data", directory]))

    def test_shaders_included_by_others_and_non_shaders_are_not_compiled_alone(self):
        compiled = []

        def compiler(glslang, kind, source, work, limits=None):
            compiled.append(source)
            return True, ""

        with tempfile.TemporaryDirectory() as directory:
            root = fixture(Path(directory), {
                "fsdispatch": '#include "fspart"\n',
                "fspart": fragment(),
                "pmh0_head1": "customshaderFS fs_plt_tinter\ntexture0 white\n",
            })
            failures, output = self.run_check(root, compiler)
        self.assertEqual([], failures)
        # Both the dispatcher and the complete shader it includes are compiled.
        self.assertEqual(2 * len(mobile.configurations()), len(compiled))
        self.assertIn("ok    sw_shader/fsdispatch.shd (frag)", output)
        self.assertIn("ok    sw_shader/fspart.shd (frag)", output)
        self.assertIn("skip  sw_shader/pmh0_head1.shd: no main()", output)

    def test_checking_one_include_compiles_every_shader_that_uses_it(self):
        compiled = []

        def compiler(glslang, kind, source, work, limits=None):
            compiled.append(source)
            return True, ""

        with tempfile.TemporaryDirectory() as directory:
            root = fixture(Path(directory), {
                "fsouter": '#include "fsmiddle"\n',
                "fsmiddle": '#include "inc_part"\n' + fragment(),
                "inc_part": "float Part() { return 1.0; }",
                "fsother": fragment(),
            })
            out = io.StringIO()
            with patch.object(mobile, "find_glslang", lambda explicit: "glslang"), \
                    patch.object(mobile, "compile_source", compiler), \
                    patch.object(mobile, "limits_config", lambda glslang, work: None):
                failures = mobile.check(root, {}, only=["inc_part.shd"], out=out)
                with self.assertRaisesRegex(SystemExit, "inc_gone"):
                    mobile.check(root, {}, only=["inc_gone"], out=io.StringIO())
        self.assertEqual([], failures)
        self.assertIn("ok    sw_shader/fsouter.shd (frag)", out.getvalue())
        self.assertIn("ok    sw_shader/fsmiddle.shd (frag)", out.getvalue())
        self.assertIn("skip  sw_shader/inc_part.shd: no main()", out.getvalue())
        self.assertNotIn("fsother", out.getvalue())
        self.assertEqual(2 * len(mobile.configurations()), len(compiled))

    def test_shaders_included_only_for_older_client_builds_are_skipped_with_the_condition(self):
        compiled = []

        def compiler(glslang, kind, source, work, limits=None):
            compiled.append(source)
            return True, ""

        dispatch = ("#if BUILD_VERSION <= 8193 && BUILD_REVISION <= 34\n#include \"fsold\"\n#else\n"
                    "#include \"fsnew\"\n#endif\n")
        with tempfile.TemporaryDirectory() as directory:
            root = fixture(Path(directory), {"fsdispatch": dispatch, "fsold": fragment(), "fsnew": fragment()})
            failures, output = self.run_check(root, compiler)
        self.assertEqual([], failures)
        self.assertIn("ok    sw_shader/fsnew.shd (frag)", output)
        self.assertIn("skip  sw_shader/fsold.shd: only included under #if BUILD_VERSION <= 8193 && "
                      "BUILD_REVISION <= 34; the checked client is 8193.37", output)
        self.assertEqual(2 * len(mobile.configurations()), len(compiled))
        self.assertEqual({}, mobile.unreachable_includes("#ifdef MOBILE\n#include \"a\"\n#endif\n"))
        self.assertEqual({}, mobile.unreachable_includes("#if BUILD_REVISION >= 35\n#include \"a\"\n#endif\n"))

    def test_every_failing_configuration_is_reported(self):
        def compiler(glslang, kind, source, work, limits=None):
            broken = "#define SHADER_QUALITY_MODE 2" in source
            return not broken, "ERROR: shader:9: 'x' : broken" if broken else ""

        with tempfile.TemporaryDirectory() as directory:
            root = fixture(Path(directory), {"fs_quality": fragment()})
            failures, output = self.run_check(root, compiler)
        self.assertEqual(8, len(failures))
        self.assertIn("FAIL  sw_shader/fs_quality.shd (frag): 8/24 configurations", output)
        self.assertIn("SHADER_QUALITY_MODE=2", output)

    def test_derivative_shaders_also_compile_without_the_extension(self):
        compiled = []

        def compiler(glslang, kind, source, work, limits=None):
            compiled.append(source)
            return True, ""

        shader = ("#ifdef GL_OES_standard_derivatives\n#extension GL_OES_standard_derivatives : enable\n#endif\n"
                  + fragment(main="#ifdef GL_OES_standard_derivatives\n    gl_FragColor = vec4(dFdx(level));\n"
                                  "#else\n    gl_FragColor = vec4(level);\n#endif"))
        with tempfile.TemporaryDirectory() as directory:
            root = fixture(Path(directory), {"fs_deriv": shader})
            failures, output = self.run_check(root, compiler)
        self.assertEqual([], failures)
        self.assertIn(f"ok    sw_shader/fs_deriv.shd (frag): {2 * len(mobile.configurations())} configurations", output)
        fallback = [source for source in compiled if mobile.NO_DERIVATIVES in source]
        self.assertEqual(len(mobile.configurations()), len(fallback))
        self.assertTrue(all("#extension" not in source for source in fallback))

    def test_every_run_states_how_its_prelude_may_differ_from_mobile(self):
        with tempfile.TemporaryDirectory() as directory:
            root = fixture(Path(directory), {"fs_plain": fragment()})
            _, output = self.run_check(root, lambda *args, **kwargs: (True, ""))
        for line in mobile.PRELUDE_NOTES:
            self.assertIn(line, output)

    def test_materials_must_set_nonzero_desktop_only_defaults(self):
        shader = fragment(body="#ifdef MOBILE\nuniform float rowSkin;\nuniform float glow;\n#else\n"
                               "uniform float rowSkin = 0.000244;\nuniform float glow = 0.0;\n#endif")
        with tempfile.TemporaryDirectory() as directory:
            root = fixture(Path(directory), {"fs_tint": shader}, materials={
                "set": "customshaderFS fs_tint\nparameter float rowSkin 0.000244\n",
                "unset": "customshaderVS vslit\ncustomshaderFS FS_TINT\ntexture0 white\n",
                "other": "customshaderFS fslit_nm\n",
            })
            out = io.StringIO()
            problems = mobile.check_materials(root, mobile.shipped_shaders(root), out=out)
        self.assertEqual(["sw_item/unset.mtr (fs_tint): rowSkin"], problems)

    def test_materials_must_set_defaults_declared_in_included_shaders(self):
        with tempfile.TemporaryDirectory() as directory:
            root = fixture(Path(directory), {
                "fs_parent": '#include "inc_rows"\n' + fragment(),
                "inc_rows": "#ifndef MOBILE\nuniform float rowSkin = 0.000244;\n#else\nuniform float rowSkin;\n#endif",
            }, materials={"parent": "customshaderFS fs_parent\n"})
            problems = mobile.check_materials(root, mobile.shipped_shaders(root), out=io.StringIO())
        self.assertEqual(["sw_item/parent.mtr (fs_parent): rowSkin"], problems)

    @unittest.skipUnless(GLSLANG, "glslang is not installed")
    def test_glslang_rejects_what_mobile_rejects_and_accepts_mobile_guards(self):
        cases = {
            "bitwise": (fragment(body="uniform int packedBits;", main="    gl_FragColor = vec4(float(packedBits & 7));"), False),
            "bitwise_guarded": (fragment(body="uniform int packedBits;", main=(
                "#ifndef MOBILE\n    gl_FragColor = vec4(float(packedBits & 7));\n#else\n"
                "    gl_FragColor = vec4(level);\n#endif")), True),
            "uniform_default": (fragment(body="uniform float row = 0.5;"), False),
            "undefined_macro_in_if": (fragment(body="#if NOT_DEFINED_YET == 1\nfloat unused;\n#endif"), False),
            "int_to_float": (fragment(body="uniform int timer;", main="    gl_FragColor = vec4(timer / 1000.0);"), False),
            "texel_fetch": (fragment(body="uniform sampler2D mask;",
                                     main="    gl_FragColor = texelFetch(mask, ivec2(0), 0);"), False),
            "derivatives_without_extension": (fragment(main="    gl_FragColor = vec4(dFdx(level));"), False),
            "while_loop": (fragment(main="    float v = level;\n    while (v < 1.0) v += 0.5;\n"
                                         "    gl_FragColor = vec4(v);"), False),
            "do_while_loop": (fragment(main="    float v = level;\n    do { v += 0.5; } while (v < 1.0);\n"
                                            "    gl_FragColor = vec4(v);"), False),
            "sampler_array_variable_index": (fragment(body="uniform sampler2D layers[2];", main=(
                "    gl_FragColor = texture2D(layers[int(level)], vec2(0.0));")), False),
            "varying_array_variable_index": (fragment(body="varying vec4 uvs[2];", main=(
                "    gl_FragColor = uvs[int(level)];")), False),
            "inductive_loop": (fragment(main="    float v = 0.0;\n    for (int i = 0; i < 4; i++) v += level;\n"
                                             "    gl_FragColor = vec4(v);"), True),
            "derivatives_with_extension": (
                "#ifdef GL_OES_standard_derivatives\n#extension GL_OES_standard_derivatives : enable\n#endif\n"
                + fragment(main="    gl_FragColor = vec4(dFdx(level));"), True),
        }
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            for name, (body, expected) in cases.items():
                with self.subTest(name):
                    source = mobile.header("frag", mobile.configurations()[0]) + mobile.expand(body, {}, work)
                    limits = mobile.limits_config(GLSLANG, work)
                    ok, log = mobile.compile_source(GLSLANG, "frag", source, work, limits)
                    self.assertEqual(expected, ok, log)

    @unittest.skipUnless(GLSLANG and ENGINE, NEEDS_INSTALL)
    def test_stock_engine_passes_compile_against_the_installed_includes(self):
        # Controls for the harness: the engine's own post-process and lit passes.
        stock = {
            "fsfbpostpr": '#define SHADER_TYPE 2\n#include "inc_postpr"\nvoid main()\n{\n'
                          '\tgl_FragColor = FS_PostProcess();\n}\n',
            "fslit": "#define SHADER_TYPE 2\n#define FOG 1\n#define KEYHOLING 1\n#define LIGHTING 1\n"
                     '#include "inc_standard"\nvoid main ()\n{\n    FragmentColor = vec4(1.0);\n'
                     "    SetupStandardShaderInputs();\n    ApplyStandardShader();\n"
                     "    gl_FragColor = FragmentColor;\n}\n",
        }
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            limits = mobile.limits_config(GLSLANG, work)
            for name, text in stock.items():
                for config in mobile.configurations():
                    source = mobile.header("frag", config) + mobile.expand(text, {}, ENGINE)
                    ok, log = mobile.compile_source(GLSLANG, "frag", source, work, limits)
                    self.assertTrue(ok, f"{name} {mobile.describe(config)}\n{log}")

    @unittest.skipUnless(GLSLANG and ENGINE, NEEDS_INSTALL)
    def test_engine_still_breaks_the_appendix_a_limits_left_unenforced(self):
        # If the stock mobile code stops breaking one of these limits, move it to
        # APPENDIX_A_ENFORCED so shipped shaders cannot break it either.
        lit = ("#define SHADER_TYPE 2\n#define FOG 1\n#define KEYHOLING 1\n#define LIGHTING 1\n"
               '#include "inc_standard"\nvoid main ()\n{\n    FragmentColor = vec4(1.0);\n'
               "    SetupStandardShaderInputs();\n    ApplyStandardShader();\n    gl_FragColor = FragmentColor;\n}\n")
        postprocess = ('#define SHADER_TYPE 2\n#include "inc_postpr"\nvoid main()\n{\n'
                       "\tgl_FragColor = FS_PostProcess();\n}\n")
        cases = {"nonInductiveForLoops": lit, "generalUniformIndexing": lit, "generalVariableIndexing": postprocess}
        self.assertEqual(set(mobile.APPENDIX_A_ENGINE_BREAKS), set(cases))
        config = next(item for item in mobile.configurations() if item["FRAGMENT_LIGHTING"] == 1)
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            default = __import__("subprocess").run([GLSLANG, "-c"], capture_output=True, text=True).stdout
            for limit, text in cases.items():
                with self.subTest(limit):
                    conf = work / f"{limit}.conf"
                    conf.write_text(default.replace(f"{limit} 1", f"{limit} 0"), encoding="ascii")
                    source = mobile.header("frag", config) + mobile.expand(text, {}, ENGINE)
                    ok, log = mobile.compile_source(GLSLANG, "frag", source, work, conf)
                    self.assertFalse(ok, f"the engine includes now meet {limit}; enforce it")
                    self.assertIn("limitations", log)

    @unittest.skipUnless(GLSLANG and ENGINE, NEEDS_INSTALL)
    def test_shipped_shaders_compile_on_mobile(self):
        out = io.StringIO()
        failures = mobile.check(engine=ENGINE, out=out)
        self.assertEqual([], failures, out.getvalue())

    def test_shipped_materials_set_every_desktop_only_default(self):
        out = io.StringIO()
        self.assertEqual([], mobile.check_materials(mobile.ROOT, mobile.shipped_shaders(), out=out))


if __name__ == "__main__":
    unittest.main()
