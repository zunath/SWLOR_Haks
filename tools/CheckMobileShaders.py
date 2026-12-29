#!/usr/bin/env python3
"""Compile every shipped shader the way the NWN:EE mobile client does.

Mobile NWN:EE (Android, iOS) compiles shaders as GLSL ES 1.00 with MOBILE
defined (the engine's own inc_common replaces transpose() under MOBILE, which
only ES 1.00 lacks). ES 1.00 has no integer bitwise operators, no texelFetch,
textureSize, texture() or textureLod(), no uniform initializers, no implicit
int-to-float conversion, no undefined macros in #if, and dFdx/dFdy only through
GL_OES_standard_derivatives. A SWLOR shader that uses any of them outside an
`#ifndef MOBILE` block fails to compile on mobile; when that shader is the
full-screen post-processing pass, mobile players see a flat grey 3D view.

The check builds each shader the way the engine does:

* `#include "name"` is replaced by name.shd, from the HAKs first and then from
  the engine's own includes, read at run time from the local NWN:EE install
  (data/base_shaders.bif through nwn_base.key and nwn_retail.key). Beamdog's
  shader files are never copied into this repository. Without an install the
  shader compile is skipped with a message.
* An ES 1.00 header with MOBILE and the engine's configuration macros is
  prepended, and every combination of the macros the client varies is compiled
  with Khronos glslang. Shaders that use GL_OES_standard_derivatives are also
  compiled as if the driver lacked it, so the fallback is checked too.
* glslang enforces the GLSL ES 1.00 Appendix A limits the stock mobile shaders
  meet (APPENDIX_A_ENFORCED). The stock shaders break the other three
  (APPENDIX_A_ENGINE_BREAKS), so drivers that run NWN accept those.

The real mobile prelude is not readable from a desktop install; PRELUDE_NOTES
lists where this one may differ, and every run prints it.

Every shipped .shd with main() is compiled, also when another shader includes
it, unless every shader that includes it does so only under a BUILD_VERSION /
BUILD_REVISION condition the checked client build does not meet (fsflowmap
selects fsflowmap_34 only for 8193.34 and older); that skip names the condition.
A .shd without main() is checked through the shaders that use it. The check
also requires every material whose shader gives a uniform a nonzero
desktop-only default, in its own text or a shipped include, to set that
parameter, because mobile cannot declare the default.

Run from SWLOR_Haks:  python tools/CheckMobileShaders.py
The install's data folder comes from --game-data, the NWN_GAME_DATA environment
variable, or the default Steam location. glslang comes from --glslang, the
GLSLANG environment variable, or PATH (glslang or glslangValidator). Exit
status 1 means a shader fails on mobile.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GAME_DATA = Path(os.environ.get(
    "NWN_GAME_DATA", r"C:\Program Files (x86)\Steam\steamapps\common\Neverwinter Nights\data"))
ENGINE_KEYS = ("nwn_base.key", "nwn_retail.key")

# The client build the BUILD_* macros describe; the engine includes compare
# against them. Update them when the client updates.
BUILD_VERSION = 8193
BUILD_REVISION = 37

# Macros the engine fills from client settings; every combination is compiled.
CONFIG_MATRIX = {
    "SHADER_QUALITY_MODE": (0, 1, 2),
    "FRAGMENT_LIGHTING": (0, 1),
    "KEYHOLING_ENABLED": (0, 1),
    "GAMMA_CORRECTION": (0, 1),
}
FIXED_CONFIG = {
    "MAX_NUM_LIGHTS": 8,
    "MAX_NUM_BONES": 64,
    "SHADER_DEBUG_MODE": 0,
    "NO_DISCARD": 0,
    "POSTPROCESSING_TYPES_ENABLED": 1,
    "BUILD_VERSION": BUILD_VERSION,
    "BUILD_REVISION": BUILD_REVISION,
}

# The desktop copies of two engine includes use spellings only desktop GLSL
# accepts. Mobile ships its own ES-valid copies, so the check uses the same
# code with the ES spelling. Each patch must still match the installed copy.
ENGINE_ES_SPELLINGS = {
    "inc_target": (("GetThrobStrength() : 0.1f)", "GetThrobStrength() : 0.1)"),),
    "inc_debug": (("fAngleDelta = 2*PI - fAngleDelta;", "fAngleDelta = 2.0*PI - fAngleDelta;"),),
}

# ES 1.00 Appendix A limits glslang checks when they are 0 in its resource
# config. The stock mobile shaders meet these, so a shipped shader must too.
APPENDIX_A_ENFORCED = (
    "whileLoops",
    "doWhileLoops",
    "generalAttributeMatrixVectorIndexing",
    "generalVaryingIndexing",
    "generalSamplerIndexing",
    "generalConstantMatrixVectorIndexing",
)
# The stock shaders every mobile player runs break these, so mobile drivers
# accept them: inc_lighting loops "for (int i = 0; i < numLights; i++)" and
# indexes the light uniform arrays with i, base_shaders fs_pltgen indexes
# PLTscheme[int(...)] (the tint shaders do the same), and the stock fsfbpostpr
# indexes a local array with a variable. TestCheckMobileShaders fails once the
# installed engine includes stop breaking them, so they can be enforced then.
APPENDIX_A_ENGINE_BREAKS = ("nonInductiveForLoops", "generalUniformIndexing", "generalVariableIndexing")

DERIVATIVES = "GL_OES_standard_derivatives"
NO_DERIVATIVES = "SWLOR_DRIVER_WITHOUT_OES_STANDARD_DERIVATIVES"

PRELUDE_NOTES = (
    "Emulated mobile prelude: #version 100, precision mediump float (fragment), #define MOBILE,",
    "the client macros below, then the shader with includes inlined. Where it may differ from the",
    "real mobile prelude, which a desktop install does not contain:",
    "- highp/mediump/lowp are defined away after the default precision, as on desktop, because the",
    "  desktop engine includes misplace them (inc_uniforms: 'uniform vec3 highp bboxMin'); mobile",
    "  ships its own includes, so explicit precision qualifiers are not checked.",
    "- Engine includes are the local desktop install's copies with two ES spelling patches",
    "  (ENGINE_ES_SPELLINGS); mobile ships its own copies of them.",
    "- MAX_NUM_LIGHTS, MAX_NUM_BONES, SHADER_DEBUG_MODE, NO_DISCARD, POSTPROCESSING_TYPES_ENABLED and",
    "  BUILD_* take desktop values; any mobile-only define is unknown and absent.",
    "- Appendix A: nonInductiveForLoops, generalUniformIndexing and generalVariableIndexing are not",
    "  enforced, because the stock mobile shaders break them.",
)

INCLUDE = re.compile(r'^[ \t]*#include[ \t]+"([^"]{1,16})"[^\n]*$', re.MULTILINE)
MAIN = re.compile(r"\bvoid\s+main\s*\(")
UNIFORM_DEFAULT = re.compile(r"^[ \t]*uniform\s+(\w+)\s+(\w+)\s*=\s*([^;]+);", re.MULTILINE)
SHADER_RESOURCE_TYPE = 2069


@dataclass(frozen=True)
class Failure:
    shader: str
    config: str
    log: str


def hak_dirs(root: Path = ROOT) -> list[Path]:
    """Every HAK source folder, in hakbuilder.json order."""
    config = json.loads((root / "hakbuilder.json").read_text(encoding="utf-8"))
    return [root / entry["Path"].strip("./\\") for entry in config["HakList"]]


def shipped_shaders(root: Path = ROOT) -> dict[str, Path]:
    """Shader resources the HAKs ship; the first HAK listing a name wins."""
    shaders: dict[str, Path] = {}
    for directory in hak_dirs(root):
        if directory.is_dir():
            for path in sorted(directory.glob("*.shd"), key=lambda item: item.name.lower()):
                shaders.setdefault(path.stem.lower(), path)
    return shaders


def strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", lambda match: "\n" * match.group().count("\n"), text, flags=re.S)
    return re.sub(r"//[^\n]*", "", text)


def read(path: Path) -> str:
    return path.read_bytes().decode("latin-1").replace("\r\n", "\n")


def stage(name: str, text: str) -> str | None:
    """'frag' or 'vert', or None for a file that is not a compiled shader."""
    code = strip_comments(text)
    if not MAIN.search(code):
        return None
    if name.startswith("vs") or re.search(r"#define\s+SHADER_TYPE\s+1\b", code):
        return "vert"
    return "frag"


def resolve(name: str, shaders: dict[str, Path], engine: dict[str, str]) -> str:
    name = name.lower()
    if name in shaders:
        return read(shaders[name])
    if name not in engine:
        raise FileNotFoundError(f'#include "{name}" is neither a shipped shader nor an engine include')
    text = engine[name]
    for desktop, mobile in ENGINE_ES_SPELLINGS.get(name, ()):
        if desktop not in text:
            raise ValueError(f"{name}.shd no longer contains {desktop!r}; update ENGINE_ES_SPELLINGS")
        text = text.replace(desktop, mobile)
    return text


def expand(text: str, shaders: dict[str, Path], engine: dict[str, str], depth: int = 0) -> str:
    """Inline #include lines textually, as the engine's include rewriter does."""
    if depth > 32:
        raise RecursionError("#include nesting deeper than 32 levels")
    return INCLUDE.sub(lambda match: expand(resolve(match.group(1), shaders, engine), shaders,
                                            engine, depth + 1), text)


def included_names(shaders: dict[str, Path]) -> set[str]:
    return {name.lower() for path in shaders.values() for name in INCLUDE.findall(strip_comments(read(path)))}


BUILD_CONDITION = re.compile(r"^[\sBUILD_VERSIONREVISION0-9<>=!&|()]+$")


def build_condition(expression: str) -> bool | None:
    """Value of an #if made only of BUILD_VERSION/BUILD_REVISION comparisons, else None."""
    expression = expression.strip()
    if "BUILD_" not in expression or not BUILD_CONDITION.match(expression):
        return None
    code = (expression.replace("&&", " and ").replace("||", " or ")
            .replace("BUILD_VERSION", str(BUILD_VERSION)).replace("BUILD_REVISION", str(BUILD_REVISION)))
    try:
        return bool(eval(code, {"__builtins__": {}}))
    except Exception:
        return None


def unreachable_includes(text: str) -> dict[str, str]:
    """Includes in text that sit only in #if/#else branches the checked build skips, with the condition."""
    stack: list[tuple[bool | None, str, bool]] = []  # (condition value, condition text, in #else)
    reached: dict[str, bool] = {}
    reasons: dict[str, str] = {}
    for line in strip_comments(text).split("\n"):
        stripped = line.strip()
        directive = re.match(r"#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)", stripped)
        if directive:
            kind, rest = directive.groups()
            if kind == "if":
                stack.append((build_condition(rest), rest.strip(), False))
            elif kind in ("ifdef", "ifndef"):
                stack.append((None, rest.strip(), False))
            elif kind == "elif" and stack:
                # Chains are not evaluated: everything after an #elif counts as reachable.
                stack[-1] = (None, rest.strip(), False)
            elif kind == "else" and stack:
                value, condition, _ = stack[-1]
                stack[-1] = (value, condition, True)
            elif kind == "endif" and stack:
                stack.pop()
            continue
        include = INCLUDE.match(line)
        if not include:
            continue
        name = include.group(1).lower()
        live = True
        for value, condition, in_else in stack:
            if value is not None and value == in_else:
                live = False
                reasons[name] = ("#else of " if in_else else "") + condition
        reached[name] = reached.get(name, False) or live
    return {name: reasons[name] for name, live in reached.items() if not live}


def with_dependents(shaders: dict[str, Path], names: set[str]) -> set[str]:
    """The named shaders plus every shipped shader that includes one of them, directly or not."""
    includes = {name: {item.lower() for item in INCLUDE.findall(strip_comments(read(path)))}
                for name, path in shaders.items()}
    result = set(names)
    while True:
        added = {name for name, used in includes.items() if name not in result and used & result}
        if not added:
            return result
        result |= added


def header(kind: str, config: dict[str, int]) -> str:
    # Fragment shaders need a default float precision in ES 1.00. The engine
    # includes then write qualifiers in orders only valid once they are erased
    # (inc_uniforms: "uniform vec3 highp bboxMin;"), the same way the desktop
    # header erases them, so the qualifiers are defined away after the default.
    lines = ["#version 100"]
    if kind == "frag":
        lines.append("precision mediump float;")
    lines += ["#define highp", "#define mediump", "#define lowp", "#define MOBILE"]
    lines += [f"#define {key} {value}" for key, value in config.items()]
    return "\n".join(lines) + "\n"


def configurations() -> list[dict[str, int]]:
    keys = list(CONFIG_MATRIX)
    result = []
    for values in itertools.product(*(CONFIG_MATRIX[key] for key in keys)):
        config = dict(zip(keys, values))
        config.update(FIXED_CONFIG)
        result.append(config)
    return result


def describe(config: dict[str, int]) -> str:
    return " ".join(f"{key}={config[key]}" for key in CONFIG_MATRIX)


def without_derivatives(body: str) -> str:
    """The shader as a driver without GL_OES_standard_derivatives builds it."""
    result = []
    for line in body.split("\n"):
        stripped = line.lstrip()
        if stripped.startswith("#extension") and DERIVATIVES in stripped:
            result.append("")
        elif stripped.startswith(("#if", "#elif")):
            result.append(line.replace(DERIVATIVES, NO_DERIVATIVES))
        else:
            result.append(line)
    return "\n".join(result)


def limits_config(glslang: str, work: Path) -> Path:
    """glslang's default resource config with the enforced Appendix A limits on."""
    text = subprocess.run([glslang, "-c"], capture_output=True, text=True, check=True).stdout
    for limit in APPENDIX_A_ENFORCED:
        line = re.compile(rf"^{limit} 1$", re.MULTILINE)
        if not line.search(text):
            raise ValueError(f"glslang -c has no '{limit} 1' line; update APPENDIX_A_ENFORCED")
        text = line.sub(f"{limit} 0", text)
    path = work / "mobile_limits.conf"
    path.write_text(text, encoding="ascii")
    return path


def find_glslang(explicit: str | None) -> str:
    for candidate in (explicit, os.environ.get("GLSLANG"), shutil.which("glslang"),
                      shutil.which("glslangValidator")):
        if candidate and Path(candidate).is_file():
            return candidate
    raise SystemExit(
        "glslang not found. Install Khronos glslang (https://github.com/KhronosGroup/glslang/releases, "
        "or 'apt install glslang-tools') and put it on PATH, or pass --glslang or set GLSLANG.")


def compile_source(glslang: str, kind: str, source: str, work: Path,
                   limits: Path | None = None) -> tuple[bool, str]:
    path = work / f"shader.{kind}"
    path.write_bytes(source.encode("latin-1"))
    command = [glslang] + ([str(limits)] if limits else []) + [str(path)]
    result = subprocess.run(command, capture_output=True, text=True)
    log = (result.stdout + result.stderr).replace(str(path), "shader").strip()
    return result.returncode == 0, log


def material_defaults(shaders: dict[str, Path]) -> dict[str, dict[str, str]]:
    """Per shader, the uniforms with a nonzero desktop-only default, shipped includes included."""
    own: dict[str, dict[str, str]] = {}
    for name, path in shaders.items():
        for _, uniform, value in UNIFORM_DEFAULT.findall(strip_comments(read(path))):
            try:
                zero = float(value.strip().rstrip("fF")) == 0.0
            except ValueError:
                zero = False
            if not zero:
                own.setdefault(name, {})[uniform] = value.strip()
    result: dict[str, dict[str, str]] = {}
    for name in shaders:
        # Every shader that includes one with defaults, directly or not, inherits them.
        for source in own:
            if name in with_dependents(shaders, {source}):
                result.setdefault(name, {}).update(own[source])
    return result


def check_materials(root: Path, shaders: dict[str, Path], out=sys.stdout) -> list[str]:
    """Materials that leave a desktop-only uniform default unset (0.0 on mobile)."""
    defaults = material_defaults(shaders)
    problems = []
    for directory in hak_dirs(root):
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob("*.mtr")):
            text = path.read_bytes().decode("latin-1")
            match = re.search(r"^\s*customshaderFS\s+(\S+)", text, re.MULTILINE | re.IGNORECASE)
            if not match or match.group(1).lower() not in defaults:
                continue
            shader = match.group(1).lower()
            parameters = {item.lower() for item in
                          re.findall(r"^\s*parameter\s+\w+\s+(\w+)", text, re.MULTILINE | re.IGNORECASE)}
            missing = [uniform for uniform in defaults[shader] if uniform.lower() not in parameters]
            if missing:
                problems.append(f"{path.relative_to(root).as_posix()} ({shader}): {', '.join(missing)}")
    for problem in problems:
        print(f"FAIL  material leaves a desktop-only default unset: {problem}", file=out)
    return problems


def check(root: Path = ROOT, engine: dict[str, str] | None = None, glslang: str | None = None,
          only: list[str] | None = None, out=sys.stdout) -> list[Failure]:
    if engine is None:
        engine = load_engine_includes(DEFAULT_GAME_DATA)
    compiler = find_glslang(glslang)
    shaders = shipped_shaders(root)
    unreachable: dict[str, str] = {}
    included_by: dict[str, int] = {}
    for path in shaders.values():
        text = read(path)
        for name in {item.lower() for item in INCLUDE.findall(strip_comments(text))}:
            included_by[name] = included_by.get(name, 0) + 1
        for name, condition in unreachable_includes(text).items():
            unreachable.setdefault(name, []).append(condition)
    # Skipped only when no includer reaches it under the checked build.
    unreachable = {name: conditions[0] for name, conditions in unreachable.items()
                   if len(conditions) == included_by.get(name)}
    wanted = None
    if only:
        # An include is checked through the shaders that use it.
        wanted = {item.lower().removesuffix(".shd") for item in only}
        unknown = sorted(wanted - set(shaders))
        if unknown:
            raise SystemExit(f"No shipped shader named {', '.join(unknown)}")
        wanted = with_dependents(shaders, wanted)
    failures: list[Failure] = []
    configs = configurations()
    for line in PRELUDE_NOTES:
        print(line, file=out)
    print(file=out)
    with tempfile.TemporaryDirectory() as temporary:
        work = Path(temporary)
        limits = limits_config(compiler, work)
        for name, path in shaders.items():
            if wanted is not None and name not in wanted:
                continue
            label = path.relative_to(root).as_posix()
            if name in unreachable:
                print(f"skip  {label}: only included under #if {unreachable[name]}; the checked client is "
                      f"{BUILD_VERSION}.{BUILD_REVISION}", file=out)
                continue
            body = expand(read(path), shaders, engine)
            kind = stage(name, body)
            if kind is None:
                print(f"skip  {label}: no main(), checked through the shaders that include it", file=out)
                continue
            variants = [("", body)]
            if DERIVATIVES in strip_comments(body):
                variants.append((f" {DERIVATIVES}=absent", without_derivatives(body)))
            logs: dict[str, str] = {}
            failed = total = 0
            for suffix, text in variants:
                for config in configs:
                    total += 1
                    ok, log = compile_source(compiler, kind, header(kind, config) + text, work, limits)
                    if not ok:
                        failed += 1
                        logs.setdefault(log, describe(config) + suffix)
                        failures.append(Failure(label, describe(config) + suffix, log))
            if failed:
                print(f"FAIL  {label} ({kind}): {failed}/{total} configurations", file=out)
                for log, config in logs.items():
                    print(f"  {config}", file=out)
                    for line in log.splitlines():
                        if "ERROR" in line:
                            print(f"    {line}", file=out)
            else:
                print(f"ok    {label} ({kind}): {total} configurations", file=out)
    return failures


def load_engine_includes(game_data: Path) -> dict[str, str]:
    """The installed client's shader includes, later keys overriding earlier ones."""
    if not all((game_data / key_name).is_file() for key_name in ENGINE_KEYS):
        raise FileNotFoundError(f"No NWN:EE install at {game_data} (needs {' and '.join(ENGINE_KEYS)})")
    resources: dict[str, bytes] = {}
    for key_name in ENGINE_KEYS:
        resources.update(read_key_shaders(game_data, key_name))
    includes = {name: content.decode("latin-1").replace("\r\n", "\n")
                for name, content in resources.items() if name.startswith("inc_")}
    if not includes:
        raise FileNotFoundError(f"No shader includes in the keys under {game_data}")
    return includes


def read_key_shaders(data: Path, key_name: str) -> dict[str, bytes]:
    key = (data / key_name).read_bytes()
    bif_count, key_count, file_table, key_table = struct.unpack_from("<4I", key, 8)
    bifs = []
    for index in range(bif_count):
        _, name_offset, name_size, _ = struct.unpack_from("<IIHH", key, file_table + index * 12)
        bifs.append(key[name_offset:name_offset + name_size].rstrip(b"\0").decode().replace("\\", "/"))
    wanted: dict[tuple[int, int], str] = {}
    for index in range(key_count):
        resref, restype, resid = struct.unpack_from("<16sHI", key, key_table + index * 22)
        if restype == SHADER_RESOURCE_TYPE:
            wanted[(resid >> 20, resid & 0xFFFFF)] = resref.rstrip(b"\0").decode().lower()
    result: dict[str, bytes] = {}
    for bif_index in sorted({bif for bif, _ in wanted}):
        bif = (data / Path(bifs[bif_index]).name).read_bytes()
        count, _, table = struct.unpack_from("<III", bif, 8)
        for entry in range(count):
            resid, offset, size, restype = struct.unpack_from("<IIII", bif, table + entry * 16)
            name = wanted.get((bif_index, resid & 0xFFFFF))
            if name and restype == SHADER_RESOURCE_TYPE:
                result[name] = bif[offset:offset + size]
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--glslang", help="path to glslang or glslangValidator")
    parser.add_argument("--shader", action="append", help="check only this shader (repeatable)")
    parser.add_argument("--game-data", type=Path, default=DEFAULT_GAME_DATA,
                        help="the NWN:EE install's data folder (default: NWN_GAME_DATA or the Steam location)")
    parser.add_argument("--require-install", action="store_true",
                        help="fail instead of skipping when no install is found (BuildHaks.cmd)")
    args = parser.parse_args(argv)
    materials = check_materials(ROOT, shipped_shaders(ROOT))
    try:
        engine = load_engine_includes(args.game_data)
    except FileNotFoundError as error:
        verdict = "FAILED" if args.require_install else "SKIPPED"
        print(f"{verdict}: shaders not compiled for mobile. {error}. Set NWN_GAME_DATA or pass --game-data "
              "to the install's data folder; the engine includes are read from it.")
        return 1 if materials or args.require_install else 0
    failures = check(engine=engine, glslang=args.glslang, only=args.shader)
    if failures or materials:
        shaders = sorted({failure.shader for failure in failures})
        if shaders:
            print(f"\n{len(shaders)} shader(s) fail to compile as GLSL ES 1.00 on mobile: {', '.join(shaders)}")
        if materials:
            print(f"{len(materials)} material(s) rely on a uniform default mobile cannot declare.")
        print("Mobile players see a grey or missing 3D view. Keep desktop-only GLSL behind #ifndef MOBILE "
              "or rewrite it with ES 1.00 code (SWLOR_NWN Readmes/TintMapRendering.md, Mobile shaders).")
        return 1
    print("\nEvery shipped shader compiles as GLSL ES 1.00 with MOBILE defined.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
