#!/usr/bin/env python3
"""Compile production tint shader pairs and exercise material setup on Windows.

First compiles and links the actual VS/FS pairs used by generated MTRs, with
the complete installed engine includes and GLSL preamble from nwmain.exe.
There are no replacement uniforms, samplers, or functions in this check.
All quality modes and lighting/gamma/keyhole/discard configurations are tested.

The SEPARATE numeric regression uses an inc_standard adapter to expose cached
material values. It is not a substitute for compiling the production shaders.
Both checks use a hidden, temporary WGL context; no game process, visible
window, or third-party Python module is used.

Run: python tools/TestTintShaderMaterials.py --game-data ".../Neverwinter Nights/data"
"""

from __future__ import annotations

import argparse
import ctypes as ct
from ctypes import wintypes as wt
from itertools import product
import math
from pathlib import Path
import re
import struct
from TintRgbShading import custom_rgb_shades


def client_parameter(value: float) -> float:
    """A script-set material parameter as the client uploads it.

    The client prints the four values with "%f %f %f %f" and parses that text again
    (CNWCAnimBase::SetMaterialShaderParamList), so only six decimals survive.
    """
    return float(f"{value:f}")


def encode_custom_rgb(rgb) -> float:
    """TintMapShaderColor.Encode: the packed 24-bit color plus one, a whole number."""
    return float(((rgb[0] << 16) | (rgb[1] << 8) | rgb[2]) + 1)


class PixelFormat(ct.Structure):
    _fields_ = [("size", wt.WORD), ("version", wt.WORD), ("flags", wt.DWORD)] + [
        (name, ct.c_ubyte) for name in (
            "pixel_type", "color_bits", "red_bits", "red_shift", "green_bits",
            "green_shift", "blue_bits", "blue_shift", "alpha_bits", "alpha_shift",
            "accum_bits", "accum_red_bits", "accum_green_bits", "accum_blue_bits",
            "accum_alpha_bits", "depth_bits", "stencil_bits", "aux_buffers",
            "layer_type", "reserved",
        )
    ] + [(name, wt.DWORD) for name in ("layer_mask", "visible_mask", "damage_mask")]


class OpenGL:
    def __init__(self):
        self.user = ct.WinDLL("user32")
        self.gdi = ct.WinDLL("gdi32")
        self.gl = ct.WinDLL("opengl32")
        self.user.CreateWindowExW.restype = wt.HWND
        self.user.CreateWindowExW.argtypes = [wt.DWORD, wt.LPCWSTR, wt.LPCWSTR, wt.DWORD,
            ct.c_int, ct.c_int, ct.c_int, ct.c_int, wt.HWND, wt.HMENU, wt.HINSTANCE, ct.c_void_p]
        self.user.GetDC.restype = wt.HDC
        self.user.GetDC.argtypes = [wt.HWND]
        self.user.ReleaseDC.argtypes = [wt.HWND, wt.HDC]
        self.user.DestroyWindow.argtypes = [wt.HWND]
        self.gdi.ChoosePixelFormat.argtypes = [wt.HDC, ct.POINTER(PixelFormat)]
        self.gdi.SetPixelFormat.argtypes = [wt.HDC, ct.c_int, ct.POINTER(PixelFormat)]
        self.gl.wglCreateContext.restype = wt.HANDLE
        self.gl.wglCreateContext.argtypes = [wt.HDC]
        self.gl.wglMakeCurrent.argtypes = [wt.HDC, wt.HANDLE]
        self.gl.wglDeleteContext.argtypes = [wt.HANDLE]
        self.gl.wglGetProcAddress.restype = ct.c_void_p
        self.gl.wglGetProcAddress.argtypes = [ct.c_char_p]
        self.window = self.user.CreateWindowExW(0, "STATIC", "Tint material test", 0,
            0, 0, 8, 8, None, None, None, None)
        if not self.window:
            raise RuntimeError("Cannot create hidden OpenGL test window")
        self.dc = self.user.GetDC(self.window)
        self.context = None
        try:
            pixel = PixelFormat()
            pixel.size, pixel.version = ct.sizeof(pixel), 1
            pixel.flags, pixel.color_bits, pixel.alpha_bits = 4 | 32, 24, 8
            selected = self.gdi.ChoosePixelFormat(self.dc, ct.byref(pixel))
            if not selected or not self.gdi.SetPixelFormat(self.dc, selected, ct.byref(pixel)):
                raise RuntimeError("Cannot select OpenGL pixel format")
            self.context = self.gl.wglCreateContext(self.dc)
            if not self.context or not self.gl.wglMakeCurrent(self.dc, self.context):
                raise RuntimeError("Cannot activate OpenGL context")
        except Exception:
            self.close()
            raise

    def function(self, name, result, *arguments):
        address = self.gl.wglGetProcAddress(name.encode())
        if address not in (None, 0, 1, 2, 3, ct.c_void_p(-1).value):
            return ct.WINFUNCTYPE(result, *arguments)(address)
        function = getattr(self.gl, name)
        function.restype, function.argtypes = result, arguments
        return function

    def close(self):
        self.gl.wglMakeCurrent(None, None)
        if self.context:
            self.gl.wglDeleteContext(self.context)
        self.user.ReleaseDC(self.window, self.dc)
        self.user.DestroyWindow(self.window)


def stock_material(game_data: Path) -> str:
    data = (game_data / "base_shaders.bif").read_bytes()
    if data[:8] != b"BIFFV1  ":
        raise ValueError("Unsupported base_shaders.bif format")
    count, _, table = struct.unpack_from("<III", data, 8)
    for index in range(count):
        _, start, size, _ = struct.unpack_from("<IIII", data, table + index * 16)
        source = data[start:start + size].decode("utf-8")
        if "void SetupSpecularity(vec3 Albedo)" in source:
            return source.replace('#include "inc_common"', "")
    raise ValueError("Installed base_shaders.bif has no SetupSpecularity shader")


class EngineShaders:
    """Resolve exact shader resrefs through the installed KEY/BIF index."""

    def __init__(self, game_data: Path, shader_root: Path, client: Path):
        self.game_data = game_data
        self.shader_root = shader_root
        self.resources = {}
        self.archives = {}
        key = (game_data / "nwn_base.key").read_bytes()
        if key[:8] != b"KEY V1  ":
            raise ValueError("Unsupported nwn_base.key format")
        _, count, bif_table, resource_table = struct.unpack_from("<IIII", key, 8)
        for index in range(count):
            name, kind, resource_id = struct.unpack_from("<16sHI", key, resource_table + index * 22)
            if kind != 2069:
                continue
            _, name_start, name_size, _ = struct.unpack_from("<IIHH", key, bif_table + (resource_id >> 20) * 12)
            filename = key[name_start:name_start + name_size].rstrip(b"\0").decode().replace("\\", "/")
            self.resources[name.rstrip(b"\0").decode().lower()] = (
                game_data.parent / filename, resource_id & 0xFFFFF)
        strings = client.read_bytes().split(b"\0")
        templates = [value.decode("ascii") for value in strings
            if value.startswith(b"#version 330 core\n") and b"SHADER_QUALITY_MODE" in value]
        outputs = [value.decode("ascii") for value in strings
            if value.startswith(b"#define gl_FragColor ") and b"out vec4" in value]
        if len(templates) != 1 or len(outputs) != 1:
            raise ValueError("Cannot identify the installed client's GLSL preamble/output declaration")
        self.preamble_template = templates[0]
        self.fragment_output = outputs[0]

    def read(self, name: str) -> str:
        local = self.shader_root / f"{name}.shd"
        if local.exists():
            return local.read_text(encoding="utf-8")
        if name not in self.resources:
            raise ValueError(f"Unresolved engine shader include: {name}")
        path, index = self.resources[name]
        if path not in self.archives:
            self.archives[path] = path.read_bytes()
        archive = self.archives[path]
        if archive[:8] != b"BIFFV1  ":
            raise ValueError(f"Unsupported BIF format: {path}")
        count, _, table = struct.unpack_from("<III", archive, 8)
        if index >= count:
            raise ValueError(f"Invalid KEY shader index {index} for {path}")
        _, start, size, kind = struct.unpack_from("<IIII", archive, table + index * 16)
        if kind != 2069:
            raise ValueError(f"KEY/BIF shader type mismatch: {name}")
        return archive[start:start + size].decode("utf-8")

    def expand(self, name: str, override: str | None = None, stack=()) -> str:
        if name in stack:
            raise ValueError(f"Circular shader include: {' -> '.join((*stack, name))}")
        source = self.read(name) if override is None else override
        return re.sub(r'^\s*#include\s+"([\w]+)(?:\.shd)?"\s*$',
            lambda match: self.expand(match[1].lower(), stack=(*stack, name)),
            source, flags=re.MULTILINE)

    def source(self, name: str, fragment: bool, configuration, override=None) -> str:
        quality, lighting, gamma, keyhole, discard = configuration
        # The scalar controls and compatibility declarations follow the exact
        # format embedded in this installation's client. Lights/bones are fixed
        # array capacities, not shader feature substitutes.
        preamble = self.preamble_template % (
            32, 128, gamma, lighting, quality, keyhole, 0, "0", "0", discard, 0,
            "in" if fragment else "out", self.fragment_output if fragment else "")
        return preamble + self.expand(name, override)


def material_parameters(source: str):
    parameters = []
    for line in source.splitlines():
        tokens = line.split()
        if not tokens or tokens[0].lower() != "parameter":
            continue
        if len(tokens) < 4 or tokens[1].lower() not in ("float", "int"):
            raise AssertionError(f"Invalid material parameter: {line}")
        kind, name = tokens[1].lower(), tokens[2]
        convert = float if kind == "float" else int
        parameters.append((kind, name, tuple(convert(value) for value in tokens[3:])))
    return parameters


def production_pairs(material_root: Path, names=None):
    pairs = set()
    parameters = {}
    count = 0
    paths = [material_root / f"{name}.mtr" for name in names] if names else material_root.glob("*.mtr")
    for path in paths:
        source = path.read_text(encoding="utf-8")
        vertex = re.search(r"^customshaderVS\s+(\S+)", source, re.MULTILINE | re.IGNORECASE)
        fragment = re.search(r"^customshaderFS\s+(\S+)", source, re.MULTILINE | re.IGNORECASE)
        if not vertex or not fragment:
            raise ValueError(f"Generated tint material has no explicit shader pair: {path}")
        pair = vertex[1].lower(), fragment[1].lower()
        pairs.add(pair)
        parameters.setdefault(pair, set()).update(material_parameters(source))
        count += 1
    if not pairs:
        raise ValueError(f"No generated material shader pairs in {material_root}")
    return sorted(pairs), count, parameters


def linked_material_parameters(test, program, parameters, source=None):
    count, maximum = ct.c_int(), ct.c_int()
    test.program_value(program, 0x8B86, ct.byref(count))  # GL_ACTIVE_UNIFORMS
    test.program_value(program, 0x8B87, ct.byref(maximum))
    uniforms = {}
    for index in range(count.value):
        name = ct.create_string_buffer(maximum.value)
        size, kind = ct.c_int(), ct.c_uint()
        test.active_uniform(program, index, len(name), None, ct.byref(size), ct.byref(kind), name)
        uniforms[name.value.decode()] = kind.value, size.value
    for kind, name, components in sorted({(kind, name, len(values)) for kind, name, values in parameters}):
        expected = {("float", 1): 0x1406, ("float", 4): 0x8B52, ("int", 1): 0x1404}.get((kind, components))
        if name not in uniforms or test.location(program, name.encode()) < 0:
            # Lighting-quality macros can optimize out a declared shared-profile
            # option. Still reject unknown names and scalar/vector mismatches.
            if source is not None:
                declaration = re.search(r"\buniform\s+(float|int|vec4)\s+" + re.escape(name) + r"\s*(?=[;=])", source)
                declared = {"float": 0x1406, "vec4": 0x8B52, "int": 0x1404}.get(declaration[1]) if declaration else None
                if expected is not None and declared == expected:
                    continue
            raise AssertionError(f"MTR parameter does not resolve to an active shader uniform: {name}")
        # The installed client dispatches one float to glUniform1f and four to
        # glUniform4fv; scalar GLSL uniforms reject the latter with 0x502.
        actual, array_size = uniforms[name]
        if expected is None or actual != expected or array_size != 1:
            raise AssertionError(f"MTR parameter {name}: {kind} with {components} values does not match "
                f"GLSL type {actual:#x}, array size {array_size}")


def upload_material_parameters(test, program, parameters, native_overrides=None, check_errors=True):
    """Use MTR component counts, including the client's native Vec4 text path."""
    test.use(program)
    native_overrides = native_overrides or {}
    for kind, name, defaults in parameters:
        values = defaults
        if name.lower() in native_overrides:
            native = native_overrides[name.lower()]
            # Native float overrides arrive as four %f tokens. A scalar MTR
            # explicitly keeps only the first token before reparsing its value.
            values = tuple(float(f"{value:.6f}") for value in native[:len(defaults)])
        location = test.location(program, name.encode())
        if kind == "int":
            test.integer(location, int(values[0]))
        elif len(values) == 1:
            test.scalar(location, values[0])
        else:
            test.vector_array(location, 1, (ct.c_float * 4)(*values))
        if check_errors:
            error = test.error()
            if error:
                raise AssertionError(f"MTR upload {name}, {len(values)} components: OpenGL error {error:#x}")


def check_optimized_parameter_controls(test):
    source = '#version 120\nuniform float dormantOption; void main(){gl_FragColor=vec4(1.0);}'
    program = test.program(source)
    try:
        linked_material_parameters(test, program, [('float', 'dormantOption', (0.0,))], source)
        for parameter in [('float', 'dormantOption', (0.0, 0.0, 0.0, 0.0)),
                          ('float', 'misspelledOption', (0.0,))]:
            try:
                linked_material_parameters(test, program, [parameter], source)
            except AssertionError:
                continue
            raise AssertionError(f'Inactive parameter negative control unexpectedly passed: {parameter}')
    finally:
        test.delete_program(program)
    print('Optimized parameter controls passed: declared scalar accepted; wrong arity and unknown name rejected.', flush=True)


def native_npc_rows(npc):
    colors = {
        "female": (("rowSkin", 0, 2), ("rowHair", 176, 31), ("rowCloth1", 704, 174),
            ("rowCloth2", 704, 3), ("rowLeath1", 880, 3), ("rowLeath2", 880, 174),
            ("rowMetal1", 352, 0), ("rowMetal2", 528, 8), ("rowTat1", 1056, 139), ("rowTat2", 1056, 2)),
        "rodian": (("rowSkin", 0, 80), ("rowHair", 176, 20), ("rowCloth1", 704, 97),
            ("rowCloth2", 704, 98), ("rowLeath1", 880, 99), ("rowLeath2", 880, 23),
            ("rowMetal1", 352, 7), ("rowMetal2", 528, 7), ("rowTat1", 1056, 53), ("rowTat2", 1056, 68)),
        "pilot-helmet": (("rowSkin", 0, 129), ("rowHair", 176, 120), ("rowCloth1", 704, 135),
            ("rowCloth2", 704, 135), ("rowLeath1", 880, 23), ("rowLeath2", 880, 20),
            ("rowMetal1", 352, 135), ("rowMetal2", 528, 0), ("rowTat1", 1056, 159), ("rowTat2", 1056, 140)),
        "pilot-armor": (("rowSkin", 0, 129), ("rowHair", 176, 120), ("rowCloth1", 704, 132),
            ("rowCloth2", 704, 20), ("rowLeath1", 880, 20), ("rowLeath2", 880, 20),
            ("rowMetal1", 352, 133), ("rowMetal2", 528, 0), ("rowTat1", 1056, 159), ("rowTat2", 1056, 140)),
    }
    return {name.lower(): ((base + color + 0.5) / 2048, 0, 0, 0) for name, base, color in colors[npc]}


def native_npc_scheme(npc):
    values = native_npc_rows(npc)
    return [(native_base + round(values[name.lower()][0] * 2048 - atlas_base - .5)) / 1792
        for name, atlas_base, native_base in (
            ("rowSkin", 0, 0), ("rowHair", 176, 256), ("rowMetal1", 352, 512),
            ("rowMetal2", 528, 512), ("rowCloth1", 704, 1024), ("rowCloth2", 704, 1024),
            ("rowLeath1", 880, 1280), ("rowLeath2", 880, 1280),
            ("rowTat1", 1056, 1536), ("rowTat2", 1056, 1536))]


def check_native_npc_rows(test, engine, pairs, parameters):
    checks, negatives = 0, 0
    for quality in range(3):
        for vertex, fragment in pairs:
            program = test.program(engine.source(fragment, True, (quality, 0, 0, 1, 0)),
                engine.source(vertex, False, (quality, 0, 0, 1, 0)))
            try:
                # Robe controls use negative sentinels while other MTRs retain
                # positive defaults. Test one descriptor per uniform; uploading
                # two initializers before readback cannot verify both values.
                rows = list({parameter[1]: parameter for parameter in sorted(parameters[vertex, fragment])
                    if parameter[1].startswith("row")}.values())
                legacy = [(kind, name, (values[0], 0, 0, 0)) for kind, name, values in rows]
                try:
                    linked_material_parameters(test, program, legacy)
                except AssertionError:
                    pass
                else:
                    raise AssertionError("Four-component MTR/scalar GLSL negative control was accepted")
                for npc in ("female", "rodian"):
                    native = native_npc_rows(npc)
                    upload_material_parameters(test, program, rows)
                    upload_material_parameters(test, program, legacy, native, check_errors=False)
                    if test.error() != 0x502:
                        raise AssertionError("Legacy MTR upload did not reproduce GL_INVALID_OPERATION")
                    for _, name, defaults in rows:
                        value = ct.c_float()
                        test.get_uniform(program, test.location(program, name.encode()), ct.byref(value))
                        if abs(value.value - defaults[0]) > 1e-7:
                            raise AssertionError(f"Legacy MTR upload changed initializer for {name}")
                    negatives += 1
                    upload_material_parameters(test, program, rows, native)
                    for _, name, _ in rows:
                        if name.lower() not in native:
                            continue
                        value = ct.c_float()
                        test.get_uniform(program, test.location(program, name.encode()), ct.byref(value))
                        expected = float(f"{native[name.lower()][0]:.6f}")
                        if abs(value.value - expected) > 1e-7:
                            raise AssertionError(f"NPC {npc} {fragment}/{quality} {name}: GPU received "
                                f"{value.value}, expected {expected}")
                        checks += 1
            finally:
                test.delete_program(program)
    print(f"NWN material transport passed: {checks} actual NPC row uploads, {negatives} legacy vector-upload "
        "negative controls; all production shader variants and quality modes.", flush=True)


def stock_palette_pixels(game_data: Path):
    """Independent palette reference from the installed KEY/BIF resources."""
    # Native body/head/helmet/tail/wing schemes use palette bank2 (armor01)
    # for BOTH metal layers. Bank3/armor02 is not selected by those schemes.
    names = ("pal_skin01", "pal_hair01", "pal_armor01", "pal_armor01", "pal_cloth01",
        "pal_cloth01", "pal_leath01", "pal_leath01", "pal_tattoo01", "pal_tattoo01")
    found, archives = {}, {}
    for key_path in sorted(game_data.glob("*.key")):
        key = key_path.read_bytes()
        _, count, bif_table, table = struct.unpack_from("<IIII", key, 8)
        for index in range(count):
            name, kind, resource = struct.unpack_from("<16sHI", key, table + index * 22)
            name = name.rstrip(b"\0").decode().lower()
            if kind != 3 or name not in names or name in found:
                continue
            _, start, size, _ = struct.unpack_from("<IIHH", key, bif_table + (resource >> 20) * 12)
            path = game_data.parent / key[start:start + size].rstrip(b"\0").decode().replace("\\", "/")
            if path not in archives:
                archives[path] = path.read_bytes()
            archive = archives[path]
            offset = struct.unpack_from("<I", archive, 16)[0] + (resource & 0xFFFFF) * 16
            _, start, size, _ = struct.unpack_from("<IIII", archive, offset)
            image = archive[start:start + size]
            if (struct.unpack_from("<HH", image, 12), image[2], image[16], image[17]) != ((256, 176), 2, 32, 8):
                raise AssertionError(f"Unexpected installed palette layout: {name}")
            found[name] = image[18 + image[0]:]
    if set(found) != set(names):
        raise AssertionError(f"Missing installed palette references: {set(names) - set(found)}")
    return [found[name] for name in names]


def check_native_palette_fallback(test, engine, pairs, root: Path, folded_palette: Path | None = None):
    """Draw all native color IDs/layers/shades against original palette bytes.

    Native CreateBodyParts ORs the color byte into a 256-row palette block;
    Material divides that ushort by1792 and the renderer uploads PLTscheme.
    This reference uses those native integers and installed original palettes,
    independently of generated defaults, atlas layout, or shader conversion.
    """
    bases = (0, 256, 512, 512, 1024, 1024, 1280, 1280, 1536, 1536)
    rows = ("rowSkin", "rowHair", "rowMetal1", "rowMetal2", "rowCloth1", "rowCloth2",
        "rowLeath1", "rowLeath2", "rowTat1", "rowTat2")
    atlas_bases = (0, 176, 352, 528, 704, 704, 880, 880, 1056, 1056)
    palettes = stock_palette_pixels(engine.game_data)
    # The original TGAs store rows bottom-first; authored color ID0 is the top
    # row. Compare every RGBA texel, including authored environment coverage.
    expected = [tuple(value / 255 for palette in palettes for shade in range(256)
        for value in (palette[((175 - color) * 256 + shade) * 4 + 2],
            palette[((175 - color) * 256 + shade) * 4 + 1],
            palette[((175 - color) * 256 + shade) * 4],
            palette[((175 - color) * 256 + shade) * 4 + 3])) for color in range(176)]
    # Exact RGB is shaded with the row of its nearest palette swatch (shade-128
    # midtone): the row's contrast and its hue and saturation change relative
    # to the color's own chroma, with that row's environment coverage
    # (TintRgbShading.custom_rgb_shades). The swatch is the nearest of the
    # three candidates the atlas lists for the color's 32-level RGB cell. A
    # color equal to a swatch must render exactly like its palette row (checked
    # against the installed palettes below); equal midtones resolve to the
    # lowest color ID. An all-black swatch takes the layer's first row's
    # shading and coverage, so black custom colors stay matte.
    luminance = (0.2126, 0.7152, 0.0722)
    lookup_atlas = (root / "sw_item/plt_palette.tga").read_bytes()
    lookup_bases = (1536, 1664, 1792, 1792, 1920, 1920, 1920, 1920, 1920, 1920)

    def rgb_reference(colors):
        values = []
        for layer, rgb in enumerate(colors):
            offset = layer * 256 * 4
            target = [channel / 255 for channel in rgb]
            cell = sum(math.floor(channel / 255 * 31 + .5) * weight for channel, weight in zip(rgb, (1024, 32, 1)))
            texel = 18 + lookup_atlas[0] + ((lookup_bases[layer] + cell // 256) * 256 + cell % 256) * 4
            best, best_distance = 0, None
            for color in (lookup_atlas[texel + 2], lookup_atlas[texel + 1], lookup_atlas[texel]):
                midpoint = expected[color][offset + 128 * 4:offset + 128 * 4 + 3]
                distance = sum((a - b) ** 2 for a, b in zip(midpoint, target))
                if best_distance is None or distance < best_distance:
                    best, best_distance = color, distance
            def shades(palette_row):
                return [palette_row[offset + shade * 4:offset + shade * 4 + 4] for shade in range(256)]
            for shade in custom_rgb_shades(rgb, shades(expected[best]), shades(expected[0])):
                values.extend(shade)
        return tuple(values)

    def swatch_rgb(layer, color):
        offset = layer * 256 * 4 + 128 * 4
        return tuple(round(value * 255) for value in expected[color][offset:offset + 3])

    rgb_expected = {}
    for rgb in ((205, 228, 197), (0, 0, 0), (255, 255, 255), (128, 0, 0), (100, 60, 30), (150, 150, 170),
                (46, 40, 32),
                (15, 0, 0), (10, 10, 10), (2, 2, 2), (20, 20, 24), (44, 44, 48),
                # The client's six-decimal parameter text turned these blue (21,11,1 arrived
                # as 21,10,254) or blueless under the former fractional encoding.
                (21, 11, 1), (0, 4, 0), (200, 100, 254)):
        rgb_expected[f"RGB{rgb}"] = ([rgb] * 10, rgb_reference([rgb] * 10))
    # Near-black colors whose nearest swatch is the all-black row must not collapse to black.
    for rgb in ((15, 0, 0), (10, 10, 10)):
        hair = rgb_expected[f"RGB{rgb}"][1][256 * 4:2 * 256 * 4]
        if not any(value > 0 for index, value in enumerate(hair) if index % 4 != 3):
            raise AssertionError(f"Hair RGB{rgb} renders as pure black")
    # Every swatch as exact RGB must draw its own palette row, all shades and RGBA,
    # except the textured rows: the rust row 175 and the metal effect rows 48-55.
    # Custom colors never take their texture or foreign hue (TestPaletteSwatchLookup),
    # so their midtone takes the lowest smooth row with the same midtone, or the next
    # nearest smooth row.
    textured = [{175} | (set(range(48, 56)) if layer in (2, 3) else set()) for layer in range(10)]
    for color in range(176):
        colors = [swatch_rgb(layer, color) for layer in range(10)]
        targets = rgb_reference(colors)
        for layer in range(10):
            offset = layer * 256 * 4
            first = next((index for index in range(176)
                if swatch_rgb(layer, index) == colors[layer] and index not in textured[layer]), None)
            if first is None:
                if targets[offset:offset + 1024] == tuple(expected[color][offset:offset + 1024]):
                    raise AssertionError(f"Textured swatch {color} layer {layer} as RGB still draws its own row")
                continue
            if sum(a * w for a, w in zip(colors[layer], luminance)) / 255 < 2 / 255:
                continue  # black rows and skin row 31 take the first row (TestPaletteSwatchLookup)
            reference = expected[first][offset:offset + 1024]
            if any(abs(a - b) > 1e-6 for a, b in zip(targets[offset:offset + 1024], reference)):
                raise AssertionError(f"Swatch {color} layer {layer} as RGB differs from palette row {first}")
        rgb_expected[f"swatch{color}"] = (colors, targets)
    descriptors = material_parameters((root / "sw_tint_mtr/pfh0_robe187.mtr").read_text())
    if folded_palette is not None:
        descriptors.append(('float', 'paletteFolded', (1,)))
    defaults = {name: values for _, name, values in descriptors}
    if defaults.get("useNativePalette") != (1,) or any(defaults.get(name) != (-1,) for name in rows):
        raise AssertionError("Reported robe MTR must opt into native palette with ten negative row sentinels")
    gl = test.gl
    attribute = gl.function("glGetAttribLocation", ct.c_int, ct.c_uint, ct.c_char_p)
    pointer = gl.function("glVertexAttribPointer", None, ct.c_uint, ct.c_int, ct.c_uint, ct.c_ubyte, ct.c_int, ct.c_void_p)
    enable = gl.function("glEnableVertexAttribArray", None, ct.c_uint)
    disable = gl.function("glDisableVertexAttribArray", None, ct.c_uint)
    matrix = gl.function("glUniformMatrix4fv", None, ct.c_int, ct.c_int, ct.c_ubyte, ct.c_void_p)
    draw = gl.function("glDrawArrays", None, ct.c_uint, ct.c_int, ct.c_int)
    viewport = gl.function("glViewport", None, ct.c_int, ct.c_int, ct.c_int, ct.c_int)
    positions = (ct.c_float * 12)(-1, -1, -.5, 1, 3, -1, -.5, 1, -1, 3, -.5, 1)
    coordinates = (ct.c_float * 6)(0, 0, 2, 0, 0, 2)
    identity = (ct.c_float * 16)(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1)
    # All256 shade bytes in X; each Y row is one categorical PLT layer.
    mask = (ct.c_float * (256 * 10 * 2))(*(value for layer in range(10) for shade in range(256)
        for value in (shade / 255, (layer + .5) / 10)))
    atlas = (root / "sw_item/plt_palette.tga").read_bytes()
    pixels = ct.create_string_buffer(atlas[18:])
    palette_width, palette_height = 256, 2048
    if folded_palette is not None:
        from PIL import Image
        image = Image.open(folded_palette).convert('RGBA')
        palette_width, palette_height = image.size
        if folded_palette.suffix.lower() == '.tga':
            image = image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        pixels = ct.create_string_buffer(image.tobytes('raw', 'BGRA'))
    output = (ct.c_float * (256 * 10 * 4))()
    checks = 0
    rgb_checks = 0
    neutral_skin_checks = 0
    try:
        viewport(0, 0, 256, 10)
        test.active_texture(0x84C0)
        test.bind_texture(0x0DE1, 100)
        test.texture_image(0x0DE1, 0, 0x8814, 256, 10, 0, 0x1908, 0x1406, None)
        for quality, (vertex, fragment) in product(range(3), pairs):
            # Keep production row, category, shade, and atlas sampling. Only
            # expose palette RGBA before lighting so byte parity is measurable.
            source = engine.read(fragment)
            if fragment.startswith('fs_head_'):
                source = source.replace('#include "inc_hd_tint"', engine.read('inc_hd_tint'))
            source, count = re.subn(r"gl_FragColor\s*=\s*vec4\(FragmentColor\.rgb,\s*outputAlpha\);",
                "gl_FragColor = paletteColor;", source)
            if count != 1:
                raise AssertionError(f"Cannot inspect production palette for {fragment}")
            config = quality, 0, 0, 0, 0
            program = test.program(engine.source(fragment, True, config, source), engine.source(vertex, False, config))
            attributes = []
            try:
                test.use(program)
                for name in ("m_mv", "m_proj", "m_mvp", "m_texture", "m_view_inv", "m_view"):
                    matrix(test.location(program, name.encode()), 1, 0, identity)
                test.vector(test.location(program, b"materialFrontDiffuse"), 1, 1, 1, 1)
                for name, size, data in (("vPos", 4, positions), ("vTcIn", 2, coordinates)):
                    index = attribute(program, name.encode())
                    if index >= 0:
                        enable(index); pointer(index, size, 0x1406, 0, 0, data); attributes.append(index)
                upload_material_parameters(test, program, descriptors,
                    {"tintmapwidth": (256, 0, 0, 0), "tintmapheight": (10, 0, 0, 0)})
                for unit, width, height, internal, external, kind, data in (
                        (7, 256, 10, 0x8230, 0x8227, 0x1406, mask),
                        (10, palette_width, palette_height, 0x8058, 0x80E1, 0x1401, pixels)):
                    test.active_texture(0x84C0 + unit)
                    test.bind_texture(0x0DE1, unit + 1)
                    test.texture_image(0x0DE1, 0, internal, width, height, 0, external, kind, data)
                    for parameter in (0x2800, 0x2801):
                        test.texture_parameter(0x0DE1, parameter, 0x2600)
                    test.texture_parameter(0x0DE1, 0x813D, 0)
                    test.integer(test.location(program, f"texUnit{unit}".encode()), unit)
                scheme_locations = [test.location(program, f"PLTscheme[{layer}]".encode()) for layer in range(10)]
                row_locations = [test.location(program, name.encode()) for name in rows]
                if min(*scheme_locations, *row_locations) < 0:
                    raise AssertionError("Production native/custom palette inputs were not active")
                for color in range(176):
                    for layer, location in enumerate(scheme_locations):
                        value = ct.c_float((bases[layer] | color) / 1792).value
                        if math.floor(value * 1792 + .5) % 256 != color:
                            raise AssertionError(f"Native float precision lost color {color}, layer {layer}")
                        test.scalar(location, value)
                        retained = ct.c_float()
                        test.get_uniform(program, location, ct.byref(retained))
                        if retained.value != value:
                            raise AssertionError("Native scalar scheme upload was not retained")
                    for custom in (False, True):
                        # Positive custom rows must win even while the native
                        # scheme contains a different (possibly stale) color.
                        selected = 175 - color if custom else color
                        for location, base in zip(row_locations, atlas_bases):
                            test.scalar(location, client_parameter((base + selected + .5) / 2048) if custom else -1)
                        draw(0x0004, 0, 3)
                        test.read(0, 0, 256, 10, 0x1908, 0x1406, output)
                        error = test.error()
                        difference = max(abs(actual - target) for actual, target in zip(output, expected[selected]))
                        if error or difference > 2e-6:
                            first = next((index for index, (actual, target) in enumerate(zip(output, expected[selected]))
                                if abs(actual - target) > 2e-6), 0)
                            raise AssertionError(f"Native palette {fragment}/{quality} color{color} custom{custom}: "
                                f"GLerror{error:#x}, maxRGBAerror{difference}, component{first}, "
                                f"actual{output[first]}, expected{expected[selected][first]}")
                        checks += 1
                for label, (colors, targets) in rgb_expected.items():
                    for location, rgb in zip(row_locations, colors):
                        packed = (rgb[0] << 16) | (rgb[1] << 8) | rgb[2]
                        test.scalar(location, client_parameter(encode_custom_rgb(rgb)))
                    draw(0x0004, 0, 3)
                    test.read(0, 0, 256, 10, 0x1908, 0x1406, output)
                    error = test.error()
                    difference = max(abs(actual - target) for actual, target in zip(output, targets))
                    if error or difference > 2e-6:
                        first = next((index for index, (actual, target) in enumerate(zip(output, targets))
                            if abs(actual - target) > 2e-6), 0)
                        raise AssertionError(f"RGB palette {fragment}/{quality} {label}: "
                            f"GLerror{error:#x}, maxRGBAerror{difference}, component{first}, "
                            f"actual{output[first]}, expected{targets[first]}")
                    rgb_checks += 1
                    if fragment == "fs_plt_tinter" and label in ("RGB(46, 40, 32)", "RGB(0, 0, 0)", "swatch23"):
                        # On the shirts only, RGB brown must recover detail where the Leather 2
                        # ramp clips. True black, exact swatches, alpha and other layers stay identical.
                        baseline = tuple(output)
                        opt_in = test.location(program, b"restoreLeather2Shadows")
                        test.scalar(opt_in, 1)
                        draw(0x0004, 0, 3)
                        test.read(0, 0, 256, 10, 0x1908, 0x1406, output)
                        test.scalar(opt_in, 0)
                        changed = [index for index, value in enumerate(output) if value != baseline[index]]
                        if label == "RGB(46, 40, 32)":
                            if not any(baseline[i] == 0 and output[i] > 0 for i in changed):
                                raise AssertionError("Shirt Leather 2 still clips off-swatch brown to black")
                            if any(not (7 * 1024 <= i < 7 * 1024 + 128 * 4 and i % 4 < 3) for i in changed):
                                raise AssertionError("Shirt shadow recovery changed another layer, a highlight or alpha")
                        elif changed:
                            raise AssertionError(f"Shirt shadow recovery changed {label}")
                if fragment.startswith('fs_head_'):
                    neutral_skin = test.location(program, b"skinNeutralShade")
                    test.scalar(neutral_skin, 1)
                    for color in (0, 80, 175):
                        test.scalar(row_locations[0], (color + .5) / 2048)
                        draw(0x0004, 0, 3)
                        test.read(0, 0, 256, 1, 0x1908, 0x1406, output)
                        palette_skin = output[:1024]
                        red, green, blue = swatch_rgb(0, color)
                        test.scalar(row_locations[0], client_parameter(encode_custom_rgb((red, green, blue))))
                        draw(0x0004, 0, 3)
                        test.read(0, 0, 256, 1, 0x1908, 0x1406, output)
                        if test.error() or max(abs(a - b) for a, b in zip(palette_skin, output)) > 2e-6:
                            raise AssertionError(f"Neutral skin {fragment}/{quality} swatch {color} differs from RGB")
                        neutral_skin_checks += 1
                    test.scalar(neutral_skin, 0)
                # A material without opt-in must ignore renderer scheme state.
                test.scalar(test.location(program, b"useNativePalette"), 0)
                for location, base in zip(row_locations, atlas_bases):
                    test.scalar(location, client_parameter((base + .5) / 2048))
                draw(0x0004, 0, 3)
                test.read(0, 0, 256, 10, 0x1908, 0x1406, output)
                if max(abs(actual - target) for actual, target in zip(output, expected[0])) > 2e-6:
                    raise AssertionError("Non-native material consumed stale palette scheme")
                # Even a malformed negative sentinel without opt-in must not
                # start reading another material's native renderer state.
                for location in row_locations:
                    test.scalar(location, -1)
                inactive_results = []
                for color in (0, 175):
                    for location, base in zip(scheme_locations, bases):
                        test.scalar(location, (base | color) / 1792)
                    draw(0x0004, 0, 3)
                    test.read(0, 0, 256, 10, 0x1908, 0x1406, output)
                    inactive_results.append(tuple(output))
                if inactive_results[0] != inactive_results[1]:
                    raise AssertionError("Native palette fallback ignored the material opt-in")
            finally:
                for index in attributes:
                    disable(index)
                test.delete_program(program)
    finally:
        viewport(0, 0, 8, 8)
        test.active_texture(0x84C0)
        test.bind_texture(0x0DE1, 100)
        test.texture_image(0x0DE1, 0, 0x8814, 8, 8, 0, 0x1908, 0x1406, None)
    print(f"Native robe palette parity passed: {checks} GPU draws; all176 color IDs, all10 layers, all256 "
        "shades and RGBA versus original installed palettes; all shader variants/quality modes, "
        "native scalar readbacks, positive custom-row precedence and stale-scheme isolation.", flush=True)
    print(f"RGB nearest-swatch shading passed: {rgb_checks} production GPU draws; all10 layers, all256 "
        "shades, every smooth swatch as exact RGB equal to its palette row (RGBA), rust row 175 and metal effect rows 48-55 never borrowed, off-palette colors including Armored Shirt brown, "
        "all shader variants/quality modes.", flush=True)
    if neutral_skin_checks:
        print(f"Neutral skin palette/RGB parity passed: {neutral_skin_checks} comparisons over all 256 shades.", flush=True)


def compile_engine_pairs(test, engine, pairs, parameters):
    checks = 0
    for quality, lighting, gamma, keyhole, discard in product(range(3), range(2), range(2), range(2), range(2)):
        configuration = quality, lighting, gamma, keyhole, discard
        for vertex, fragment in pairs:
            try:
                program = test.program(engine.source(fragment, True, configuration),
                    engine.source(vertex, False, configuration))
            except AssertionError as error:
                raise AssertionError(f"Production {vertex}/{fragment}, quality={quality}, "
                    f"fragment-lighting={lighting}, gamma={gamma}, keyhole={keyhole}, "
                    f"no-discard={discard}:\n{error}") from error
            try:
                linked_material_parameters(test, program, parameters[vertex, fragment],
                    engine.expand(fragment) + engine.expand(vertex))
                upload_material_parameters(test, program, parameters[vertex, fragment])
            finally:
                test.delete_program(program)
            checks += 1
    print(f"Production engine compile/link passed: {checks} pairs across Minimal/Performance/High Quality "
        "and both fragment-lighting, gamma, keyhole, and no-discard settings; all generated MTR parameter "
        "names, GLSL types, component counts and actual uploads validated.", flush=True)
    program = test.program(engine.source("fs_plt_tinter", True, (1, 0, 0, 1, 0)),
        engine.source("vslit_sm", False, (1, 0, 0, 1, 0)))
    try:
        try:
            linked_material_parameters(test, program, [("float", name, (0,)) for name in ("tintSkin", "tintSkinR", "useCustomSkin")])
        except AssertionError:
            pass
        else:
            raise AssertionError("Obsolete material parameter negative control unexpectedly resolved")
    finally:
        test.delete_program(program)
    # Removing the base shader's explicit cutout sampler must fail using the
    # real engine includes, which only declare texUnit1 for NORMAL_MAP == 1.
    # This is the compile failure the old numeric adapter masked.
    base = engine.read("fs_plt_tinter")
    broken, removed = re.subn(r"\buniform\s+sampler2D\s+texUnit1\s*;", "", base)
    if removed != 1:
        raise AssertionError("Expected one explicit texUnit1 declaration for the base shader negative control")
    for quality in range(3):
        configuration = quality, 0, 0, 1, 0
        try:
            program = test.program(engine.source("fs_plt_tinter", True, configuration, broken),
                engine.source("vslit_sm", False, configuration))
        except AssertionError as error:
            message = str(error)
            if "texUnit1" not in message or not any(word in message for word in ("undefined variable", "undeclared")):
                raise AssertionError(f"Unexpected negative-control compile error: {error}") from error
        else:
            test.delete_program(program)
            raise AssertionError(f"Missing texUnit1 was not rejected for quality {quality}")
    print("Production engine negative controls passed: missing texUnit1 fails all three quality modes.", flush=True)
    return checks


def tint_dds_layout(header: bytes, size: int, txi: str, fourcc: bytes = b'ATI2'):
    """Reject ambiguous DDS inputs that NWN could upload past their payload.

    A crash dump once showed glCompressedTexImage2D reading a mip level beyond
    the allocation of a base-only map with no declared count. Packed tint maps
    now store their full mip chain down to 1x1, so a far pixel averages shades
    instead of glittering: require an explicit count of every level, a file
    that holds exactly those levels, and a TXI that keeps mipmaps on.
    """
    if fourcc not in (b'ATI2', b'DXT5') or len(header) != 128 or header[:4] != b"DDS " or header[84:88] != fourcc:
        raise AssertionError(f"Texture must have a complete {fourcc.decode()} DDS header")
    flags, height, width, linear_size, _, count = struct.unpack_from("<6I", header, 8)
    if width <= 0 or height <= 0:
        raise AssertionError("Tint DDS dimensions must be positive")
    # Sizes are worked out here, not imported from the generator, so this
    # guard stays an independent check on the files the generator writes.
    levels = [(width, height)]
    while levels[-1] != (1, 1):
        levels.append((max(levels[-1][0] // 2, 1), max(levels[-1][1] // 2, 1)))
    if not flags & 0x20000 or count != len(levels):
        raise AssertionError(f"Tint DDS requires DDSD_MIPMAPCOUNT and its full chain of {len(levels)} levels")
    payload_size = ((width + 3) // 4) * ((height + 3) // 4) * 16
    chain_size = sum(((w + 3) // 4) * ((h + 3) // 4) * 16 for w, h in levels)
    if linear_size != payload_size or size != 128 + chain_size:
        raise AssertionError("Tint DDS must hold exactly its declared BC5 mip chain")
    directives = re.findall(r"^\s*mipmap\s+(\d+)\s*$", txi, re.MULTILINE | re.IGNORECASE)
    if directives != ["1"]:
        raise AssertionError("Tint DDS requires a sibling TXI with one mipmap 1 directive")
    return width, height, payload_size


def material_tint_dds_layout(path: Path, root: Path):
    """Use explicit head ownership for base-only masks; ordinary parts stay strict."""
    import HeadTintAssets
    header = path.read_bytes()[:128]
    entry = HeadTintAssets.catalog(root)['textures'].get(path.relative_to(root).as_posix())
    if entry:
        errors = HeadTintAssets.dds_layout_errors(path)
        if errors:
            raise AssertionError('; '.join(errors))
        height, width = struct.unpack_from('<II', header, 12)
        count = struct.unpack_from('<I', header, 28)[0]
        if entry.get('role') not in ('tint', 'categoryMask') or entry.get('codec') != 'BC5' or header[84:88] != b'ATI2':
            raise AssertionError('Production tint draw requires a registered BC5 shade/category mask')
        if entry['size'] != [width, height] or entry['mipLevels'] != count:
            raise AssertionError('Head mask dimensions/mips differ from its manifest')
        return width, height, struct.unpack_from('<I', header, 20)[0], count
    width, height, payload = tint_dds_layout(header, path.stat().st_size, path.with_suffix('.txi').read_text())
    return width, height, payload, struct.unpack_from('<I', header, 28)[0]


def audit_tint_dds(root: Path):
    import HeadTintAssets
    head_textures = HeadTintAssets.catalog(root)['textures']
    paths = sorted(path for directory in ("sw_tint0", "sw_tint1", "sw_tint2")
        for path in (root / directory).glob("*.dds"))
    if not paths:
        raise AssertionError("No packed tint DDS assets found")
    for path in paths:
        head_entry = head_textures.get(path.relative_to(root).as_posix(), {})
        if head_entry:
            errors = HeadTintAssets.dds_layout_errors(path)
            if errors:
                raise AssertionError('; '.join(errors))
            continue
        with path.open("rb") as source:
            header = source.read(128)
        txi_path = path.with_suffix(".txi")
        txi = txi_path.read_text() if txi_path.exists() else ""
        fourcc = b'ATI2'
        try:
            tint_dds_layout(header, path.stat().st_size, txi, fourcc)
        except AssertionError as error:
            raise AssertionError(f"Unsafe NWN tint texture {path}: {error}") from error
    # Prove the former count-zero/default-mipmap combination cannot get through
    # this guard, even though uploading its base bytes manually would succeed.
    zero_count = bytearray(header)
    struct.pack_into("<I", zero_count, 8, struct.unpack_from("<I", zero_count, 8)[0] & ~0x20000)
    struct.pack_into("<I", zero_count, 28, 0)
    base_only = bytearray(header)
    struct.pack_into("<I", base_only, 28, 1)
    for invalid_header, invalid_size, invalid_txi in (
        (zero_count, path.stat().st_size, txi),
        (base_only, path.stat().st_size, txi),
        (header, path.stat().st_size - 16, txi),
        (header, path.stat().st_size, ""),
        (header, path.stat().st_size, "mipmap 0\n"),
    ):
        try:
            tint_dds_layout(invalid_header, invalid_size, invalid_txi, fourcc)
        except AssertionError:
            continue
        raise AssertionError("Unsafe DDS mipmap negative control unexpectedly passed")
    print(f"NWN tint texture input checks passed: {len(paths)} DDS/TXI pairs; ambiguous count, missing TXI, "
        "truncated chain, missing TXI and disabled-mipmap negative controls rejected.", flush=True)


def draw_engine_materials(test, engine, root: Path):
    """Draw production shaders with the reported NPCs' compressed DDS bytes.

    This validates native GL uploads and draws, not NWN's separate DDS parser.
    Exercise both base-level and stored-mipmap sampling, uploading each stored
    level on its own and no bytes beyond the payload each DDS header declares.
    """
    gl = test.gl
    attribute = gl.function("glGetAttribLocation", ct.c_int, ct.c_uint, ct.c_char_p)
    attribute_value = gl.function("glVertexAttrib4f", None, ct.c_uint, ct.c_float, ct.c_float, ct.c_float, ct.c_float)
    attribute_pointer = gl.function("glVertexAttribPointer", None, ct.c_uint, ct.c_int, ct.c_uint, ct.c_ubyte, ct.c_int, ct.c_void_p)
    enable_attribute = gl.function("glEnableVertexAttribArray", None, ct.c_uint)
    disable_attribute = gl.function("glDisableVertexAttribArray", None, ct.c_uint)
    matrix = gl.function("glUniformMatrix4fv", None, ct.c_int, ct.c_int, ct.c_ubyte, ct.c_void_p)
    compressed_image = gl.function("glCompressedTexImage2D", None, ct.c_uint, ct.c_int, ct.c_uint,
        ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_void_p)
    delete_textures = gl.function("glDeleteTextures", None, ct.c_int, ct.POINTER(ct.c_uint))
    draw = gl.function("glDrawArrays", None, ct.c_uint, ct.c_int, ct.c_int)
    finish = gl.function("glFinish", None)
    error = gl.function("glGetError", ct.c_uint)
    clear_color = gl.function("glClearColor", None, ct.c_float, ct.c_float, ct.c_float, ct.c_float)
    clear = gl.function("glClear", None, ct.c_uint)
    gl.function("glPixelStorei", None, ct.c_uint, ct.c_int)(0x0CF5, 1)
    identity = (ct.c_float * 16)(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1)
    positions = (ct.c_float * 12)(-1, -1, -0.5, 1, 3, -1, -0.5, 1, -1, 3, -0.5, 1)
    coordinates = (ct.c_float * 6)(0, 0, 2, 0, 0, 2)

    def check(label):
        value = error()
        if value:
            raise AssertionError(f"{label}: OpenGL error {value:#x}")

    def tga(unit, path):
        data = path.read_bytes()
        width, height, bits = struct.unpack_from("<HHB", data, 12)
        start = 18 + data[0]
        payload = data[start:]
        if data[2] != 2 or bits not in (24, 32) or len(payload) != width * height * (bits // 8):
            raise AssertionError(f"Unexpected raw TGA layout: {path}")
        test.active_texture(0x84C0 + unit)
        test.bind_texture(0x0DE1, unit + 1)
        pixels = ct.create_string_buffer(payload)
        test.texture_image(0x0DE1, 0, 0x8058, width, height, 0,
            0x80E1 if bits == 32 else 0x80E0, 0x1401, pixels)
        check(f"TGA upload {path.name}")

    # Resolve the reported body models through the shipped catalog. Drawing
    # only the canonical human material missed racial meshes with no binding.
    catalog = {}
    for line in (root / "sw_2da" / "tintmap.2da").read_text().splitlines():
        columns = line.split()
        if len(columns) >= 4 and columns[0].isdigit():
            catalog.setdefault(columns[1], set()).add(columns[2])
    cases = [("pme0_head056", "rodian"), ("pfh0_head121", "female"), ("pfh0_robe187", "female"),
             ("pfh0_chest304", "female")]
    cases.extend((("helm_114", "pilot-helmet"), ("pfh0_chest249", "pilot-armor")))
    for part in ("shinl249", "shinr249", "footl247", "footr247"):
        model, material = f"pme0_{part}", f"pmh0_{part}"
        if material not in catalog.get(model, set()):
            raise AssertionError(f"Reported NPC model {model} has no catalog binding for {material}")
        cases.append((material, "rodian"))
    hand_materials = set()
    for model in ("pmh0_handl001", "pmh0_handr001"):
        bindings = catalog.get(model, set())
        if len(bindings) != 1:
            raise AssertionError(f"Restored hand model {model} must resolve one material: {bindings}")
        material = next(iter(bindings))
        hand_materials.add(material)
        cases.append((material, "rodian"))

    checks = 0
    palette_checks = {"rowleath2": 0, "rowskin": 0}
    robe_reference, robe_native_checks = {}, 0
    helmet_native_checks, helmet_negative_checks = 0, 0
    for material, npc in cases:
        source = (root / "sw_tint_mtr" / f"{material}.mtr").read_text()
        parameters = material_parameters(source)
        if material == "helm_114":
            defaults = {name: values for _, name, values in parameters}
            if defaults.get("useNativePalette") != (1,) or any(
                    values != (-1,) for name, values in defaults.items() if name.startswith("row")):
                raise AssertionError("The Shuttle Pilot helmet must receive native dyes when creature overrides are absent")
            control = (root / "sw_tint_mtr/helm_114.plt").read_bytes()
            if control != b"PLT V1  " + struct.pack("<IIII", 8, 0, 1, 1) + bytes((128, 0)):
                raise AssertionError("The Shuttle Pilot helmet must retain a valid native PLT scheme control")
        vertex = re.search(r"^customshaderVS\s+(\S+)", source, re.MULTILINE)[1]
        fragment = re.search(r"^customshaderFS\s+(\S+)", source, re.MULTILINE)[1]
        mask = re.search(r"^texture7\s+(\S+)", source, re.MULTILINE)[1]
        dds = next(root.glob(f"sw_tint*/{mask}.dds"))
        data = dds.read_bytes()
        width, height, _, level_count = material_tint_dds_layout(dds, root)
        if material in hand_materials and (width, height) != (256, 256):
            raise AssertionError(f"Restored hand {material} still uses a mask from the stock mesh: {width}x{height}")
        mip_levels = []
        offset, level_width, level_height = 128, width, height
        for level in range(level_count):
            level_size = ((level_width + 3) // 4) * ((level_height + 3) // 4) * 16
            mip_levels.append((level_width, level_height, level_size, ct.create_string_buffer(data[offset:offset + level_size])))
            offset += level_size
            level_width, level_height = max(level_width // 2, 1), max(level_height // 2, 1)
        inspect_row = ("rowleath2" if material.startswith(("pmh0_shin", "pmh0_foot"))
            else "rowskin" if material in hand_materials else None)
        outputs = (("surface", "palette") if inspect_row else
            ("surface", "native-surface", "missing-native") if material == "helm_114" else
            ("surface", "native-surface") if material == "pfh0_robe187" else ("surface",))
        for quality, lighting, gamma, output in product(range(3), range(2), range(2), outputs):
            configuration = quality, lighting, gamma, 0, 0
            override = None
            if output == "palette":
                # Keep production sampling and lighting intact, exposing only
                # the selected palette row/layer/environment coverage at output.
                override, replacements = re.subn(
                    r"gl_FragColor\s*=\s*vec4\(FragmentColor\.rgb,\s*outputAlpha\);",
                    "gl_FragColor = vec4(v, layer / 10.0, fEnvMapLevel, outputAlpha);",
                    engine.read(fragment))
                if replacements != 1:
                    raise AssertionError(f"Cannot inspect production palette output for {fragment}")
            program = test.program(engine.source(fragment, True, configuration, override),
                engine.source(vertex, False, configuration))
            attributes = []
            try:
                test.use(program)
                for name in ("m_mv", "m_proj", "m_texture", "m_view_inv", "m_view"):
                    matrix(test.location(program, name.encode()), 1, 0, identity)
                for name, size, buffer in (("vPos", 4, positions), ("vTcIn", 2, coordinates)):
                    index = attribute(program, name.encode())
                    if index >= 0:
                        enable_attribute(index)
                        attribute_pointer(index, size, 0x1406, 0, 0, buffer)
                        attributes.append(index)
                for name, value in {"vNormal": (0, 0, 1, 0), "vTangent": (1, 0, 0, 0),
                        "fHandedness": (1, 0, 0, 0), "vColor": (1, 1, 1, 1)}.items():
                    index = attribute(program, name.encode())
                    if index >= 0:
                        attribute_value(index, *value)
                for name in ("materialFrontDiffuse", "materialFrontAmbient", "materialFrontEmissive"):
                    test.vector(test.location(program, name.encode()), 1, 1, 1, 1)
                test.integer(test.location(program, b"staticLighting"), 1)
                upload_material_parameters(test, program, parameters,
                    {} if output == "native-surface" else native_npc_rows(npc))
                if output == "missing-native":
                    # Reproduce the shipped helmet: no native input and positive row-zero defaults.
                    bases = (0, 176, 352, 528, 704, 704, 880, 880, 1056, 1056)
                    names = ("rowSkin", "rowHair", "rowMetal1", "rowMetal2", "rowCloth1", "rowCloth2",
                        "rowLeath1", "rowLeath2", "rowTat1", "rowTat2")
                    for name, base in zip(names, bases):
                        test.scalar(test.location(program, name.encode()), (base + .5) / 2048)
                if output == "native-surface":
                    for layer, value in enumerate(native_npc_scheme(npc)):
                        test.scalar(test.location(program, f"PLTscheme[{layer}]".encode()), value)
                # glTexImage2D(level0) retains older lower levels. Start with a
                # fresh mask so the incomplete-mipmap negative case cannot
                # silently reuse generated levels from the previous material.
                delete_textures(1, ct.byref(ct.c_uint(8)))
                for unit in range(16):
                    test.active_texture(0x84C0 + unit)
                    test.bind_texture(0x0DE1, unit + 1)
                    test.texture_parameter(0x0DE1, 0x2800, 0x2601)
                    test.texture_parameter(0x0DE1, 0x2801, 0x2601)
                    test.texture_parameter(0x0DE1, 0x813D, 0)
                    dummy = (ct.c_float * 4)(0.5, 0.5, 1, 1)
                    test.texture_image(0x0DE1, 0, 0x8814, 1, 1, 0, 0x1908, 0x1406, dummy)
                    test.integer(test.location(program, f"texUnit{unit}".encode()), unit)
                test.integer(test.location(program, b"texUnitEnv"), 14)
                test.integer(test.location(program, b"texUnitEnvCube"), 15)
                test.active_texture(0x84C0 + 15)
                test.bind_texture(0x8513, 200)
                for face in range(6):
                    test.texture_image(0x8515 + face, 0, 0x8814, 1, 1, 0, 0x1908, 0x1406, dummy)
                test.texture_parameter(0x8513, 0x2801, 0x2601)
                test.texture_parameter(0x8513, 0x813D, 0)
                tga(0, root / "sw_item" / "plt_white.tga")
                tga(10, root / "sw_item" / "plt_palette.tga")
                test.integer(test.location(program, b"texture0Bound"), 1)
                test.active_texture(0x84C0 + 7)
                test.bind_texture(0x0DE1, 8)
                for level, (level_width, level_height, level_size, pixels) in enumerate(mip_levels):
                    compressed_image(0x0DE1, level, 0x8DBD, level_width, level_height, 0, level_size, pixels)
                check(f"BC5 compressed upload {dds.name}")
                mip_modes = ("base-level",) if output == "palette" or level_count == 1 else ("base-level", "stored-mips")
                for mip_mode in mip_modes:
                    test.texture_parameter(0x0DE1, 0x813D, 0 if mip_mode == "base-level" else 1000)
                    test.texture_parameter(0x0DE1, 0x2801, 0x2601 if mip_mode == "base-level" else 0x2703)
                    check(f"BC5 {mip_mode} setup {dds.name}")
                    clear_color(0.9, 0.1, 0.9, 0.123)
                    clear(0x4000)
                    draw(0x0004, 0, 3)
                    finish()
                    check(f"Production draw {material}/{quality}/{lighting}/{mip_mode}")
                    result = (ct.c_float * 4)()
                    test.read(4, 4, 1, 1, 0x1908, 0x1406, result)
                    if not all(math.isfinite(value) for value in result) or abs(result[3] - 1) > 0.001:
                        raise AssertionError(f"Production draw did not produce a finite opaque fragment: {tuple(result)}")
                    if material in ("pfh0_robe187", "helm_114"):
                        key = material, quality, lighting, gamma, mip_mode
                        if output == "surface":
                            robe_reference[key] = tuple(result)
                        elif output == "native-surface":
                            expected = robe_reference[key]
                            if any(abs(actual - target) > 2e-6 for actual, target in zip(result, expected)):
                                raise AssertionError(f"Actual attachment BC5/native palette changed rendered RGBA: "
                                    f"{key}, {tuple(result)}, expected {expected}")
                            if material == "helm_114":
                                helmet_native_checks += 1
                            else:
                                robe_native_checks += 1
                        elif output == "missing-native":
                            if max(abs(a - b) for a, b in zip(result, robe_reference[key])) < .01:
                                raise AssertionError("Missing-native helmet negative control did not reproduce the wrong dye")
                            helmet_negative_checks += 1
                    if output == "palette":
                        expected = (native_npc_rows("rodian")[inspect_row][0],
                            0.7 if inspect_row == "rowleath2" else 0.0, 0.0)
                        if any(abs(actual - target) > 1.5 / 255 for actual, target in zip(result, expected)):
                            raise AssertionError(f"NPC part {material} selected wrong row/layer/environment "
                                f"coverage: {tuple(result)}, expected {expected}")
                        palette_checks[inspect_row] += 1
                    checks += 1
            finally:
                for index in attributes:
                    disable_attribute(index)
                test.delete_program(program)
    print(f"Production draws passed: {checks}; actual NPC and female chest304 BC5 DDS + atlas/white TGA, all quality/lighting/gamma modes, "
        "base/default/generated mip sampling. NWN DDS parsing is not exercised.", flush=True)
    print(f"Reported shin/foot palette checks passed: {palette_checks['rowleath2']}; authored Leather2 row 23 and zero "
        "environment coverage using production sampling with diagnostic fragment output.", flush=True)
    print(f"Restored hand palette checks passed: {palette_checks['rowskin']}; authored Skin row 80 and zero "
        "environment coverage using the master-matched hand masks.", flush=True)
    print(f"Reported robe native-palette draws passed: {robe_native_checks}; real MTR negative defaults and "
        "authored native schemes produce the same RGBA as received custom rows with actual BC5 textures.", flush=True)
    print(f"Shuttle Pilot helmet native-palette draws passed: {helmet_native_checks}; "
        f"missing-native negative controls: {helmet_negative_checks}. Authored dyes match scripted rows, "
        "while the shipped row-zero defaults reproduce the wrong color.", flush=True)


ADAPTER = """
#define lowp
#define highp
#define FRAGMENT_LIGHTING 1
#define FRAGMENT_NORMAL NORMAL_MAP
#define SPECULAR_LIGHT 1
#define SPECULAR_GEOMETRIC_SHADOWING 2
#define SPECULAR_DISTRIBUTION_MODEL 1
#define GAMMA_CORRECTION 0
const vec4 COLOR_WHITE = vec4(1.0);
const vec4 COLOR_BLACK = vec4(0.0);
uniform sampler2D texUnit0;
#if NORMAL_MAP == 1
uniform sampler2D texUnit1;
#endif
uniform sampler2D texUnit2;
uniform sampler2D texUnit3;
uniform int texture0Bound;
uniform int texture2Bound;
uniform int texture3Bound;
uniform vec4 materialFrontDiffuse;
uniform int inspectSpecularColor;
varying vec2 vVertexTexCoords;
vec2 vTexCoords;
vec3 vFragmentNormal = vec3(0.0, 0.0, 1.0);
vec3 vSurfaceNormal = vec3(0.0, 0.0, 1.0);
vec4 FragmentColor;
float fEnvMapLevel;
float sqr(float value) { return value * value; }
vec3 ApplyColorSpace(vec3 value) { return value; }
float ApplyColorSpace(float value) { return value; }
"""

STANDARD = """
void SetupStandardShaderInputs() {
    vTexCoords = vVertexTexCoords;
    vec4 mainTexture = texture2D(texUnit0, vTexCoords);
    // inc_standard's documented texture0Bound fallback.
    if (texture0Bound == 0) {
        mainTexture.rgb = vec3(0.666667);
        fEnvMapLevel = 1.0;
    } else {
        fEnvMapLevel = 1.0 - mainTexture.a;
        mainTexture.rgb = mix(mainTexture.rgb, vec3(0.666667), fEnvMapLevel);
    }
    FragmentColor.rgb *= mainTexture.rgb;
    SetupSpecularity(FragmentColor.rgb * materialFrontDiffuse.rgb);
}
void ApplyStandardShader() {
    // Make the actual derived material state directly observable.
    FragmentColor = vec4(inspectSpecularColor != 0
        ? SpecularColor : vec3(fSpecularity, fMetallicness, fRoughness), 1.0);
}
"""


class MaterialTest:
    def __init__(self, gl: OpenGL):
        self.gl = gl
        self.create_shader = gl.function("glCreateShader", ct.c_uint, ct.c_uint)
        self.source = gl.function("glShaderSource", None, ct.c_uint, ct.c_int, ct.POINTER(ct.c_char_p), ct.c_void_p)
        self.compile = gl.function("glCompileShader", None, ct.c_uint)
        self.shader_value = gl.function("glGetShaderiv", None, ct.c_uint, ct.c_uint, ct.POINTER(ct.c_int))
        self.shader_log = gl.function("glGetShaderInfoLog", None, ct.c_uint, ct.c_int, ct.c_void_p, ct.c_void_p)
        self.create_program = gl.function("glCreateProgram", ct.c_uint)
        self.attach = gl.function("glAttachShader", None, ct.c_uint, ct.c_uint)
        self.link = gl.function("glLinkProgram", None, ct.c_uint)
        self.program_value = gl.function("glGetProgramiv", None, ct.c_uint, ct.c_uint, ct.POINTER(ct.c_int))
        self.program_log = gl.function("glGetProgramInfoLog", None, ct.c_uint, ct.c_int, ct.c_void_p, ct.c_void_p)
        self.use = gl.function("glUseProgram", None, ct.c_uint)
        self.delete_shader = gl.function("glDeleteShader", None, ct.c_uint)
        self.delete_program = gl.function("glDeleteProgram", None, ct.c_uint)
        self.location = gl.function("glGetUniformLocation", ct.c_int, ct.c_uint, ct.c_char_p)
        self.active_uniform = gl.function("glGetActiveUniform", None, ct.c_uint, ct.c_uint, ct.c_int,
            ct.POINTER(ct.c_int), ct.POINTER(ct.c_int), ct.POINTER(ct.c_uint), ct.c_void_p)
        self.get_uniform = gl.function("glGetUniformfv", None, ct.c_uint, ct.c_int, ct.POINTER(ct.c_float))
        self.error = gl.function("glGetError", ct.c_uint)
        self.integer = gl.function("glUniform1i", None, ct.c_int, ct.c_int)
        self.scalar = gl.function("glUniform1f", None, ct.c_int, ct.c_float)
        self.vector = gl.function("glUniform4f", None, ct.c_int, ct.c_float, ct.c_float, ct.c_float, ct.c_float)
        self.vector_array = gl.function("glUniform4fv", None, ct.c_int, ct.c_int, ct.POINTER(ct.c_float))
        self.active_texture = gl.function("glActiveTexture", None, ct.c_uint)
        self.bind_texture = gl.function("glBindTexture", None, ct.c_uint, ct.c_uint)
        self.texture_parameter = gl.function("glTexParameteri", None, ct.c_uint, ct.c_uint, ct.c_int)
        self.texture_image = gl.function("glTexImage2D", None, ct.c_uint, ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_uint, ct.c_uint, ct.c_void_p)
        self.begin = gl.function("glBegin", None, ct.c_uint)
        self.vertex = gl.function("glVertex2f", None, ct.c_float, ct.c_float)
        self.end = gl.function("glEnd", None)
        self.read = gl.function("glReadPixels", None, ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_uint, ct.c_uint, ct.c_void_p)
        # Window framebuffers apply pixel ownership tests even while hidden.
        # Render into a floating-point texture so no window needs to be shown.
        self.bind_texture(0x0DE1, 100)
        self.texture_image(0x0DE1, 0, 0x8814, 8, 8, 0, 0x1908, 0x1406, None)
        framebuffer = ct.c_uint()
        gl.function("glGenFramebuffers", None, ct.c_int, ct.POINTER(ct.c_uint))(1, ct.byref(framebuffer))
        gl.function("glBindFramebuffer", None, ct.c_uint, ct.c_uint)(0x8D40, framebuffer.value)
        gl.function("glFramebufferTexture2D", None, ct.c_uint, ct.c_uint, ct.c_uint, ct.c_uint, ct.c_int)(0x8D40, 0x8CE0, 0x0DE1, 100, 0)
        status = gl.function("glCheckFramebufferStatus", ct.c_uint, ct.c_uint)(0x8D40)
        if status != 0x8CD5:
            raise RuntimeError(f"Incomplete OpenGL test framebuffer: {status:#x}")
        gl.function("glViewport", None, ct.c_int, ct.c_int, ct.c_int, ct.c_int)(0, 0, 8, 8)

    def program(self, fragment: str, vertex: str | None = None) -> int:
        shaders = []
        program = self.create_program()
        try:
            if vertex is None:
                vertex = "#version 120\nvarying vec2 vVertexTexCoords; void main() { gl_Position = gl_Vertex; vVertexTexCoords = vec2(0.5); }"
            for kind, source in ((0x8B31, vertex), (0x8B30, fragment)):
                shader = self.create_shader(kind)
                shaders.append(shader)
                pointer = ct.c_char_p(source.encode())
                self.source(shader, 1, ct.byref(pointer), None)
                self.compile(shader)
                success = ct.c_int()
                self.shader_value(shader, 0x8B81, ct.byref(success))
                if not success.value:
                    log = ct.create_string_buffer(16384)
                    self.shader_log(shader, len(log), None, log)
                    raise AssertionError(log.value.decode())
                self.attach(program, shader)
            self.link(program)
            success = ct.c_int()
            self.program_value(program, 0x8B82, ct.byref(success))
            if not success.value:
                log = ct.create_string_buffer(16384)
                self.program_log(program, len(log), None, log)
                raise AssertionError(log.value.decode())
            return program
        except Exception:
            self.delete_program(program)
            raise
        finally:
            for shader in shaders:
                self.delete_shader(shader)

    def sample(self, program: int, bound: int, alpha: float, *, mapped=False, overrides=False, color=False, rgb=None, authored_diffuse=None, palette_layer=None, extra_textures=None, shade=128, palette_atlas=None):
        self.use(program)
        self.scalar(self.location(program, b"useAuthoredDiffuse"), float(authored_diffuse is not None))
        for name, value in {"texture0Bound": bound, "texture2Bound": int(mapped),
                "texture3Bound": int(mapped), "inspectSpecularColor": int(color)}.items():
            self.integer(self.location(program, name.encode()), value)
        for name, value in {"tintMapWidth": 1, "tintMapHeight": 1,
                "Specularity": 0.35 if overrides else 0,
                "Roughness": 0.4 if overrides else 0,
                "Metallicness": 0.7 if overrides else 0}.items():
            self.scalar(self.location(program, name.encode()), value)
        self.vector(self.location(program, b"materialFrontDiffuse"), 1, 1, 1, 1)
        textures = {0: authored_diffuse or (1, 1, 1, 1), 1: (0.5, 0.5, 1, 1),
                2: (0.12, 0, 0, 1), 3: (0.45, 0, 0, 1),
                7: (0.5, 0.05, 0, 1), 9: (1, 1, 1, 1),
                10: (0.2, 0.4, 0.6, alpha)}
        textures.update(extra_textures or {})
        for unit, value in textures.items():
            self.active_texture(0x84C0 + unit)
            self.bind_texture(0x0DE1, unit + 1)
            for parameter in (0x2800, 0x2801):
                self.texture_parameter(0x0DE1, parameter, 0x2600)
            pixels = (ct.c_float * 4)(*value)
            self.texture_image(0x0DE1, 0, 0x8814, 1, 1, 0, 0x1908, 0x1406, pixels)
            self.integer(self.location(program, f"texUnit{unit}".encode()), unit)
        if rgb is not None:
            # Exercise the same scalar upload selected by the shipped one-value MTR.
            layer, red, green, blue = rgb
            rows = ("rowSkin", "rowHair", "rowMetal1", "rowMetal2", "rowCloth1", "rowCloth2",
                    "rowLeath1", "rowLeath2", "rowTat1", "rowTat2")
            encoded = client_parameter(encode_custom_rgb((red, green, blue)))
            self.scalar(self.location(program, rows[layer].encode()), encoded)
        if rgb is not None or palette_layer is not None:
            layer = rgb[0] if rgb is not None else palette_layer
            self.active_texture(0x84C0 + 7)
            self.bind_texture(0x0DE1, 8)
            pixels = (ct.c_float * 4)(shade / 255, (layer + 0.5) / 10, 0, 1)
            self.texture_image(0x0DE1, 0, 0x8814, 1, 1, 0, 0x1908, 0x1406, pixels)
        if palette_atlas is not None:
            if len(palette_atlas) != 18 + 256 * 2048 * 4:
                raise ValueError("Expected the native 256x2048 BGRA palette TGA")
            self.active_texture(0x84C0 + 10)
            self.bind_texture(0x0DE1, 11)
            pixels = ct.create_string_buffer(palette_atlas[18:])
            self.texture_image(0x0DE1, 0, 0x8058, 256, 2048, 0, 0x80E1, 0x1401, pixels)
            self.texture_parameter(0x0DE1, 0x813D, 0)
        self.begin(0x0007)
        for point in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            self.vertex(*point)
        self.end()
        values = (ct.c_float * 4)()
        self.read(4, 4, 1, 1, 0x1908, 0x1406, values)
        return tuple(values[:3])


def near(actual, expected, label):
    if any(abs(left - right) > 0.006 for left, right in zip(actual, expected)):
        raise AssertionError(f"{label}: got {actual}, expected {expected}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game-data", type=Path, required=True)
    parser.add_argument("--client-exe", type=Path, help="defaults to the installed bin/win32/nwmain.exe")
    args = parser.parse_args()
    material = stock_material(args.game_data)
    root = Path(__file__).resolve().parents[1]
    client = args.client_exe or args.game_data.parent / "bin" / "win32" / "nwmain.exe"
    engine = EngineShaders(args.game_data, root / "sw_shader", client)
    pairs, materials, parameters = production_pairs(root / "sw_tint_mtr")
    audit_tint_dds(root)
    gl = OpenGL()
    checks = 0
    try:
        renderer = gl.function("glGetString", ct.c_char_p, ct.c_uint)(0x1F01).decode()
        test = MaterialTest(gl)
        check_optimized_parameter_controls(test)
        print(f"Validating {len(pairs)} production shader pairs from {materials} generated MTRs on {renderer}.", flush=True)
        compile_engine_pairs(test, engine, pairs, parameters)
        cloak_pairs, _, cloak_parameters = production_pairs(root / "sw_pt_cloak")
        compile_engine_pairs(test, engine, cloak_pairs, cloak_parameters)
        # The undyed Havoc lamp box takes ProgFX coats outside the tint folders.
        havoc_pairs, _, havoc_parameters = production_pairs(root / "sw_item", ("havoc_box",))
        compile_engine_pairs(test, engine, havoc_pairs, havoc_parameters)
        check_native_npc_rows(test, engine, pairs, parameters)
        check_native_palette_fallback(test, engine, pairs, root)
        draw_engine_materials(test, engine, root)
        for name in ("fs_plt_tinter", "fs_plt_tinter_nm", "fs_plt_hair_nm"):
            shader = (root / "sw_shader" / f"{name}.shd").read_text()
            fragment = "#version 120\n" + shader.replace('#include "inc_standard"', ADAPTER + material + STANDARD)
            program = test.program(fragment)
            try:
                for bound in (0, 1):
                    near(test.sample(program, bound, 1), (0.04, 0, 0.6), f"{name} opaque bound={bound}")
                    near(test.sample(program, bound, 0.8), (0.98, 1, 0.315), f"{name} metal bound={bound}")
                    near(test.sample(program, bound, 1, color=True), (0.2, 0.4, 0.6), f"{name} diffuse bound={bound}")
                    near(test.sample(program, bound, 1, overrides=True), (0.35, 0.7, 0.4), f"{name} authored parameters bound={bound}")
                    checks += 4
                    if name != "fs_plt_tinter":
                        roughness = 0.45 if name == "fs_plt_tinter_nm" else 0.125 + 0.475 * 0.88**2
                        near(test.sample(program, bound, 1, mapped=True), (0.12, 0, roughness), f"{name} authored maps bound={bound}")
                        checks += 1
            finally:
                test.delete_program(program)
            # Negative control: removing only the repair reproduces the chrome
            # failure on the same GPU, shader and installed material function.
            # Remove the production call, leaving the engine's setup intact.
            last = fragment.rfind("SetupSpecularity(FragmentColor.rgb * materialFrontDiffuse.rgb);")
            legacy = fragment[:last] + fragment[last:].replace("SetupSpecularity(FragmentColor.rgb * materialFrontDiffuse.rgb);", "", 1)
            program = test.program(legacy)
            try:
                near(test.sample(program, 0, 1), (0.98, 1, 0.125), f"{name} legacy chrome reproduction")
                checks += 1
            finally:
                test.delete_program(program)
    finally:
        gl.close()
    print(f"Separate material-state adapter checks passed: {checks}; all three legacy variants reproduced chrome.")


if __name__ == "__main__":
    main()
