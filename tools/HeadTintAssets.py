#!/usr/bin/env python3
"""Generate shared head shader profiles and validate their authored resources."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import functools
import struct

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = Path(__file__).with_suffix('.json')
PROFILES = {
    'fs_head_legacy': (0, 0, 0, 0, 1),
    'fs_head_plain': (0, 0, 0, 0, 0),
    'fs_head_mapped': (1, 1, 0, 0, 0),
    'fs_head_hair': (1, 1, 0, 0, 1),
}
NATIVE_PROFILES = {'fs_plt_tinter'}
NATIVE_HEAD_RESETS = ('progFxCoat', 'smoothTintEdges', 'useNativePalette', 'useTexture1Alpha',
                      'useTexture9Alpha', 'restoreLeather2Shadows')


# Match shared tint shaders: biased engine environment reads must use isotropic LOD.
# Restore texture2D afterwards so the authored head mask keeps its own filtering.
ISOTROPIC_REFLECTION_BEGIN = '''#if __VERSION__ >= 130
vec4 IsotropicTexture2D(sampler2D textureUnit, vec2 coords)
{
    return texture(textureUnit, coords);
}

vec4 IsotropicTexture2D(sampler2D textureUnit, vec2 coords, float lodBias)
{
    vec2 texels = coords * vec2(textureSize(textureUnit, 0));
    float rho = max(length(dFdx(texels)), length(dFdy(texels)));
    return textureLod(textureUnit, coords, log2(max(rho, 1e-8)) + lodBias);
}
#undef texture2D
#define texture2D IsotropicTexture2D
#endif
'''
ISOTROPIC_REFLECTION_END = '''#if __VERSION__ >= 130
#undef texture2D
#define texture2D texture
#endif
'''


def shader_source(profile: str) -> str:
    normal, specular, roughness, emission, environment = PROFILES[profile]
    return f'''// Shared head lighting profile; material parameters select authored effects.
#define SHADER_TYPE 2
#define LIGHTING 1
#define FOG 1
#define KEYHOLING 1
#define NORMAL_MAP {normal}
#define SPECULAR_MAP {specular}
#define ROUGHNESS_MAP {roughness}
#define HEIGHT_MAP 0
#define SELF_ILLUMINATION_MAP {emission}
#define ENVIRONMENT_MAP {environment}
#ifdef MOBILE
#ifdef GL_OES_standard_derivatives
#extension GL_OES_standard_derivatives : enable
#endif
#endif
{ISOTROPIC_REFLECTION_BEGIN if environment else ''}#include "inc_standard"
{ISOTROPIC_REFLECTION_END if environment else ''}#include "inc_hd_tint"
void main() {{ RenderHeadTint(); }}
'''


def material_source(entry: dict) -> str:
    # Explicit defaults prevent a parameter from leaking from the previous MTR
    # when the client reuses a linked shader program.
    parameters = feature_defaults() | entry['parameters']
    if entry['shader'] in NATIVE_PROFILES:
        if any(feature_defaults().get(name) != value for name, value in entry['parameters'].items()):
            raise ValueError('Native head materials cannot discard authored head effects')
        declarations = []
        for line in entry['declarations']:
            if line.startswith(('texture4 ', 'texture8 ')):
                if line.split()[1] != 'null':
                    raise ValueError('Native head coating slot already has an authored texture')
                continue
            declarations.append(line)
        # These native programs are shared with equipment. Reset every optional
        # material control instead of inheriting another material's uniforms.
        return '\n'.join(declarations + ['texture8 progfx_coat'] + [
            f'parameter float {name} 0' for name in NATIVE_HEAD_RESETS]) + '\n'
    # Slot 8 holds authored lip and detail maps. All head wrappers disable height maps.
    declarations = []
    for line in entry['declarations']:
        if line.startswith('texture4 '):
            if line.split()[1] != 'null':
                raise ValueError('Head coating slot 4 already has an authored texture')
            continue
        declarations.append(line)
    lines = declarations + ['texture4 progfx_coat'] + [
        f'parameter float {name} {value:.12g}' for name, value in sorted(parameters.items())
    ]
    return '\n'.join(lines) + '\n'


def feature_defaults() -> dict[str, float]:
    source = (ROOT / 'sw_shader' / 'inc_hd_tint.shd').read_text()
    return {name: float(value) for name, value in
            re.findall(r'uniform float (\w+) = ([-\d.]+);', source)
            if not name.startswith('row')}


def authored_digest(path: Path) -> str:
    data = path.read_bytes()
    if path.suffix.lower() in ('.txi', '.mtr'):
        # Git checks these text resources out as CRLF on Windows. Their
        # canonical LF fingerprints must survive a fresh checkout.
        data = data.replace(b'\r\n', b'\n')
    return hashlib.sha256(data).hexdigest()






def dds_layout_errors(path: Path) -> list[str]:
    """Check complete authored mip chains as well as explicit base-only inputs."""
    data = path.read_bytes()
    if len(data) < 128 or data[:4] != b'DDS ' or data[84:88] not in (b'DXT1', b'DXT3', b'DXT5', b'ATI1', b'ATI2'):
        return [f'{path.name}: unsupported or truncated DDS']
    flags, height, width, linear_size, _, count = struct.unpack_from('<6I', data, 8)
    if min(width, height) < 1 or max(width, height) > 16384 or not flags & 0x20000:
        return [f'{path.name}: invalid DDS dimensions or ambiguous mip count']
    block_bytes = 8 if data[84:88] in (b'DXT1', b'ATI1') else 16
    full_count = max(width, height).bit_length()
    if count not in (1, full_count):
        return [f'{path.name}: incomplete authored mip chain']
    expected = sum(((max(1, width >> level)+3)//4) * ((max(1, height >> level)+3)//4) * block_bytes
                   for level in range(count))
    if len(data) != 128 + expected or linear_size != ((width+3)//4)*((height+3)//4)*block_bytes:
        return [f'{path.name}: DDS dimensions do not cover the complete block payload']
    txi = path.with_suffix('.txi')
    if count == 1 and (not txi.is_file() or 'mipmap 0' not in txi.read_text().lower()):
        return [f'{path.name}: base-only DDS requires mipmap 0']
    return []


def load_manifest() -> dict:
    return json.loads(MANIFEST.read_text(encoding='utf-8'))


@functools.lru_cache(maxsize=1)
def catalog(root: Path = ROOT) -> dict:
    """Allow the general tint generator to preserve the separately authored heads."""
    path = root / 'tools' / 'HeadTintAssets.json'
    return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {
        'models': [], 'materials': {}, 'catalogRows': [], 'textures': {}, 'auxiliary': {},
        'compatibility': {'models': {}, 'rows': []}}


def owned_paths(root: Path = ROOT) -> set[Path]:
    manifest = catalog(root)
    return {root / relative for relative in set(manifest['textures']) | set(manifest.get('auxiliary', {}))}


def model_rows(root: Path = ROOT) -> list[tuple[str, str, list[int]]]:
    manifest = catalog(root)
    return [(model, material, [int(v) for v in layers.split(',')])
            for model, material, layers in manifest['catalogRows'] + manifest.get('compatibility', {}).get('rows', [])]


def palette_defaults_source(manifest: dict) -> str:
    rows = manifest.get('colorDefaults', [])
    return ('2DA V2.0\n\n  MODEL MATERIAL LAYER COLOR\n' +
            ''.join(f'{index} {model} {material} {layer} {color}\n'
                    for index, (model, material, layer, color) in enumerate(rows)))



def texture_resref_errors(manifest: dict, resource_blobs: dict | None = None) -> list[str]:
    """A texture name must have one payload across all configured HAKs."""
    names = {Path(path).stem.lower() for path in manifest.get('textures', {})}
    entries = (resource_blobs if resource_blobs is not None else
               {path: entry['sha256'] for path, entry in manifest.get('textures', {}).items()})
    resources = {}
    errors = []
    for relative, digest in entries.items():
        path = Path(relative)
        name = path.stem.lower()
        if name not in names or path.suffix.lower() not in ('.dds', '.txi'):
            continue
        key = name, path.suffix.lower()
        previous = resources.setdefault(key, (relative, digest))
        if previous[1] != digest:
            errors.append(f'{name}: conflicting authored texture payloads in {previous[0]} and {relative}')
    return errors


def compatibility_channel_errors(manifest: dict) -> list[str]:
    material_layers: dict[str, set[str]] = {}
    for _, material, layers in manifest['catalogRows']:
        material_layers.setdefault(material, set()).add(layers)
    return [f'{model}: compatibility channels differ from replacement material {material}'
            for model, material, layers in manifest.get('compatibility', {}).get('rows', [])
            if layers not in material_layers.get(material, set())]


def constant_layer_errors(manifest: dict) -> list[str]:
    """Only single-category shade maps may omit the category channel."""
    textures = {Path(path).stem.lower(): entry for path, entry in manifest.get('textures', {}).items()}
    errors = []
    for path, entry in manifest.get('textures', {}).items():
        layer = entry.get('constantLayer')
        if entry.get('role') == 'tint' and entry.get('codec') == 'BC4':
            if type(layer) is not int or not 0 <= layer <= 9:
                errors.append(f'{path}: BC4 tint requires an integer constantLayer from 0 to 9')
        elif layer is not None:
            errors.append(f'{path}: constantLayer is only valid for BC4 tint maps')
    for name, material in manifest.get('materials', {}).items():
        bindings = dict(line.split() for line in material['declarations'] if line.startswith('texture'))
        texture = textures.get(bindings.get('texture7', '').lower(), {})
        expected = texture.get('constantLayer', -1)
        actual = material['parameters'].get('constantTintLayer', -1)
        if actual != expected or (expected != -1 and material['shader'] in NATIVE_PROFILES):
            errors.append(f'{name}: constantTintLayer differs from its shade-map category')
    return errors


def texture_dimension_errors(manifest: dict) -> list[str]:
    """Keep power-of-two policy, with the owner's explicit 316-only 768 exception."""
    consumers = {}
    rows = manifest.get('catalogRows', []) + manifest.get('compatibility', {}).get('rows', [])
    for model, material, _ in rows:
        for line in manifest['materials'][material]['declarations']:
            parts = line.split()
            if len(parts) == 2 and parts[0].startswith('texture'):
                consumers.setdefault(parts[1].lower(), set()).add(model)
    errors = []
    for relative, entry in manifest.get('textures', {}).items():
        size = entry['size']
        irregular = any(side < 1 or side & (side - 1) for side in size)
        exception = entry.get('dimensionException')
        allowed = (exception == 'pfh0_head316' and size == [768, 768]
                   and consumers.get(Path(relative).stem.lower()) == {'pfh0_head316'})
        if irregular and not allowed:
            errors.append(f'{relative}: texture dimensions must be powers of two or the explicit 316-only 768 exception')
        elif exception is not None and not allowed:
            errors.append(f'{relative}: stale or shared 316 texture-dimension exception')
    return errors


def validate() -> list[str]:
    from CheckDyeAppearance import file_blobs
    from ModelLodAssets import directories
    manifest = load_manifest()
    folders = {path.relative_to(ROOT).as_posix() for path in directories(ROOT)}
    resources = {path: blob for path, blob in file_blobs().items()
                 if Path(path).parent.as_posix() in folders}
    errors = texture_resref_errors(manifest, resources)
    errors.extend(constant_layer_errors(manifest))
    errors.extend(texture_dimension_errors(manifest))
    errors.extend(compatibility_channel_errors(manifest))
    palette_path = ROOT / 'sw_2da/headtintdefs.2da'
    if not palette_path.is_file() or palette_path.read_text() != palette_defaults_source(manifest):
        errors.append('headtintdefs.2da: authored head palette defaults differ')
    seen_defaults = set()
    for model, material, layer, color in manifest.get('colorDefaults', []):
        key = model, material, layer
        bindings = [layers for name, mat, layers in manifest['catalogRows']
                    if name == model and mat == material]
        if (key in seen_defaults or not re.fullmatch(r'p[fm][heodz]0_head\d{3}', model)
                or layer not in (2, 3, 4, 5, 6, 7)
                or not (0 <= color < 176 or color & ~0xFFFFFF == 0x1000000)
                or not any(str(layer) in layers.split(',') for layers in bindings)):
            errors.append(f'{key}: invalid or duplicate authored head palette default')
        seen_defaults.add(key)
    defaults = feature_defaults()
    for profile in PROFILES:
        path = ROOT / 'sw_shader' / (profile + '.shd')
        if not path.is_file() or path.read_text() != shader_source(profile):
            errors.append(f'{path.name}: stale shared head shader profile')
    for name, entry in manifest['materials'].items():
        unknown = set(entry['parameters']) - set(defaults)
        if unknown:
            errors.append(f'{name}: unknown head parameters {sorted(unknown)}')
        if entry['shader'] not in PROFILES and entry['shader'] not in NATIVE_PROFILES:
            errors.append(f'{name}: unknown head lighting profile')
        declared = [line.split()[1] for line in entry['declarations']
                    if line.split()[0].lower() == 'customshaderfs']
        if declared != [entry['shader']]:
            errors.append(f'{name}: declared fragment shader does not match its head lighting profile')
        if 'texture10 plt_palette' not in entry['declarations']:
            errors.append(f'{name}: head materials must reuse the shared native palette')
        has_metal = any(material == name and {2, 3} & {int(layer) for layer in layers.split(',')}
                        for _, material, layers in manifest['catalogRows'])
        if has_metal and any(line.startswith(('texture2 ', 'texture3 ')) and line.split()[1] != 'null'
                             for line in entry['declarations']):
            errors.append(f'{name}: dyed metal must retain palette specular and roughness')
        if has_metal and entry['shader'] in PROFILES and '#define ENVIRONMENT_MAP 1' not in shader_source(entry['shader']):
            errors.append(f'{name}: dyed metal needs a palette-reflectance lighting profile')
        if entry['shader'] in NATIVE_PROFILES and any(defaults.get(key) != value for key, value in entry['parameters'].items()):
            errors.append(f'{name}: native profile cannot discard authored head effects')
        path = ROOT / 'sw_tint_mtr' / (name + '.mtr')
        if not path.is_file() or path.read_text() != material_source(entry):
            errors.append(f'{name}: stale head material profile')
    for relative, entry in manifest.get('textures', {}).items():
        path = ROOT / relative
        if not path.is_file():
            errors.append(f'{relative}: missing authored head texture')
        elif hashlib.sha256(path.read_bytes()).hexdigest() != entry['sha256']:
            errors.append(f'{relative}: authored head texture checksum differs')
        else:
            with Image.open(path) as image:
                if list(image.size) != entry['size']:
                    errors.append(f'{relative}: authored texture dimensions differ')
                if entry.get('codec') == 'BC3' and image.convert('RGBA').getchannel('A').getextrema()[0] == image.convert('RGBA').getchannel('A').getextrema()[1]:
                    errors.append(f'{relative}: DXT5 wastes alpha on an opaque or constant-alpha map')
            role = entry.get('role')
            allowed = {'normal': {'BC5'}, 'specular': {'BC1', 'BC4'},
                       'roughness': {'BC4'}, 'mask': {'BC4', 'BC5'},
                       'tint': {'BC4', 'BC5'}, 'categoryMask': {'BC5'},
                       'color': {'BC1', 'BC3'}}
            if role not in allowed or entry.get('codec') not in allowed[role]:
                errors.append(f'{relative}: texture codec does not match its shader role')
            if role == 'normal' and max(entry['size']) > 512:
                errors.append(f'{relative}: head normal map exceeds 512 pixels')
            if path.stat().st_size > 1572864:
                errors.append(f'{relative}: exceeds the 1.5 MiB head texture budget')
            if path.suffix != '.dds':
                errors.append(f'{relative}: authored head textures must use DDS')
            if path.suffix == '.dds':
                errors.extend(dds_layout_errors(path))
                data = path.read_bytes()
                codecs = {'BC1': b'DXT1', 'BC3': b'DXT5', 'BC4': b'ATI1', 'BC5': b'ATI2'}
                if data[84:88] != codecs.get(entry.get('codec')):
                    errors.append(f'{relative}: DDS FourCC differs from its recorded codec')
                levels = struct.unpack_from('<I', data, 28)[0]
                expected_levels = 1 if role in ('tint', 'categoryMask') else max(entry['size']).bit_length()
                if levels != expected_levels or levels != entry.get('mipLevels'):
                    errors.append(f'{relative}: mip chain does not match its shader role')
    for relative, digest in manifest.get('auxiliary', {}).items():
        path = ROOT / relative
        if not path.is_file() or authored_digest(path) != digest:
            errors.append(f'{relative}: authored head resource checksum differs')
    for relative, digest in manifest.get('staticMaterials', {}).items():
        path = ROOT / relative
        if not path.is_file() or authored_digest(path) != digest:
            errors.append(f'{relative}: authored static material checksum differs')
    rows = []
    for line in (ROOT / 'sw_2da' / 'tintmap.2da').read_text().splitlines()[3:]:
        fields = line.split()
        if len(fields) == 4 and fields[1].lower() in manifest['models']:
            rows.append(fields[1:])
    if rows != manifest['catalogRows']:
        errors.append('Head model/material/channel catalog differs from tintmap.2da')
    compatibility = manifest.get('compatibility', {'models': {}, 'rows': []})
    current_compatibility = [line.split()[1:] for line in
        (ROOT / 'sw_2da/tintmap.2da').read_text().splitlines()[3:]
        if len(line.split()) == 4 and line.split()[1] in compatibility['models']]
    if current_compatibility != compatibility['rows']:
        errors.append('Existing phenotype-2 compatibility rows changed')
    for model in manifest['models']:
        model_path = ROOT / 'sw_pt_head' / (model + '.mdl')
        if not model_path.is_file():
            errors.append(f'{model}: missing catalog head model')
        elif hashlib.sha256(model_path.read_bytes()).hexdigest() != manifest['modelHashes'][model]:
            errors.append(f'{model}: compiled head geometry differs from the approved catalog')
    import GenerateTintMapAssets as tint
    from ModelLodAssets import ModelPath
    for model, limit in manifest.get('modelBudgets', {}).items():
        path = ROOT / 'sw_pt_head' / (model + '.mdl')
        data = path.read_bytes()
        fields = tint.read_binary_model_material_fields(path, data)
        triangles = sum(struct.unpack_from('<I', data, texture_offset - tint.MESH_TEXTURE0_OFFSET + 12)[0]
                        for texture_offset, _, _, _ in fields)
        if not re.fullmatch(r'p[fm][heodz]0_head\d{3}', model) or triangles > limit or limit > 30000:
            errors.append(f'{model}: {triangles} triangles exceeds the playable head budget of {limit}')
    for model, digest in compatibility['models'].items():
        path = ModelPath(ROOT / 'sw_pt_head' / (model + '.mdl'))
        if not re.fullmatch(r'p[fm][a-z]2_head\d{3}', model) or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            errors.append(f'{model}: existing compatibility model differs')
    for model, material, _ in compatibility['rows']:
        path = ModelPath(ROOT / 'sw_pt_head' / (model + '.mdl'))
        if material not in manifest['materials'] or material not in {name for _, name in tint.read_model_material_bindings(path)}:
            errors.append(f'{model}: existing explicit compatibility binding differs for {material}')
    bindings = {model: {material or texture for texture, material in
                       tint.read_model_material_bindings(ROOT / 'sw_pt_head' / (model + '.mdl'))}
                for model in manifest['models'] if (ROOT / 'sw_pt_head' / (model + '.mdl')).is_file()}
    for model, material, _ in model_rows():
        if model in bindings and material not in bindings[model]:
            errors.append(f'{model}: model cannot address head material {material}')
    resources = {'null'} | {Path(path).stem.lower() for path in resources
                            if Path(path).suffix.lower() in ('.dds', '.tga')}
    for name, entry in manifest['materials'].items():
        for texture in re.findall(r'^texture\d+\s+(\S+)', material_source(entry), re.M):
            if texture.lower() not in resources:
                errors.append(f'{name}: missing head texture {texture}')
    return errors


def generate() -> None:
    for profile in PROFILES:
        (ROOT / 'sw_shader' / (profile + '.shd')).write_text(shader_source(profile), encoding='ascii', newline='\n')
    manifest = load_manifest()
    (ROOT / 'sw_2da/headtintdefs.2da').write_text(palette_defaults_source(manifest), encoding='ascii', newline='\n')
    for name, entry in manifest['materials'].items():
        (ROOT / 'sw_tint_mtr' / (name + '.mtr')).write_text(material_source(entry), encoding='ascii', newline='\n')
    for relative, text in manifest.get('auxiliaryText', {}).items():
        (ROOT / relative).write_text(text, encoding='ascii', newline='\n')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--apply', action='store_true')
    action.add_argument('--check', action='store_true')
    args = parser.parse_args()
    if args.apply:
        generate()
    errors = validate()
    for error in errors:
        print(error)
    if errors:
        raise SystemExit(1)
    manifest = load_manifest()
    print(f"Head assets verified: {len(PROFILES)} lighting profiles, {len(manifest['materials'])} material profiles.")


if __name__ == '__main__':
    main()
