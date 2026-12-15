"""A replaced creature model keeps the skeleton and clips of the model it replaces.

A creature's walk, attack and death live in its skeleton and its clips. Generated
replacement models shipped on rigs of their own (every joint under the root,
bones missing, clips without a `hit` event), and those creatures hobbled, slid
and stopped swinging. This check compares every creature model that is changed
against the base branch with the file it replaces there, and fails when the new
model

- drops a bone, or hangs one under another parent,
- drops a clip, or a clip loses an event (`hit`, `snd_footstep`) or no longer
  moves any bone,
- changes its supermodel, which changes every clip the model inherits.

A bone is a node that a clip moves or a skin is weighted to, and every node
above one. Mesh nodes that are not bones may be renamed, added or removed, and
bones and clips may be added. A model with a supermodel inherits clips that
this check cannot see, and those clips drive nodes by name, so there every node
except a skin mesh counts as a bone.

When the skeleton or the clips cannot be kept, record why in
`CreatureRigChanges.json`:

    "c_name": {"replaces": "<sha256 the check prints>", "reason": "why"}

`replaces` is the hash of the replaced file, so the entry covers that one
replacement and nothing later. An entry that is not needed fails.

    python -B tools/CheckCreatureRigKept.py
    python -B tools/CheckCreatureRigKept.py --model c_name --against <commit>

The second form compares the working model with the one in any older commit,
for a creature whose original skeleton sits further back in the history.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import subprocess
import sys
from pathlib import Path

from CheckCreatureGroundContact import BASES, HAKS, Model, base_ref

FOLDER = "sw_cr_creature"
MANIFEST = Path(__file__).with_name("CreatureRigChanges.json")
GUIDE = "SWLOR.Game.Server/Readmes/CreatureModels.md"
# Names shown per finding before the rest are counted.
SHOWN = 8


def with_ancestors(names: set[str], nodes: dict[str, str | None]) -> set[str]:
    """The named nodes and every node above them."""
    out: set[str] = set()
    for name in names:
        while name is not None and name in nodes and name not in out:
            out.add(name)
            name = nodes[name]
    return out


def bones(moved: set[str], nodes: dict[str, str | None], skins: set[str], supermodel: str) -> set[str]:
    """The nodes a replacement must keep: those a clip moves or a skin is weighted to, and every node above one.
    Inherited clips drive nodes by name and are not in the file, so with a supermodel every node but a skin mesh counts."""
    if supermodel != "null":
        moved = moved | (set(nodes) - skins)
    return with_ancestors(moved & set(nodes), nodes)


def compiled_rig(model: Model) -> dict:
    """The skeleton, clips and supermodel of a compiled model."""
    data = model.data
    nodes = {name: node["parent"] for name, node in model.nodes.items()}
    moved: set[str] = set()
    clips: dict[str, dict] = {}
    animations, count = model.uint(132), model.uint(136)
    for index in range(count):
        animation = 12 + model.uint(12 + animations + index * 4)
        name = data[animation + 8:animation + 72].split(b"\0", 1)[0].decode("ascii", "replace").lower()
        events, total = model.uint(animation + 184), model.uint(animation + 188)
        names = {data[12 + events + item * 36 + 4:12 + events + item * 36 + 36].split(b"\0", 1)[0].decode("ascii", "replace").lower()
                 for item in range(total)}
        tracks = set(model.clips[name]["tracks"]) & set(nodes)
        moved |= tracks
        clips.setdefault(name, {"events": names, "moves": bool(tracks)})
    skins: set[str] = set()
    for mesh in model.meshes:
        if mesh["bones"] is not None:
            names, refs, weights = mesh["bones"]
            skins.add(mesh["name"])
            moved |= {names[bone] for bone in set(refs[weights > 0].tolist())} & set(nodes)
    supermodel = data[180:244].split(b"\0", 1)[0].decode("ascii", "replace").lower() or "null"
    return {"nodes": nodes, "bones": bones(moved, nodes, skins, supermodel), "clips": clips, "supermodel": supermodel}


def ascii_rig(text: str) -> dict:
    """The skeleton, clips and supermodel of an ASCII model source."""
    nodes: dict[str, str | None] = {}
    moved: set[str] = set()
    skins: set[str] = set()
    clips: dict[str, dict] = {}
    supermodel = "null"
    clip = node = None
    weights = 0
    for line in text.splitlines():
        words = line.split()
        if not words or words[0].startswith("#"):
            continue
        key = words[0].lower()
        if weights:
            weights -= 1
            moved.update(word.lower() for word in words[0::2])
        elif key == "setsupermodel" and len(words) > 2:
            supermodel = words[2].lower()
        elif key == "newanim" and len(words) > 1:
            clip = clips.setdefault(words[1].lower(), {"events": set(), "moves": False})
        elif key == "doneanim":
            clip = None
        elif key == "event" and clip is not None and len(words) > 2:
            clip["events"].add(words[2].lower())
        elif key == "node" and len(words) > 2:
            node = words[2].lower()
            if clip is None and words[1].lower() == "skin":
                skins.add(node)
        elif key == "endnode":
            node = None
        elif node is None:
            continue
        elif key == "parent" and clip is None and len(words) > 1:
            nodes.setdefault(node, None if words[1].lower() == "null" else words[1].lower())
        elif key == "weights" and clip is None and len(words) > 1 and words[1].isdigit():
            weights = int(words[1])
        elif clip is not None and key in ("position", "orientation", "positionkey", "orientationkey"):
            clip.setdefault("tracks", set()).add(node)
    for entry in clips.values():
        tracks = entry.pop("tracks", set()) & set(nodes)
        entry["moves"] = bool(tracks)
        moved |= tracks
    return {"nodes": nodes, "bones": bones(moved, nodes, skins, supermodel), "clips": clips, "supermodel": supermodel}


def read_rig(data: bytes) -> dict:
    if data[:4] == b"\0\0\0\0":
        return compiled_rig(Model(data))
    return ascii_rig(data.decode("latin-1"))


def listing(items: list[str]) -> str:
    return ", ".join(items[:SHOWN]) + (f" and {len(items) - SHOWN} more" if len(items) > SHOWN else "")


def lost(original: dict, new: dict) -> list[str]:
    """What the new model no longer has of the original's skeleton and clips; empty when everything is kept."""
    out: list[str] = []
    bones = sorted(original["bones"])
    missing = [bone for bone in bones if bone not in new["nodes"]]
    if missing:
        out.append(f"drops {len(missing)} of the {len(bones)} bones of the model it replaces: {listing(missing)}")
    moved = [f"{bone} (under {new['nodes'][bone] or 'nothing'}, was under {original['nodes'][bone] or 'nothing'})"
             for bone in bones if bone in new["nodes"] and new["nodes"][bone] != original["nodes"][bone]]
    if moved:
        out.append(f"hangs {len(moved)} bones under another parent: {listing(moved)}")
    clips = sorted(original["clips"])
    missing = [clip for clip in clips if clip not in new["clips"]]
    if missing:
        out.append(f"drops {len(missing)} of the {len(clips)} clips of the model it replaces: {listing(missing)}")
    kept = [clip for clip in clips if clip in new["clips"]]
    events = [f"{clip} ({', '.join(sorted(original['clips'][clip]['events'] - new['clips'][clip]['events']))})"
              for clip in kept if original["clips"][clip]["events"] - new["clips"][clip]["events"]]
    if events:
        out.append(f"{len(events)} clips lost events: {listing(events)}")
    still = [clip for clip in kept if original["clips"][clip]["moves"] and not new["clips"][clip]["moves"]]
    if still:
        out.append(f"{len(still)} clips no longer move any bone: {listing(still)}")
    if original["supermodel"] != new["supermodel"]:
        out.append(f"supermodel changed from {original['supermodel']} to {new['supermodel']}, which changes every clip it inherits")
    return out


def compare(original: bytes, new: bytes) -> list[str]:
    """`lost` for two model files; a file that cannot be read is a finding, since nothing was compared."""
    rigs = []
    for label, data in (("the model it replaces", original), ("the new model", new)):
        try:
            rigs.append(read_rig(data))
        except (ValueError, struct.error, IndexError, KeyError) as error:
            return [f"cannot read {label}, so its skeleton and clips were not compared: {error}"]
    return lost(*rigs)


def judge(name: str, original: bytes, new: bytes, entry: dict | None) -> list[str]:
    """The problems of one replaced model, after its entry in the manifest."""
    found = compare(original, new)
    digest = hashlib.sha256(original).hexdigest()
    if entry is None:
        if not found:
            return []
        return [f"{name}: {item}" for item in found] + [
            f"{name}: keep the skeleton and clips of the model it replaces ({GUIDE}), or record why not in {MANIFEST.name}: "
            f'"{name}": {{"replaces": "{digest}", "reason": "..."}}']
    if malformed({name: entry}):
        return [f"{name}: {item}" for item in found]
    if entry.get("replaces") != digest:
        if not found:
            return []
        return [f"{name}: {item}" for item in found] + [
            f"{name}: its entry in {MANIFEST.name} covers another replacement; the file it replaces now is {digest}"]
    if not found:
        return [f"{name}: keeps the skeleton and clips of the model it replaces, so its entry in {MANIFEST.name} is not needed"]
    return []


def malformed(entries: dict) -> list[str]:
    """Entries of the manifest that do not name the replaced file and a reason."""
    out = []
    for name, entry in sorted(entries.items()):
        replaces = entry.get("replaces") if isinstance(entry, dict) else None
        reason = entry.get("reason") if isinstance(entry, dict) else None
        if not (isinstance(replaces, str) and len(replaces) == 64 and all(c in "0123456789abcdef" for c in replaces)
                and isinstance(reason, str) and reason.strip()):
            out.append(f'{name}: its entry in {MANIFEST.name} needs "replaces" (the sha256 the check prints) and a "reason"')
    return out


def git(*arguments: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(HAKS), *arguments], capture_output=True)


def changed_paths(diff: list[str], status: list[str]) -> list[str]:
    """Model paths from `git diff --name-only` lines and `git status --porcelain` lines, deleted files left out."""
    paths = list(diff)
    for line in status:
        if line[:2].strip() and "D" not in line[:2]:
            paths.append(line[3:].split(" -> ")[-1].strip().strip('"'))
    return sorted({path for path in paths if path.lower().endswith(".mdl")})


def replaced_models(base: str) -> tuple[str, list[str]]:
    """The commit the branch left the base at, and the creature models changed since, committed or not."""
    fork = git("merge-base", base, "HEAD")
    if fork.returncode:
        raise SystemExit(f"git merge-base {base} HEAD failed: {fork.stderr.decode(errors='replace').strip()}")
    commit = fork.stdout.decode().strip()
    outputs = []
    for arguments in (["diff", "--name-only", "--diff-filter=AMRC", commit, "HEAD", "--", FOLDER],
                      ["status", "--porcelain", "--", FOLDER]):
        result = git(*arguments)
        if result.returncode:
            raise SystemExit(f"git {' '.join(arguments[:2])} failed: {result.stderr.decode(errors='replace').strip()}")
        outputs.append(result.stdout.decode(errors="replace").splitlines())
    return commit, changed_paths(*outputs)


def file_at(commit: str, path: str) -> bytes | None:
    """A file as a commit holds it; None when the commit has no such file."""
    result = git("show", f"{commit}:{path}")
    return None if result.returncode else result.stdout


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--base", help="branch the changed models are compared against (default: origin/master, or the first usual base found)")
    parser.add_argument("--model", help="compare only this model, with --against")
    parser.add_argument("--against", help="with --model: the commit that holds the model to compare with")
    args = parser.parse_args()
    if bool(args.model) != bool(args.against):
        parser.error("--model and --against go together")
    if args.model:
        path = f"{FOLDER}/{args.model.lower()}.mdl"
        original = file_at(args.against, path)
        if original is None or not (HAKS / path).exists():
            print(f"{path} is missing from {args.against if original is None else 'the working tree'}")
            return 1
        found = compare(original, (HAKS / path).read_bytes())
        for item in found:
            print(f"{args.model.lower()}: {item}")
        print(f"{args.model.lower()} compared with {args.against}: {len(found)} problems")
        return 1 if found else 0
    base = base_ref(args.base)
    if base is None:
        print(f"no base branch to compare against ({args.base or ', '.join(BASES)} not found): pass --base <ref>")
        return 1
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    entries = {name.lower(): entry for name, entry in manifest["models"].items()}
    commit, paths = replaced_models(base)
    problems: list[str] = malformed(entries)
    compared = 0
    for path in paths:
        original = file_at(commit, path)
        if original is None or not (HAKS / path).exists():
            continue
        new = (HAKS / path).read_bytes()
        if new == original:
            continue
        compared += 1
        name = Path(path).stem.lower()
        problems += judge(name, original, new, entries.get(name))
    for problem in problems:
        print(problem)
    print(f"{compared} changed creature models compared with the models they replace, {len(problems)} problems")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
