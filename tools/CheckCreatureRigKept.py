"""A replaced creature model keeps the skeleton and clips of the model it replaces.

A creature's walk, attack and death live in its skeleton and its clips. Generated
replacement models shipped on rigs of their own (every joint under the root,
bones missing, clips without a `hit` event), and those creatures hobbled, slid
and stopped swinging. This check compares every creature model that is changed
against the base branch with the file it replaces there, and fails when the new
model

- drops a bone, or hangs one under another parent,
- drops a clip, or a clip loses an event (`hit`, `snd_footstep`; two `hit`
  events cut to one count), no longer moves any bone, or no longer holds any
  bone in a pose,
- changes its supermodel, which changes every clip the model inherits.

A bone is a node that a clip moves or a skin is weighted to, and every node
above one. Mesh nodes that are not bones may be renamed, added or removed, and
bones and clips may be added. A model with a supermodel inherits clips that
this check cannot see, and those clips drive nodes by name, so there every node
except a skin mesh counts as a bone.

A renamed model is compared with the file it was renamed from. A creature
whose `appearance.2da` row is pointed at another model file is compared with
the model the row showed before: to a player that is the same creature
replaced. A model in another folder is compared as well when a creature model
inherits its clips from it, directly or through other supermodels: changing
that file changes every creature under it.

Two baselines are used. On a branch it is the commit the branch left the base
branch at, so a pull request is checked before it merges. `BuildHaks.cmd` also
marks the commit of every hak build that succeeds (`--built`), and the next
build compares with that mark, so a replacement that merged unchecked still
stops the build that would ship it. A model that changed more than once since
a baseline is checked commit by commit, each with the entries of its own
commit.

When the skeleton or the clips cannot be kept, record why in
`CreatureRigChanges.json`:

    "c_name": {"replaces": "<sha256 the check prints>", "allows": ["events"], "reason": "why"}

`replaces` is the hash of the replaced file (a list, when a model replaces
more than one), so the entry covers that one replacement and nothing later. `allows` names the kinds of change the reason
covers (`bones`, `parents`, `clips`, `events`, `motion`, `supermodel`,
`unreadable`), so an entry for a lost sound event does not excuse a dropped
skeleton. A kind that is allowed and not needed fails.

    python -B tools/CheckCreatureRigKept.py
    python -B tools/CheckCreatureRigKept.py --model c_name --against <commit>
    python -B tools/CheckCreatureRigKept.py --built

The second form compares the working model with the one in any older commit,
for a creature whose original skeleton sits further back in the history.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import struct
import subprocess
import sys
from collections import Counter
from pathlib import Path

from CheckCreatureGroundContact import BASES, HAKS, Model, base_ref

FOLDER = "sw_cr_creature"
MANIFEST = Path(__file__).with_name("CreatureRigChanges.json")
GUIDE = "SWLOR.Game.Server/Readmes/CreatureModels.md"
# The kinds of change an entry of the manifest can allow, in the order the check reports them.
KINDS = ("unreadable", "bones", "parents", "clips", "events", "motion", "supermodel")
# Names shown per finding before the rest are counted.
SHOWN = 8
# Every model file of the checkout, whatever the case of its extension.
MODELS = ":(icase)*.mdl"
APPEARANCE = "sw_2da/appearance.2da"
# The commit of the last hak build that succeeded in this checkout; BuildHaks.cmd moves it with --built.
# A ref under refs/worktree belongs to one working tree, so sessions in other worktrees do not move it.
BUILD_REF = "refs/worktree/hak-build"
# An ASCII model names its supermodel in its first lines; this much of the file is read to find it.
HEADER = 8192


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
        names = Counter(data[12 + events + item * 36 + 4:12 + events + item * 36 + 36].split(b"\0", 1)[0].decode("ascii", "replace").lower()
                        for item in range(total))
        tracks = {node: track for node, track in model.clips[name]["tracks"].items() if node in nodes}
        keyed = [node for node, track in tracks.items()
                 if any(track.get(kind) is not None and len(track[kind][0]) > 1 for kind in ("position", "rotation"))]
        moved |= set(tracks)
        clips.setdefault(name, {"events": names, "posed": bool(tracks), "moves": bool(keyed)})
    skins: set[str] = set()
    for mesh in model.meshes:
        if mesh["bones"] is not None:
            names, refs, weights = mesh["bones"]
            skins.add(mesh["name"])
            moved |= {names[bone] for bone in set(refs[weights > 0].tolist())} & set(nodes)
    supermodel = supermodel_of(data)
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
    # [node, rows] while the rows of a key list written without a count are read, up to its `endlist`
    listed: list | None = None
    for line in text.splitlines():
        words = line.split()
        if not words or words[0].startswith("#"):
            continue
        key = words[0].lower()
        if weights:
            weights -= 1
            moved.update(word.lower() for word in words[0::2])
        elif listed is not None:
            if key != "endlist":
                listed[1] += 1
                continue
            if listed[1] > 1 and clip is not None:
                clip["keyed"].add(listed[0])
            listed = None
        elif key == "setsupermodel" and len(words) > 2:
            supermodel = words[2].lower()
        elif key == "newanim" and len(words) > 1:
            clip = clips.setdefault(words[1].lower(), {"events": Counter(), "held": set(), "keyed": set()})
        elif key == "doneanim":
            clip = None
        elif key == "event" and clip is not None and len(words) > 2:
            clip["events"][words[2].lower()] += 1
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
        elif clip is not None and key in ("position", "orientation"):
            # one fixed value: the clip holds the node there, it does not move it
            clip["held"].add(node)
        elif clip is not None and key in ("positionkey", "orientationkey"):
            clip["held"].add(node)
            if len(words) > 1 and words[1].isdigit():
                if int(words[1]) > 1:
                    clip["keyed"].add(node)
            else:
                listed = [node, 0]
    for name, entry in clips.items():
        held, keyed = entry["held"] & set(nodes), entry["keyed"] & set(nodes)
        moved |= held
        clips[name] = {"events": entry["events"], "posed": bool(held), "moves": bool(keyed)}
    return {"nodes": nodes, "bones": bones(moved, nodes, skins, supermodel), "clips": clips, "supermodel": supermodel}


def supermodel_of(data: bytes) -> str:
    """The supermodel a model file names, `null` for none; only the start of the file is read."""
    if data[:4] == b"\0\0\0\0":
        return data[180:244].split(b"\0", 1)[0].decode("ascii", "replace").lower() or "null"
    for line in data[:HEADER].decode("latin-1").splitlines():
        words = line.split()
        if len(words) > 2 and words[0].lower() == "setsupermodel":
            return words[2].lower()
    return "null"


def read_rig(data: bytes) -> dict:
    if data[:4] == b"\0\0\0\0":
        return compiled_rig(Model(data))
    return ascii_rig(data.decode("latin-1"))


def listing(items: list[str]) -> str:
    return ", ".join(items[:SHOWN]) + (f" and {len(items) - SHOWN} more" if len(items) > SHOWN else "")


def lost(original: dict, new: dict) -> list[tuple[str, str]]:
    """What the new model no longer has of the original's skeleton and clips, each with its kind; empty when everything is kept."""
    out: list[tuple[str, str]] = []
    kept_bones = sorted(original["bones"])
    missing = [bone for bone in kept_bones if bone not in new["nodes"]]
    if missing:
        out.append(("bones", f"drops {len(missing)} of the {len(kept_bones)} bones of the model it replaces: {listing(missing)}"))
    moved = [f"{bone} (under {new['nodes'][bone] or 'nothing'}, was under {original['nodes'][bone] or 'nothing'})"
             for bone in kept_bones if bone in new["nodes"] and new["nodes"][bone] != original["nodes"][bone]]
    if moved:
        out.append(("parents", f"hangs {len(moved)} bones under another parent: {listing(moved)}"))
    clips = sorted(original["clips"])
    missing = [clip for clip in clips if clip not in new["clips"]]
    if missing:
        out.append(("clips", f"drops {len(missing)} of the {len(clips)} clips of the model it replaces: {listing(missing)}"))
    kept = [clip for clip in clips if clip in new["clips"]]
    events = []
    for clip in kept:
        # Counter subtraction keeps what the original has more of: an event that is gone, or one of two that is
        gone = original["clips"][clip]["events"] - new["clips"][clip]["events"]
        if gone:
            events.append(f"{clip} ({', '.join(name if count == 1 else f'{count} {name}' for name, count in sorted(gone.items()))})")
    if events:
        out.append(("events", f"{len(events)} clips lost events: {listing(events)}"))
    still = [clip for clip in kept if original["clips"][clip]["moves"] and not new["clips"][clip]["moves"]]
    if still:
        out.append(("motion", f"{len(still)} clips no longer move any bone: {listing(still)}"))
    loose = [clip for clip in kept if clip not in still and original["clips"][clip]["posed"] and not new["clips"][clip]["posed"]]
    if loose:
        out.append(("motion", f"{len(loose)} clips no longer hold any bone in a pose: {listing(loose)}"))
    if original["supermodel"] != new["supermodel"]:
        out.append(("supermodel", f"supermodel changed from {original['supermodel']} to {new['supermodel']}, which changes every clip it inherits"))
    return out


def compare(original: bytes, new: bytes) -> list[tuple[str, str]]:
    """`lost` for two model files; a file that cannot be read is a finding, since nothing was compared."""
    rigs = []
    for label, data in (("the model it replaces", original), ("the new model", new)):
        try:
            rigs.append(read_rig(data))
        except (ValueError, struct.error, IndexError, KeyError) as error:
            return [("unreadable", f"cannot read {label}, so its skeleton and clips were not compared: {error}")]
    return lost(*rigs)


def digests(entry: dict) -> list[str]:
    """The hashes an entry names under `replaces`: one, or a list when a model replaces more than one."""
    replaces = entry.get("replaces")
    return replaces if isinstance(replaces, list) else [replaces]


def malformed(entries: dict) -> list[str]:
    """Entries of the manifest that do not name the replaced file, the kinds of change allowed and a reason."""
    out = []
    for name, entry in sorted(entries.items()):
        replaces = digests(entry) if isinstance(entry, dict) else []
        allows = entry.get("allows") if isinstance(entry, dict) else None
        reason = entry.get("reason") if isinstance(entry, dict) else None
        if not (replaces and all(isinstance(item, str) and len(item) == 64 and all(c in "0123456789abcdef" for c in item) for item in replaces)
                and isinstance(allows, list) and allows and all(kind in KINDS for kind in allows) and len(set(allows)) == len(allows)
                and isinstance(reason, str) and reason.strip()):
            out.append(f'{name}: its entry in {MANIFEST.name} needs "replaces" (the sha256 the check prints), '
                       f'"allows" (some of {", ".join(KINDS)}) and a "reason"')
    return out


def judge(name: str, original: bytes, new: bytes, entry: dict | None, inherits: list[str] = (), replaced: str = "the model it replaces") -> list[str]:
    """The problems of one replaced model, after its entry in the manifest. `inherits` names the creature models
    that take their clips from it, when it is a supermodel; `replaced` says which model it is compared with."""
    found = compare(original, new)
    digest = hashlib.sha256(original).hexdigest()
    kinds = [kind for kind in KINDS if any(kind == item for item, _ in found)]
    under = [f"{name}: {len(inherits)} creature models inherit their clips from it: {listing(sorted(inherits))}"] if inherits else []
    wanted = (f'"{name}": {{"replaces": "{digest}", "allows": {json.dumps(kinds)}, "reason": "..."}}')
    texts = [f"{name}: {text.replace('the model it replaces', replaced)}" for _, text in found]
    if entry is None or malformed({name: entry}) or digest not in digests(entry):
        if not found:
            return []
        other = [] if entry is None or malformed({name: entry}) else [
            f"{name}: its entry in {MANIFEST.name} covers another replacement; the file it replaces now is {digest}"]
        return texts + under + other + [
            f"{name}: keep the skeleton and clips of {replaced} ({GUIDE}), or record why not in {MANIFEST.name}: {wanted}"]
    if not found:
        return [f"{name}: keeps the skeleton and clips of {replaced}, so its entry in {MANIFEST.name} is not needed"]
    refused = [f"{name}: {text.replace('the model it replaces', replaced)}" for kind, text in found if kind not in entry["allows"]]
    idle = [kind for kind in entry["allows"] if kind not in kinds]
    out = list(refused)
    if refused:
        out += under + [f"{name}: its entry in {MANIFEST.name} allows only {', '.join(entry['allows'])}; "
                        f"keep what it does not cover, or widen it with the reason: {wanted}"]
    if idle and len(digests(entry)) == 1:
        out.append(f"{name}: its entry in {MANIFEST.name} allows {', '.join(idle)}, which this replacement keeps; take that out")
    return out


def git(*arguments: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(HAKS), *arguments], capture_output=True)


def replaced_paths(diff: list[str], status: list[str]) -> dict[str, str]:
    """Each changed model path with the path it had on the base, from `git diff --name-status -M` lines and
    `git status --porcelain` lines. A renamed model maps to the path it was renamed from; deleted files are left out."""
    out: dict[str, str] = {}
    for line in diff:
        parts = line.split("\t")
        if len(parts) > 1 and parts[0][:1] in "AMR":
            out[parts[-1]] = parts[1] if parts[0][:1] == "R" and len(parts) == 3 else parts[-1]
    for line in status:
        code = line[:2]
        if not code.strip() or "D" in code:
            continue
        names = [name.strip().strip('"') for name in line[3:].split(" -> ")]
        source = names[0] if "R" in code and len(names) == 2 else names[-1]
        # a file renamed in the working tree after it was changed in a commit keeps the path that commit's diff gave
        out.setdefault(names[-1], out.get(source, source))
    return {path: source for path, source in sorted(out.items()) if path.lower().endswith(".mdl")}


def fork_point(base: str) -> str:
    """The commit this checkout left a base at."""
    fork = git("merge-base", base, "HEAD")
    if fork.returncode:
        raise SystemExit(f"git merge-base {base} HEAD failed: {fork.stderr.decode(errors='replace').strip()}")
    return fork.stdout.decode().strip()


def changed_models(commit: str) -> dict[str, str]:
    """Every model changed since a commit, committed or not, with the path it had there."""
    outputs = []
    for arguments in (["diff", "--name-status", "-M", "--diff-filter=AMR", commit, "HEAD", "--", MODELS],
                      ["status", "--porcelain", "--untracked-files=all", "--", MODELS]):
        result = git("-c", "core.quotepath=off", *arguments)
        if result.returncode:
            raise SystemExit(f"git {arguments[0]} failed: {result.stderr.decode(errors='replace').strip()}")
        outputs.append(result.stdout.decode(errors="replace").splitlines())
    return replaced_paths(*outputs)


def row_models(text: str) -> dict[str, str]:
    """The model each appearance.2da row shows (its RACE cell), by row number; rows without a model are left out."""
    lines = text.splitlines()
    if len(lines) < 3 or "RACE" not in lines[2].split():
        return {}
    race = lines[2].split().index("RACE") + 1
    out: dict[str, str] = {}
    for line in lines[3:]:
        try:
            cells = shlex.split(line)
        except ValueError:
            continue
        if len(cells) > race and cells[race] != "****":
            out[cells[0]] = cells[race].lower()
    return out


def repointed(before: dict[str, str], after: dict[str, str]) -> list[tuple[str, str]]:
    """(the model shown now, the model shown before) for every appearance row that was pointed at another model."""
    return sorted({(after[row], model) for row, model in before.items() if row in after and after[row] != model})


def entries_at(commit: str | None) -> dict:
    """The entries of the manifest, in the working tree or as a commit holds them (none when it has no manifest)."""
    if commit is None:
        text = MANIFEST.read_text(encoding="utf-8")
    else:
        data = file_at(commit, f"tools/{MANIFEST.name}")
        if data is None:
            return {}
        text = data.decode("utf-8")
    return {name.lower(): entry for name, entry in json.loads(text)["models"].items()}


def steps(commit: str, path: str, source: str) -> list[tuple[bytes, bytes, dict]]:
    """Each change of a model since a commit, oldest first: the file before it, the file after it and the entries
    of the manifest that went with it. The last step is the working tree when it differs from HEAD."""
    log = git("log", "--format=%H", "--reverse", f"{commit}..HEAD", "--", path, source)
    out: list[tuple[bytes, bytes, dict]] = []
    for item in log.stdout.decode().split() if not log.returncode else []:
        before = file_at(f"{item}^", path) or file_at(f"{item}^", source)
        after = file_at(item, path) or file_at(item, source)
        if before is not None and after is not None and before != after:
            out.append((before, after, entries_at(item)))
    head = file_at("HEAD", path) or file_at("HEAD", source)
    working = (HAKS / path).read_bytes() if (HAKS / path).exists() else None
    if head is not None and working is not None and head != working:
        out.append((head, working, entries_at(None)))
    return out


def file_at(commit: str, path: str) -> bytes | None:
    """A file as a commit holds it; None when the commit has no such file."""
    result = git("show", f"{commit}:{path}")
    return None if result.returncode else result.stdout


def model_files(root: Path = HAKS) -> dict[str, list[Path]]:
    """Every model file of the checkout by its lower-case name."""
    out: dict[str, list[Path]] = {}
    for folder, folders, files in os.walk(root):
        folders[:] = [name for name in folders if name != ".git"]
        for name in files:
            if name.lower().endswith(".mdl"):
                out.setdefault(name[:-4].lower(), []).append(Path(folder) / name)
    return out


def inheriting(files: dict[str, list[Path]], creatures: Path = HAKS / FOLDER) -> dict[str, set[str]]:
    """For each model a creature model takes clips from, directly or through other supermodels: those creature models."""
    def supermodel(path: Path) -> str:
        with path.open("rb") as stream:
            return supermodel_of(stream.read(HEADER))

    out: dict[str, set[str]] = {}
    for name, paths in files.items():
        for path in paths:
            if path.parent != creatures:
                continue
            seen = {name}
            parent = supermodel(path)
            while parent != "null" and parent not in seen:
                seen.add(parent)
                out.setdefault(parent, set()).add(name)
                parent = supermodel(files[parent][0]) if parent in files else "null"
    return out


def tree_path(name: str, commit: str | None = None) -> str | None:
    """The path of a creature model whatever the case of its file name, in the working tree or in a commit."""
    if commit is None:
        names = [f"{FOLDER}/{path.name}" for path in (HAKS / FOLDER).iterdir()]
    else:
        result = git("-c", "core.quotepath=off", "ls-tree", "--name-only", commit, f"{FOLDER}/")
        names = result.stdout.decode(errors="replace").splitlines() if not result.returncode else []
    return next((path for path in names if path.lower() == f"{FOLDER}/{name.lower()}.mdl"), None)


def baselines(requested: str | None) -> list[str]:
    """The commits to compare with: where this checkout left the base branch (or the base asked for), and the last hak
    build that succeeded here. Without either the check cannot run."""
    base = base_ref(requested)
    commits = [fork_point(base)] if base else []
    if not requested and not git("rev-parse", "--verify", "--quiet", f"{BUILD_REF}^{{commit}}").returncode:
        commits.append(fork_point(BUILD_REF))
    return list(dict.fromkeys(commits))


def check(commit: str, entries: dict, seen: set) -> tuple[int, list[str]]:
    """Compare everything that changed since a commit: models in place, renamed models, repointed appearance rows and
    the supermodels of creature models. `seen` holds the pairs of files already compared against another baseline."""
    problems: list[str] = []
    compared = 0
    inherits: dict[str, set[str]] | None = None
    for path, source in changed_models(commit).items():
        name = Path(path).stem.lower()
        dependents: list[str] = []
        if not path.lower().startswith(f"{FOLDER}/"):
            # a model elsewhere matters only as a supermodel of creature models; the map is built once, when first needed
            if inherits is None:
                inherits = inheriting(model_files())
            dependents = sorted(inherits.get(name, ()))
            if not dependents:
                continue
        original = file_at(commit, source)
        if original is None or not (HAKS / path).exists():
            continue
        new = (HAKS / path).read_bytes()
        pair = (hashlib.sha256(original).hexdigest(), hashlib.sha256(new).hexdigest())
        if new == original or pair in seen:
            continue
        seen.add(pair)
        compared += 1
        found = judge(name, original, new, entries.get(name), dependents)
        if found:
            # a model that changed more than once is right when each change was, with the entries of its own commit
            history = steps(commit, path, source)
            if len(history) > 1 and not any(judge(name, before, after, then.get(name), dependents) for before, after, then in history):
                found = []
        problems += found
    before = file_at(commit, APPEARANCE)
    table = HAKS / APPEARANCE
    if before is not None and table.exists():
        for name, old in repointed(row_models(before.decode("latin-1")), row_models(table.read_text(encoding="latin-1"))):
            path, source = tree_path(name), tree_path(old, commit)
            if path is None or source is None:
                continue
            original, new = file_at(commit, source), (HAKS / path).read_bytes()
            pair = (hashlib.sha256(original).hexdigest(), hashlib.sha256(new).hexdigest())
            if new == original or pair in seen:
                continue
            seen.add(pair)
            compared += 1
            problems += judge(name, original, new, entries.get(name), replaced=f"{old}, the model its appearance row showed before")
    return compared, problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--base", help="compare only with this branch or commit (default: origin/master or the first usual base found, "
                                       "and the last hak build of this checkout)")
    parser.add_argument("--model", help="compare only this model, with --against")
    parser.add_argument("--against", help="with --model: the commit that holds the model to compare with")
    parser.add_argument("--built", action="store_true", help="mark this commit as the last hak build that succeeded (BuildHaks.cmd)")
    args = parser.parse_args()
    if bool(args.model) != bool(args.against):
        parser.error("--model and --against go together")
    if args.built:
        result = git("update-ref", BUILD_REF, "HEAD")
        if result.returncode:
            print(f"could not mark this hak build: {result.stderr.decode(errors='replace').strip()}")
        return 0
    if args.model:
        name = args.model.lower()
        path, source = tree_path(name), tree_path(name, args.against)
        if path is None or source is None:
            print(f"{FOLDER}/{name}.mdl is missing from {'the working tree' if path is None else args.against}")
            return 1
        found = compare(file_at(args.against, source), (HAKS / path).read_bytes())
        for _, text in found:
            print(f"{name}: {text}")
        print(f"{name} compared with {args.against}: {len(found)} problems")
        return 1 if found else 0
    commits = baselines(args.base)
    if not commits:
        print(f"no base branch to compare against ({args.base or ', '.join(BASES)} not found): pass --base <ref>")
        return 1
    entries = entries_at(None)
    problems: list[str] = malformed(entries)
    compared = 0
    seen: set = set()
    for commit in commits:
        count, found = check(commit, entries, seen)
        compared += count
        problems += found
    for problem in problems:
        print(problem)
    print(f"{compared} changed creature models compared with the models they replace, {len(problems)} problems")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
