Website: https://starwarsnwn.com

Discord: https://discord.gg/MyQAM6m

Forums: https://forums.starwarsnwn.com

This repository holds all of the hakpak content used on the Star Wars: Legends of the Old Republic server for Neverwinter Nights. 

These files can be packed into hakpaks by running the "CompileSWLOR.exe" program. Simply run this, wait for it to finish and then find the packed files in the output folder.

## Tint-map asset generator

Install the generators' pinned Python dependencies before running them:

```powershell
python -m pip install -r requirements.txt
```

Validate the generated tint-map assets with:

```powershell
python tools/GenerateTintMapAssets.py --check
```

Normal-body robe RGB models are generated after tint materials and source models
are finalized:

```powershell
python tools/GenerateRobeRgbModels.py --game-data "<NWN install>/data" --apply
python tools/GenerateRobeRgbModels.py --check
```

When correcting an existing animation without changing the rig, pass
`--update-animation <internal-name>` to generation; repeat for each intentionally
changed clip. This reuses the existing shared banks only after proving that the
compiled skeleton and all unselected animations are byte-identical. Changes to
the skeleton, other clips, or an ambiguous prior family are rejected. Structural
changes should use the ordinary versioned generation workflow above.

When unchanged native wearers contain geometry that the compiler cannot retain
exactly, select each explicitly with `--preserve-native-wearer <root>` during a
complete generation, including `--update-animation` runs (an animation update
rebuilds every dependent wearer). An `--update-animation` run preserves every root
listed in the manifest's `native_wearer_sources` automatically and rejects an explicit
list that differs from it. The generator requires prior ownership and unchanged garment
hashes, preserves native mesh/normal/skin bytes, and rebinds only parent/header/part
IDs. Their captured native source still passes all strict geometry and motion
audits. The manifest records the selection and source hashes. Reusing `--stage`
resumes other compilations only when their actual compiler/input fingerprints match;
it never substitutes for current validation. Round-trip validation ignores only the
faces CleanModels drops because their corners coincide after it welds identical
vertices; such faces cover no area. A wearer whose shared family gains garment
spacers can no longer be preserved and compiles fresh under that rule.

The generator audits authored geometry, skin bindings, and compiler round trips
before updating `sw_pt_root`, `sw_pt_robe`, `roberender.2da`, and `phenotype.2da`.
Build and deploy all three affected HAKs together. Keep `RobeRgb_` phenotype rows
reserved permanently: saved creatures can refer to these native byte-sized IDs.
The hash manifest in `tools/RobeRgbModels.json` detects changed source models and
stale generated outputs; the regular tint audit also runs this check.

If you have any questions or issues please contact us on the Discord.

## Mobile shaders

Mobile NWN:EE compiles every shader as GLSL ES 1.00 with `MOBILE` defined. One
shader that fails there leaves mobile players with a grey or missing 3D view, so
every shader in the HAKs must compile for mobile. Keep desktop-only GLSL (integer
bitwise operators, `texelFetch`, `textureSize`, `texture()`, uniform initializers,
implicit int-to-float math, `dFdx`/`dFdy` without `GL_OES_standard_derivatives`)
behind `#ifndef MOBILE`, and make every material set the uniforms whose defaults
only desktop can declare.

The check needs Khronos glslang. `BuildHaks.cmd` stops without it. On Windows,
unzip the `windows-x86_64-release` zip from
https://github.com/KhronosGroup/glslang/releases (check its published SHA-256),
then add its `bin` folder to `PATH` or set `GLSLANG` to the full path of
`bin\glslang.exe`. The engine's own shader includes are read from the local
NWN:EE install's `data` folder (`NWN_GAME_DATA`, `--game-data`, or the default
Steam location) and are never committed. Without an install a direct run skips
the shader compile with a message, and `BuildHaks.cmd` (which passes
`--require-install`) fails. Then run:

```powershell
python -B tools/CheckMobileShaders.py
python -B -m unittest discover -s tools -p TestCheckMobileShaders.py
```

Each shader is compiled in all 24 quality, lighting, keyhole, and gamma
configurations, and again without `GL_OES_standard_derivatives` when it uses
derivatives. glslang enforces the GLSL ES 1.00 Appendix A loop and indexing
limits that the stock mobile shaders meet. The stock lighting, PLT, and
post-process shaders break three of them (non-constant loop bounds and
variable array indexing), so those three are not enforced; a unit test fails
once the engine includes stop breaking them. Each run prints where its prelude
may differ from the real mobile one, which a desktop install does not contain.

`BuildHaks.cmd` runs the same check, so a HAK build stops on a shader mobile
cannot compile. After a client update, update `BUILD_VERSION` and
`BUILD_REVISION` in the script.

## Creature ground contact

A creature whose feet bob, slide or leave the ground while it stands or strikes
reads as floating in the client. Every animated creature model that is new,
changed, renamed or copied against `origin/master` must be listed in
`tools/CreatureGroundContact.json`, and its compiled model must pass. The check
fails when it finds no base branch to compare against (`--base <ref>` names
one; `--no-changed` skips that rule on purpose):

```powershell
python -B tools/CheckCreatureGroundContact.py
python -B -m unittest discover -s tools -p TestCreatureGroundContact.py
```

The check poses the model through its standing, reaction (flinch, dodge, spasm)
and attack clips (the humanoid ones when its `appearance.2da` row has model
type F) and fails when every foot is off the ground at once, a planted foot
slides, or the body sinks into the ground. `--model <name>` prints every clip
of one model.

Planted feet are not enough: a move that is over within a few frames reads as
a glitch. Every measured clip also fails when a pose leaves the motion and is
back on the next key (`flash`, a one-frame pop, often left by a per-frame foot
lock) or within two keys either side (`burst`, a rear-up, lunge or dodge that
is out and back inside a tenth of a second). Clips are posed at 30 frames a
second; a clip too short to give five frames is posed at its own keys as well,
so a stub clip that leaves its pose and returns inside one frame still fails.

Standing by (the idle clips and the ready loops) is held tighter: it also fails
when the front feet or the rear feet are all off the ground while the other end
stands (`lift`). A rear-up belongs in a strike or a taunt; in an idle it reads
as the front of the creature floating. One pawing hoof is not a lift.

The client does not blend into a strike: it shows the first pose of the attack
clip on the next frame, and the ready stance again right after the last. An
attack clip therefore fails when its first or last pose is away from the
nearest pose of the ready loops by more than 3% of the creature's size (`cut`);
a humanoid attack clip is compared with the ready loops of its own hold. A model
without ready loops is compared with its pause loops; with neither, its attack
clips fail.

The combat steps (`ccwalkf`, `ccwalkb`, `ccwalkl`, `ccwalkr`), which play when
a creature shifts its position in a fight, are measured too. Feet may travel in
a step, but it fails when the body (less any `dragging` part) leaves the ground
or dips below it, or when
its poses are far from the ready stance (`snap`): a shuffle must not be a
gallop stride. A model without ready loops is compared with its pause loop;
with neither, its steps fail.

- `dragging`: bones whose skin rests on the ground without being a foot (a tail
  tip, a belly), with the reason.
- `no_feet`: the reason a creature has no feet (a snake, a slug); only its sink
  is measured. Any other model fails when the check finds no foot on the ground
  in its rest pose.
- `allow`: a clip that cannot meet a limit, with the value it may reach and the
  reason. An allowance that is no longer needed fails the check.

Compile the model and fit its pick bounds first, then store the hash of each
clean model with `--record`. The stored hash covers the model file and the
entry's `allow`, `dragging` and `no_feet` settings, so changing any of them
measures the model again. `BuildHaks.cmd` runs the check, so a HAK build
stops on a floating creature.

## Creature clips kept

A replacement creature model may stand on a skeleton of its own: a new body
often does not fit the old skeleton or the old animations. What the engine
needs does not depend on the skeleton. It asks for clips by name and times a
strike by the `hit` event of the attack clip: a creature whose new model lacks
a clip it had holds still when the engine asks for it, and one whose attack
clip has no `hit` event strikes without an impact. Every creature model in
`sw_cr_creature` that is changed against `origin/master` is compared with the
file it replaces there (`--base <ref>` names another base):

```powershell
python -B tools/CheckCreatureClipsKept.py
python -B -m unittest discover -s tools -p TestCreatureClipsKept.py
```

The check fails when the new model does any of these. The name in brackets is
the kind of change, used in the entry described below:

- drops a clip the replaced model had (`clips`);
- has an attack clip without the `hit` event that clip had (`hit`);
- has an attack clip (one with a `hit` event) that moves no bone (`motion`): a
  single key, a fixed value or keys that all repeat one value hold a bone
  without moving it;
- cannot be read, so nothing was compared (`unreadable`).

That is all it judges. Clips and events may be added, and the new clips need
not match the old ones: a new strike may have one impact where the old one had
two, and other sounds. Any other clip may hold still, as a knocked-down, dead
or sleeping pose does. How the creature moves is judged by filming it, not by
this check: it would not have failed the generated replacements that hobbled
and slid, which kept every clip name.

A skeleton that differs from the replaced model's, and a changed supermodel,
are printed as notes and never fail. A note tells the reviewer that the old
clips cannot have been reused as they were, so every clip is new work to look
at. Compiled and ASCII models are both read. A new model has nothing to be
compared with and passes; a renamed model is compared with the file it was
renamed from.

A creature whose `appearance.2da` row is pointed at another model file is
compared with the model the row showed before: to a player that is the same
creature replaced.

A model in another folder is compared the same way when a creature model
inherits its clips from it, directly or through other supermodels
(`sw_pt_root/pme0.mdl` for `c_lizardman01`, `jedi_anim` for the saber users):
changing that file changes every creature under it, and the check names them.
A supermodel that is deleted or renamed while creature models still name it
fails too: those creatures have lost every clip they took from it.

When a clip is dropped on purpose (the creature no longer has that action, the
clip now comes from a supermodel), record why in
`tools/CreatureClipChanges.json`. The failing check prints the entry to add:

```json
"c_name": {"replaces": "<sha256 of the replaced file>", "allows": ["clips"], "reason": "why it changed"}
```

`replaces` ties the entry to that one replacement, so it does not excuse a
later one (it may be a list, when one model replaces more than one). `allows`
lists the kinds of change the reason covers, so an entry for one dropped clip
does not excuse a missing `hit` event. A kind that is allowed and not needed
fails, and so does an entry for a changed model that keeps everything.

To compare the working model with any older commit (the file name's case does
not matter):

```powershell
python -B tools/CheckCreatureClipsKept.py --model c_name --against <commit>
```

The check compares with two baselines. On a branch it is the commit the branch
left `origin/master` at, so a pull request is checked before it merges.
`BuildHaks.cmd` runs the check and, as its last step, marks what a build that
succeeded packed (`--built`, the ref `refs/worktree/hak-build` of that working
tree: the commit, or a commit made of the working tree when models were built
uncommitted, written without touching the index or the branch); the next build
compares with that mark as well, whatever branch it is on. A replacement
that merged unchecked therefore still stops the build that would ship it. The
first build of a working tree has no mark and compares with the base branch
only. A model that changed more than once since a baseline is checked commit by
commit, each change with the entries of its own commit, so an entry may be
removed or replaced by a later one.

## Model compiler

Use CleanModels CLI v4.4.2 bundled with [cleanmodels-qt v1.1.7](https://github.com/plenarius/cleanmodels-qt/releases/tag/v1.1.7).
Install the pinned Windows release (archive and executable hashes are checked):

```powershell
powershell -ExecutionPolicy Bypass -File tools/SetupModelCompiler.ps1
python tools/CompileModels.py --model <resref> --game-data "<NWN install>/data"
```

The default install is `%LOCALAPPDATA%/SWLOR/tools/cleanmodels-qt/1.1.7/cleanmodels-qt/cleanmodels.exe`.
Set `CLEANMODELS` for another install of the same CLI. The shared generator
adapter runs CleanModels directly, supplies staged dependencies/materials and
custom body skeletons, and validates binary and round-trip data before `--apply`.
It does not invoke the old compiler or the game executable. Compiler hashes are
part of generation caches, so changing compilers requires revalidation.
The adapter spells out omitted static identity rotations in temporary inputs
to avoid non-unit default quaternions from v4.4.2. Authored rotations and source
files remain intact. Animation banks accept both compiler layouts and relocate
stored parent offsets during split/join and controller stripping.
Existing binary assets are not rebuilt by installing the tool. Their manifests
keep original build-tool fingerprints and compiler hashes; separate
`validation_tool_files` / `validation_implementation` entries record the current
Python audit tools. These entries cannot override model or texture hashes, and
new generation still invalidates caches using the actual compiler/tool hashes.
`validation_compiler_sha256` records the CLI used to audit and repack historical
banks without replacing their original build compiler hash. Repack preflight
uses the restricted current-tool overlay and keeps asset hashes authoritative.
Cross-compiler motion revisions map candidate part IDs to the unchanged original
rig, compare hierarchy/controller/event values, then copy only selected clips;
original headers, geometry, and unselected native components remain intact.
Resumed compiles refresh staged materials from the active HAK resources.
New build manifests and cache/checkpoint keys record material contents and absent
material lookups, so material-only edits or newly added MTRs invalidate reuse.
