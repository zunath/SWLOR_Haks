# Head texture channel storage

Uniform-category head tint maps can store their shade plane in BC4. The removed
green category is recorded as `constantLayer` in `HeadTintAssets.json` and
`constantTintLayer` in every consuming head MTR. Other materials explicitly reset
that parameter to -1. Mixed-category maps and native equipment shaders retain BC5.
Hair's shade filter treats a constant Hair category as Hair at every neighbour.

The first conversion copies each compressed red block directly from BC5 into BC4;
it does not resize, decode/re-encode shades, or remove mip levels. Nine scalar
masks also discard a green channel proven to be zero throughout their mip chains.
`HeadTextureStorage.json` records the baseline revision, source and result hashes,
dimensions, mip levels, constant channel and per-mip retained-block hashes.

Run `python -B tools/TestHeadTextureStorage.py`, `HeadTintAssets.py --check`, and
`TestHeadTintMaterials.py --game-data <installed-game>/data`. The latter compares
the constant-category and two-channel shader paths for palette/RGB shades and
Hair filtering, and checks that a stale category produces a failing result.
Native client comparisons and an intentional dye-baseline approval are still
required before publication.

The selected resolution policy caps oversized maps at 512 on their longest side,
preserving rectangular aspect ratios and leaving smaller maps unchanged. Female
Human 316 is the approved exception: its large maps use 768 x 768. Each such map
records `dimensionException: "pfh0_head316"`; validation rejects any other head
using that exception. Its metal shade map has a separate `cu316_met768` copy so
female Human 317 can use the smaller shared original. Geometry and material
identities are unchanged. The sensitive mixed-category face map
`ha_17b155249a07` on female Human 318 retains 1024 x 1024 because reducing it
introduced dye-category errors. Female Cathar / Half-Orc heads 19-24 retain their original
1024 x 1024 combined shade/category maps and all six original
1024 x 1024 hair cutouts, to preserve approved fine strand edges. Other maps
are unchanged, including the separately bound eyelash mask.

Resampling keeps category IDs nearest-neighbour and filters shade/detail planes
separately. Categorical maps retain one level. Resized BC4 conversions record a
`resolutionDerivative` hash, size and mip count alongside the original exact
block-copy provenance; they do not claim their new red blocks equal the original.
The original/768/512 visual comparisons remain evidence for choosing the policy,
not a substitute for native checks of the selected mixed build.

Raw HAK savings do not equal player download savings. Measure with the NWSync
writer: the omitted constant bytes compress well already. Compare the same
resource/dependency set and record both raw bytes and compressed payload bytes.
