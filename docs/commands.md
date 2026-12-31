# commands

| Command | Does |
| --- | --- |
| `halftoner profiles` | List the bundled press profiles, their ruling, paper and provenance |
| `halftoner new OUT` | Write a recipe from a press profile |
| `halftoner report RECIPE` | Print the recipe report, and what a target would do with it |
| `halftoner render RECIPE` | Render a recipe to a target |
| `halftoner measure SCAN` | Measure a scan into a report, and optionally a draft profile |
| `halftoner calibrate PROFILE SCAN` | Measure a printed step wedge into a copy of a profile |

## new

| Flag | Default | Does |
| --- | --- | --- |
| `--profile` | required | Press profile name |
| `--size WxH` | required | Canvas size |
| `--unit` | `mm` | `mm`, `cm` or `in` |
| `--dpi` | `300` | Canvas resolution |
| `--bleed` | `0` | Bleed, in `--unit` |
| `--image` | — | Photo source; omit for a flat tint |
| `--tint` | `0.3` | Flat tint area when there is no image |
| `--ink NAME=#HEX` | — | An ink. Repeatable |
| `--process` | off | Separate `--image` into K, C, M, Y plates instead of `--ink` |
| `--overprint A+B=#HEX` | — | The colour where two inks overlap. Repeatable |
| `--ruling` | profile's | Override the ruling, in lpi |
| `--grid REPEAT[,REPEAT_Y]` | — | Lock screens to a layout grid repeat, in mm |
| `--grid-origin X,Y` | `0,0` | Where the layout grid starts, in mm |
| `--underbase` | off | Print a choked underbase first, from the profile |
| `--seed` | `0` | Seeds every stochastic step |

## render

| Flag | Default | Does |
| --- | --- | --- |
| `--target` | `screen` | `screen`, `svg`, `pod`, `film` or `pdf` |
| `--out` | `out` | Output directory |
| `--force` | off | Render past a refusing policy |
| `--supersample` | `4` | Raster supersampling factor |
| `--alpha` | pod `hard`, screen `none` | `hard`, `soft` or `none`. Transparent where no ink prints |
| `--film-dpi` | `1200` | Film positive resolution |
| `--no-wedge` | off | Leave the step wedge off the film sheet |
| `--size` | — | pod: a band name, or `all` for a file per band |
| `--bands` | bundled | pod: a size-bands JSON file |
| `--pdf-mode` | `vector` | `vector` dots, or `bitmap` 1-bit image masks per separation |
| `--bitmap-dpi` | `2400` | Mask resolution for `--pdf-mode bitmap` |
| `--output-condition` | substrate's, else FOGRA39 | PDF/X registered characterization |

## measure

| Flag | Default | Does |
| --- | --- | --- |
| `--inks N` | required | Inks on the sheet, 1–4 |
| `--dpi` | from file | Scan resolution, if the file does not record it |
| `--names` | — | Comma-separated ink names, darkest first |
| `--colors` | — | Comma-separated ink colours on white, if clustering cannot find them |
| `--key` | darkest | Ink the others register against |
| `--paper-box X,Y,W,H` | — | Unprinted area, in mm |
| `--patch X,Y,W,H=NOMINAL` | — | A flat tint patch, in mm. Repeatable |
| `--wedge X,Y,PATCH_W` | — | Step wedge top-left and patch width, in mm |
| `--patch-ink` | — | Ink the patches are printed in |
| `--item` | — | What was scanned: title, publisher, year |
| `--min-lpi` / `--max-lpi` | `15` / `400` | Ruling search bounds |
| `--profile-out` | — | Write a draft press profile here |
| `--name` | file stem | Profile name |

`calibrate` takes `--inks`, `--dpi`, `--names`, `--wedge`, `--patch`,
`--patch-ink` and `--item` with the same meanings, plus `--name` and `--out`
for the calibrated copy.
