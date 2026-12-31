# targets and constraint policy

Every constraint is computed for every job. What happens when one fails
depends on the target.

| Constraint | screen | svg | pod | film | pdf |
| --- | --- | --- | --- | --- | --- |
| ruling past the paper's ceiling | report | report | **cap** | **refuse** | **refuse** |
| smallest dot below the printable minimum | report | report | report | **refuse** | **refuse** |
| sampling ratio | report | report | report | **refuse** | **refuse** |
| screen angle | report | report | report | **refuse** | **refuse** |
| geometry | ignore | warn | ignore | ignore | ignore |
| total area coverage | report | report | report | **refuse** | **refuse** |
| mean coverage | report | report | report | report | report |
| grid commensurability | report | report | report | report | report |
| underbase choke | report | report | report | report | report |

`report` lists it and renders. `warn` lists it loudly and renders. `cap`
clamps the value. `refuse` stops the render; `--force` overrides it.

## print-on-demand sizes

`--target pod --size all` writes one file per band in the canvas's aspect
family.

| Family | S | M | L |
| --- | --- | --- | --- |
| 2:3 | 12×18 @ 300 | 16×24 @ 300 | 24×36 @ 200 |
| 3:4 | 9×12 @ 300 | 18×24 @ 300 | 30×40 @ 200 |
| 4:5 | 8×10 @ 300 | 16×20 @ 300 | 24×30 @ 200 |
| 5:7 | 5×7 @ 300 | 10×14 @ 300 | 20×28 @ 200 |
| 1:1 | 10×10 @ 300 | 16×16 @ 300 | 24×24 @ 200 |
| 11:14 | 11×14 @ 300 | 22×28 @ 200 | — |

Inches at dpi. `max_lpi` defaults to `dpi / 5`, so a screen cell always spans
at least five pixels.
