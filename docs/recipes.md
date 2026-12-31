# recipes

**For screen, or a proof.** `--target screen`. Nothing refuses; constraints
are listed. Add `--alpha hard` to leave the background unpainted where no ink
prints.

```sh
uv run halftoner render job.json --target screen --supersample 4
```

**To send a print shop film positives.** `--target film` writes 1-bit
separations at `--film-dpi`, mirrored, with registration marks, labels and a
step wedge. It refuses a job the paper cannot hold rather than letting the
shop find out.

```sh
uv run halftoner report job.json --target film   # check before you commit
uv run halftoner render job.json --target film
```

**To send a RIP a PDF.** `--target pdf` writes PDF/X-1a:2001, one
overprinting separation per ink, already screened so the RIP leaves the dots
alone. Use `--pdf-mode bitmap` for large or finely ruled jobs.

```sh
uv run halftoner render job.json --target pdf --output-condition FOGRA39
```

**To print on a dark garment.** Use the garment profile and `--underbase`.
White on cotton spreads much more than the colours printed over it, so the
underbase is choked and gain-compensated on its own curve.

```sh
uv run halftoner new shirt.json --profile plastisol_dark_garment_nominal \
    --image art.jpg --size 280x360 --ink white=#F4F4F0 --ink red=#C8102E --underbase
```

**To ask a press for a specific profile.** Print the step wedge that comes on
a film sheet, scan it, and feed it back. The numbers stop being generic.

```sh
uv run halftoner calibrate newsprint_nominal wedge-scan.tif \
    --inks 1 --dpi 1200 --wedge 12,200,6 --out my_press.json
```

For a scan of print you did not make, `measure` reads the paper, the inks and
their overprints, each screen's ruling and angle, the registration error
between plates, and the gain — and writes a draft profile from it.

```sh
uv run halftoner measure scan.tif --inks 2 --dpi 1200 \
    --item "title, publisher, year" --wedge 12,200,6 --patch-ink ink2 \
    --profile-out draft.json
```
