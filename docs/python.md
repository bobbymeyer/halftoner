# Python

```sh
uv run python examples/two_ink_poster.py [photo.jpg]
```

```python
import halftoner as ht

canvas = ht.Canvas.of(180, 240, unit="mm", dpi=150)
profile = ht.PressProfile.load("uncoated_offset_nominal")
job = profile.recipe(canvas=canvas, inks=profile.inks(("k", "#141414")),
                     source=ht.Image("photo.jpg"), seed=7)
job.render("screen", "out")
```

Exported: `Canvas`, `CellFill`, `Constant`, `Curve`, `Custom`, `Diamond`,
`Elliptical`, `Function`, `Gradient`, `Image`, `Ink`, `InkSet`, `Layered`,
`Masked`, `ModuleGrid`, `Polygon`, `Press`, `PressProfile`, `Recipe`, `Rect`,
`Report`, `Round`, `Screen`, `Square`, `Substrate`, `Transfer`, `Underbase`,
`area_to_tone`, `tone_to_area`, `CmykSeparation`, `ProcessChannel`,
`SizeBand`, `process_inks`.

`Recipe.render_pdf` and `Recipe.render_svg` write directly, bypassing target
policy.
