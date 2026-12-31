# screens

Cell fills: `Round()`, `Square()`, `Elliptical(ratio=1.6)`,
`Diamond(ratio=1.6)`, `Line()`, and `Custom(name, spot)` for a fill function
of your own. A round dot joins its neighbours all at once, an elliptical one
joins along the long axis first, and a line screen never joins across.

Press artifacts are modelled per ink, not per RGB channel, and all seeded:
misregistration as a low-frequency walk, slur along the direction of travel,
and ink film thickness drifting across the sheet.
