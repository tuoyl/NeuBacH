# Slides

The stage report of 2026-12 as slides in the form of a deck the user supplies (not in the repository: it holds other
people's material). The slides are added to a copy of that deck by PowerPoint itself, driven over COM, so they need
Windows, PowerPoint and an interpreter with `pywin32` (here the Anaconda one; the project's `.venv` has no `pywin32`).

```
<python with pywin32> -I scripts/report/slides/stage_2026_12.py <the user's deck.pptx> out/report/<name>.pptx out/report/stage
<python with pywin32> -I scripts/report/slides/render.py out/report/<name>.pptx <dir of PNGs> [width]
```

- `deck.py`: text boxes, cards, pills, arrows, pictures and notes in the deck's style (sizes in points, 960 x 540).
- `stage_2026_12.py`: keeps the outline, the problem slide and the summary of the deck's section on the background
  model and adds the result slides between them. The figures and their numbers come from
  `scripts/report/stage_figures.py` (`out/report/stage/*.png`, `*.json`), the numbers of the default product from the
  baseline scorecard. While `spectra.json` says `source_of_official: re-computation` the slides say so.
- `render.py`: every slide as PNG, to look at the result.

The output goes to `out/` (ignored). Do not commit the user's deck or the deck built from it.
