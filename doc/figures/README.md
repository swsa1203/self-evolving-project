# Figures

Regenerate with two commands. They are separate because matplotlib is deliberately
not in the `videomaze` env — the generator is held to numpy/Pillow/imageio, and a
figure is no reason to widen that.

```bash
conda activate videomaze
python scripts/shortcut_figure_data.py   # (스크립트는 2026-09-20 R0 정리 때 삭제; npz 는 git 이력·아래 그림으로 남음)     # needs motionworld; writes shortcut.npz
/data/mreraser/anaconda3/bin/python scripts/shortcut_figure_plot.py
```

Any interpreter with matplotlib will draw the second step.

## The position shortcut

| file | what it shows |
|---|---|
| `shortcut_1_starts` | All five answer classes in one frame: where each clip's object begins, arrow pointing the way it then moved |
| `shortcut_1b_by_class` | The same data, one class per panel — five side by side, easiest to read |
| `shortcut_1c_{right,left,up,down,does_not_move}` | One class each, full size, with the other classes behind in grey |
| `shortcut_2_grid` | The picture binned 7×7: each cell's commonest answer and its share (= that cell's shortcut confidence) |
| `shortcut_3_per_frame` | How much each of the eight sampled frames leaks, against the 20% chance line |

PNG at 200 dpi for slides, PDF for print. `shortcut.npz` holds the numbers behind
all of them, so a figure can be re-drawn without re-running the generator.

**These are measurements, not illustrations.** Every number comes from the real
sampler at the current knob ranges. Re-run after changing `config.json` — the
`speed_pct` and `margin_px` values are exactly what set how much position leaks.
