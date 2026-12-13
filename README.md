# feature_contour

A phy plugin that cuts a unit along a k-sigma contour in one FeatureView projection.
It gets rid of a ring of noisy spikes in one action, where lassoing them out takes many
clicks.

The spikes outside the contour become a new cluster labelled `noise`. The spikes inside
become a new cluster that keeps the parent's labels (phy's usual split inheritance), and
that cluster is selected so you can carry on curating it.

![feature_contour in use: shift+click a box, shift+scroll to set sigma, alt+x to split](media/demo.gif)

What happens in the recording (26 s, looping; the caption bar names each command):

| time | command | what you see |
|---|---|---|
| 0:00 | (a unit selected) | waveforms on the left, the FeatureView on the right |
| 0:04 | **shift+click** a box (298A x 298B) | the contour appears in that box, and the spikes outside it turn red in every box |
| 0:07 | scroll | phy's own zoom, onto the chosen box |
| 0:08 | **shift+scroll** up | the ellipse grows; fewer red spikes |
| 0:10 | **shift+scroll** down | the ellipse shrinks to almost nothing; most of the unit turns red |
| 0:13 | **shift+scroll** up | back out to the level to cut at |
| 0:19 | **alt+x** | the split: the red spikes leave as a noise cluster, the inside piece is selected (its waveforms redraw on the left) |
| 0:21 | **shift+scroll** down, then up | the contour, refitted on the cleaned unit, tightened and widened again |
| 0:23 | scroll | phy's zoom back out to the whole grid |
| 0:25 | **alt+x** | the second split; no red left |

`media/demo_raw.gif` is the recording without captions;
`python media/annotate_demo.py` regenerates `media/demo.gif` from it.

## Install

Clone this repo and [phy-epoch-drift](https://github.com/danielpollak/phy-epoch-drift)
side by side, then add both to `~/.phy/phy_config.py`:

```python
c.Plugins.dirs += [r'C:\path\to\folder\holding\both']
c.TemplateGUI.plugins = ['EpochDriftPlugin', 'FeatureContourPlugin']
```

It needs phy 2.0b6 and scikit-learn. Its epochs come from the epoch_drift plugin,
found in a sibling folder named `epoch_drift` or `phy-epoch-drift`; without it the
whole recording is one epoch, and `FeatureContourPlugin` can be listed alone.

## Use (in the FeatureView)

| control | does |
|---|---|
| shift+click a box | choose that projection and preview the contour |
| shift+wheel, or alt+shift+up/down | sigma up/down by 0.25 |
| `:sig 2.5` | set sigma exactly |
| alt+x (or `:cx`) | split: outside goes to noise, inside is selected |
| shift+right click | clear the contour |
| Contour menu > "Contour per epoch ellipses" | one ellipse per drift epoch |

The preview shows:
- the contour, in the chosen box (outlined in grey);
- the spikes that would go, in red, in **every** box, so you can see where the noise sits
  in the other projections;
- in the FeatureView's status bar: the box, the mode, sigma, and how many spikes fall
  outside, out of all of the unit's spikes.

The keyboard actions live in a **Contour** menu in the menu bar and act on the FeatureView
you last shift+clicked, so they work with several FeatureViews open (phy names the extra
ones "FeatureView (1)", ...).

The chosen box stays chosen while you move between units, so you can step through units
and press alt+x where it helps.

## What the contour is

- **Off-diagonal boxes (PC vs PC): a robust ellipse.**
  - Spikes are cut at Mahalanobis distance > k from sklearn's Minimum Covariance
    Determinant fit, which the outliers barely move.
  - With "per epoch ellipses" checked, each drift epoch gets its own ellipse.
- **Diagonal boxes (time vs PC): a band, always per drift epoch.**
  - Each epoch's spikes are cut at |x - center| > k sigma.
  - sigma starts from the MAD and is then refined: twice, take the mean and SD of the spikes
    within 3 sigma, and correct the SD for that truncation. Each epoch therefore gets its
    own noise level.
- **Epochs with too few spikes.** An epoch with fewer than 30 spikes is judged by the
  pooled fit, which is drawn in light grey.
- **Contour colours by epoch:** e0 white, e1 yellow, e2 cyan, e3 magenta, and so on. These
  are deliberately not the epoch_drift colours, whose e0 blue is the colour of the
  selected unit.

**k means different things in 1D and 2D.**

| k | kept by a band (1D) | kept by an ellipse (2D) |
|---|---|---|
| 2 | 95.4% | 86.5% |
| 3 | 99.7% | 98.9% |

Every spike of the unit is fitted and judged, not just the subset the FeatureView draws
(`n_spikes_features`). The red preview is drawn at the FeatureView's own density, with a
minimum of 150 points so that a small cut stays visible.

Epochs come from the epoch_drift plugin: `epochs.tsv` beside the sort if it exists,
otherwise Kilosort's drift steps. With neither, the whole recording is one epoch.

## Undo

**Ctrl+Z twice.** The first press removes the noise label and keeps the inside piece
selected. The second press undoes the split.

**A label undo drops the inside piece's inherited label.** phy rebuilds labels on undo from
its own label history, and the labels a split hands down are not in that history. So after
the first Ctrl+Z, the inside piece shows no label instead of the parent's. This is phy's
behaviour for every split followed by a label, not something this plugin adds. The second
Ctrl+Z restores the parent with its label.

## Tests

- **Fits:** `python -m pytest tests`.
- **GUI check:** `python tests/gui_check.py COPY_OF_KILOSORT_DIR OUT_DIR`. This opens a phy
  window on a *copy* of a sort, previews the contours, splits, checks the pieces, undoes,
  and closes without saving.

## License

[MIT](LICENSE)
