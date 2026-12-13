"""feature_contour: cut a unit along a sigma contour in one FeatureView projection.

Lassoing the outliers away in phy's FeatureView takes many clicks. This plugin fits a
robust Gaussian to the selected unit in one projection and splits along a k-sigma contour:
the spikes outside become a new cluster labelled noise, and the spikes inside become a new
cluster that keeps the parent's labels (phy's usual split inheritance) for you to label.

In the FeatureView (it adds nothing to the other views):

* shift+click a box     choose that projection; the contour and the spikes outside it
                        (red, in every box) are previewed for the selected unit
* shift+wheel           sigma up/down in steps of SIGMA_STEP (alt+shift+up/down also work)
* ``:sig 2.5``          set sigma exactly
* alt+x                 split along the contour: outside -> noise, inside selected
* shift+right click     clear the contour

Projections:

* off-diagonal boxes (PC vs PC): a robust ellipse, Mahalanobis distance <= k, from the
  Minimum Covariance Determinant fit (sklearn), so the outliers barely move it. With
  "Per-epoch ellipses" checked, one ellipse per drift epoch.
* diagonal boxes (time vs PC): always per drift epoch, a band center +/- k * sigma, with
  sigma from that epoch's spikes (MAD, then reweighted), so each epoch gets its own
  noise level.

Epochs are the epoch_drift plugin's (epochs.tsv, else Kilosort drift steps), and the whole
recording is one epoch when that plugin is not available.

What "k sigma" keeps of a Gaussian differs between the two: k = 2 / 3 keeps 95.4% / 99.7%
of a 1D Gaussian (band) but 86.5% / 98.9% of a 2D one (ellipse).

The fit uses every spike of the unit, not just the subset the FeatureView draws.

Undo is two Ctrl+Z presses: the first takes the noise label off, the second undoes the split.

Enable in ~/.phy/phy_config.py:
    c.Plugins.dirs += [r'/path/to/the/folder/holding/this/one']
    c.TemplateGUI.plugins = [..., 'FeatureContourPlugin']
"""
import logging
import math
import sys
from pathlib import Path

import numpy as np

from phy import IPlugin, connect
from phy.cluster.views import FeatureView
from phy.plot.transform import Range
from phy.plot.visuals import LineVisual, ScatterVisual
from phylib.utils import Bunch

logger = logging.getLogger("phy")

DEFAULT_SIGMA = 3.0
SIGMA_STEP = 0.25
SIGMA_RANGE = (0.5, 20.0)
OUTSIDE_LABEL = "noise"   # group given to the spikes outside the contour
MIN_FIT = 30              # fewer spikes than this in an epoch: judged by the pooled fit
N_FIT = 20000             # the robust fit uses at most this many spikes (all are judged)
N_DRAW = 5000             # at most this many outside spikes are drawn per box
MIN_DRAW = 150            # ... and at least this many (or all of them, if fewer)
OUTSIDE_COLOR = (1., .2, .2, .9)
BOX_COLOR = (.5, .5, .5, 1.)      # outline of the chosen box
POOLED_COLOR = (.8, .8, .8, 1.)
LINE_WIDTH_NDC = .006     # contours are drawn as 3 parallel lines this far apart (box units)
# Contour colours by epoch. Not epoch_drift's EPOCH_COLORS: its e0 blue is the colour phy
# gives the first selected unit, and the contour has to stand out against that unit.
CONTOUR_COLORS = [(1., 1., 1.), (1., .9, 0.), (0., 1., 1.), (1., 0., 1.),
                  (1., .55, 0.), (.5, 1., 0.), (1., .6, .8), (.6, .6, 1.)]
CONTOUR_NAMES = ["white", "yellow", "cyan", "magenta", "orange", "lime", "pink", "lilac"]

# The epoch_drift plugin, if it sits beside this folder (cloned as epoch_drift or
# phy-epoch-drift). Without it the whole recording is one epoch.
load_epochs = None


def epoch_index(times, epochs):
    return np.zeros(len(times), int)


for _name in ("epoch_drift", "phy-epoch-drift"):
    _dir = Path(__file__).resolve().parent.parent / _name
    if not (_dir / "epoch_drift.py").exists():
        continue
    sys.path.insert(0, str(_dir))
    try:
        from epoch_drift import epoch_index, load_epochs  # noqa: E402,F811
        break
    except ImportError:  # pragma: no cover
        pass
    finally:
        sys.path.pop(0)


def contour_color(e):
    return (POOLED_COLOR if e is None else
            tuple(CONTOUR_COLORS[e % len(CONTOUR_COLORS)]) + (1.,))


# --------------------------------------------------------------------------- #
# Robust fits (no phy dependency: testable on their own)
# --------------------------------------------------------------------------- #
_TRIM = 3.0
# SD of a standard normal truncated to |z| < _TRIM: divides it back out of a trimmed SD.
_TRIM_SD = np.sqrt(1 - 2 * _TRIM * np.exp(-_TRIM ** 2 / 2) / np.sqrt(2 * np.pi)
                   / math.erf(_TRIM / np.sqrt(2)))


def robust_1d(x):
    """-> (center, sigma). Starts from median and 1.4826 * MAD, then reweights twice: mean
    and SD of the spikes within _TRIM sigma, the SD corrected for the truncation. The MAD
    alone is inflated by outliers (14% with 9% far outliers); the reweighted SD is not."""
    x = np.asarray(x, float)
    med = float(np.median(x))
    s = 1.4826 * float(np.median(np.abs(x - med)))
    if not s > 0:
        return med, float(np.std(x)) or 1e-9
    for _ in range(2):
        keep = x[np.abs(x - med) < _TRIM * s]
        if len(keep) < 3:
            break
        med, s = float(keep.mean()), float(keep.std()) / _TRIM_SD
    return med, s


def robust_2d(X, seed=0):
    """-> (center, cov) from sklearn's MinCovDet (reweighted, consistency-corrected), fitted
    on at most N_FIT points. Falls back to median + MAD on each axis."""
    X = np.asarray(X, float)
    rng = np.random.default_rng(seed)
    if len(X) > N_FIT:
        X = X[rng.choice(len(X), N_FIT, replace=False)]
    try:
        from sklearn.covariance import MinCovDet
        m = MinCovDet(random_state=seed).fit(X)
        center, cov = m.location_, m.covariance_
    except Exception as e:  # pragma: no cover  (singular data, no sklearn)
        logger.debug("feature_contour: MinCovDet failed (%s); using median/MAD", e)
        (cx, sx), (cy, sy) = robust_1d(X[:, 0]), robust_1d(X[:, 1])
        center, cov = np.array([cx, cy]), np.diag([sx ** 2, sy ** 2])
    # Keep the covariance invertible (a channel the unit has no features on is all zeros).
    scale = max(float(np.trace(cov)), 1e-12)
    return np.asarray(center, float), cov + 1e-9 * scale * np.eye(2)


def mahalanobis(X, center, cov):
    D = np.asarray(X, float) - center
    return np.sqrt(np.einsum("ij,jk,ik->i", D, np.linalg.inv(cov), D))


def ellipse(center, cov, k, n=120):
    """Points of the Mahalanobis-distance-k contour, closed: (n + 1, 2)."""
    w, V = np.linalg.eigh(cov)
    t = np.linspace(0, 2 * np.pi, n + 1)
    circle = np.c_[np.cos(t), np.sin(t)] * (k * np.sqrt(np.maximum(w, 0)))
    return center + circle @ V.T


def fit_box(x, y, ep, n_epochs, kind, per_epoch):
    """Fit one projection. x, y: the unit's spikes on the box's two axes. ep: each spike's
    epoch (0..n_epochs-1; -1 outside every epoch). kind: 'ellipse' (PC vs PC), 'band_y'
    (x is time: band on y) or 'band_x' (y is time: band on x).

    -> Bunch(d, parts): d is each spike's distance in sigma units (outside the k contour
    <=> d > k); parts lists the fits, each Bunch(epoch, kind, params), epoch None = pooled.
    """
    n = len(x)
    d = np.full(n, np.nan)
    band = kind != "ellipse"
    v = (y if kind == "band_y" else x) if band else None
    X = None if band else np.c_[x, y]

    def fit(m):
        return robust_1d(v[m]) if band else robust_2d(X[m])

    def dist(m, p):
        return np.abs(v[m] - p[0]) / p[1] if band else mahalanobis(X[m], *p)

    pooled = fit(np.ones(n, bool))
    parts = []
    if band or per_epoch:
        for e in range(n_epochs):
            m = ep == e
            if m.sum() >= MIN_FIT:
                p = fit(m)
                d[m] = dist(m, p)
                parts.append(Bunch(epoch=e, params=p))
    rest = np.isnan(d)
    if rest.any():
        d[rest] = dist(rest, pooled)
        parts.append(Bunch(epoch=None, params=pooled))
    return Bunch(d=d, parts=parts, kind=kind)


def contour_lines(fit, k, epochs):
    """-> list of (polyline (m, 2) in data coordinates, epoch or None) for sigma k."""
    if fit.kind == "ellipse":
        return [(ellipse(*p.params, k), p.epoch) for p in fit.parts]
    # Band: a step function over the epochs, each epoch at its own level, or the pooled one
    # (epoch None) when it had too few spikes for a fit of its own. Each epoch's piece
    # starts with the vertical step up/down from the previous epoch's level.
    own = {p.epoch: p for p in fit.parts}
    out = []
    prev = None
    for e, (t0, t1) in enumerate(epochs):
        p = own.get(e, own.get(None))
        med, s = p.params
        levels = (med - k * s, med + k * s)
        for side, level in enumerate(levels):
            start = [[t0, prev[side]]] if prev is not None else []
            line = np.array(start + [[t0, level], [t1, level]], float)
            out.append((line if fit.kind == "band_y" else line[:, ::-1], p.epoch))
        prev = levels
    return out


def _segments(poly, width=0.):
    """Polyline (m, 2) -> LineVisual segments (m - 1, 4); with width > 0, three parallel
    copies offset diagonally by +/- width, since GL lines are one pixel wide."""
    seg = np.c_[poly[:-1], poly[1:]]
    if not width:
        return seg
    return np.vstack([seg + off for off in (0., width, -width)])


# --------------------------------------------------------------------------- #
# FeatureView add-on
# --------------------------------------------------------------------------- #
class ContourTool:
    """Attached to one FeatureView: draws the preview and performs the split."""

    def __init__(self, view, controller, get_epochs):
        self.view, self.controller, self._get_epochs = view, controller, get_epochs
        self.box = None
        self.on_active = lambda tool: None   # the plugin points its menu actions here
        self.sigma = DEFAULT_SIGMA
        self.per_epoch = False
        self.current = None     # Bunch(cid, spike_ids, fit, mask) of the last preview
        self._data = {}         # (cid, channels, scaling) -> Bunch(spike_ids, axes, times)
        self._fits = {}         # (data key, box, per_epoch) -> fit

        self.box_visual = LineVisual()
        self.contour_visual = LineVisual()
        self.outside_visual = ScatterVisual()
        for vis in (self.outside_visual, self.contour_visual, self.box_visual):
            view.canvas.add_visual(vis, clearable=False)
            vis.hide()
        view.canvas.attach_events(self)

        plot = view.plot

        def plot_and_refresh(*args, **kwargs):
            plot(*args, **kwargs)
            try:
                self.refresh()
            except Exception:  # never break the FeatureView
                logger.exception("feature_contour: preview failed")
        view.plot = plot_and_refresh

    # data --------------------------------------------------------------------
    def _unit_data(self, cid):
        v = self.view
        key = (cid, tuple(v.channel_ids), v.feature_scaling)
        if key not in self._data:
            if len(self._data) > 4:
                self._data.clear()
                self._fits.clear()
            b = v.features(cid, channel_ids=v.channel_ids, load_all=True)
            times = np.asarray(self.controller.model.spike_times)[b.spike_ids]
            self._data[key] = Bunch(key=key, bunch=b, spike_ids=np.asarray(b.spike_ids),
                                    times=times, axes={})
        return self._data[key]

    def _axis(self, data, dim, cid):
        if dim not in data.axes:
            data.axes[dim] = self.view._get_axis_data(data.bunch, dim, cluster_id=cid,
                                                      load_all=True)
        return data.axes[dim]

    def _dims(self, box):
        return self.view.grid_dim[box[0]][box[1]].split(",")

    def _kind(self, dim_x, dim_y):
        attrs = self.view.attributes
        if dim_x in attrs and dim_y not in attrs:
            return "band_y"
        if dim_y in attrs and dim_x not in attrs:
            return "band_x"
        return "ellipse"

    def _ndc(self, data, dim_x, dim_y, cid, idx=None):
        """Box coordinates of the unit's spikes (or the subset idx), as phy's lasso uses."""
        px, py = self._axis(data, dim_x, cid), self._axis(data, dim_y, cid)
        x, y = np.asarray(px.data), np.asarray(py.data)
        if idx is not None:
            x, y = x[idx], y[idx]
        return self._range(px, py, dim_x, dim_y).apply(np.c_[x, y])

    def _range(self, px, py, dim_x, dim_y):
        v = self.view
        (x0, x1), (y0, y1) = v._get_axis_bounds(dim_x, px), v._get_axis_bounds(dim_y, py)
        return Range((x0, y0, x1, y1))

    # preview -----------------------------------------------------------------
    def refresh(self):
        """Refit (if the unit, channels or box changed) and redraw."""
        v = self.view
        if self.box is None or not v.cluster_ids or v.channel_ids is None:
            self.current = None
            self._hide()
            return
        cid = v.cluster_ids[0]
        data = self._unit_data(cid)
        if not len(data.spike_ids):
            self._hide()
            return
        dim_x, dim_y = self._dims(self.box)
        kind = self._kind(dim_x, dim_y)
        fkey = (data.key, self.box, self.per_epoch)
        if fkey not in self._fits:
            epochs = self._get_epochs()
            ep = epoch_index(data.times, epochs)
            x = np.asarray(self._axis(data, dim_x, cid).data, float)
            y = np.asarray(self._axis(data, dim_y, cid).data, float)
            self._fits[fkey] = fit_box(x, y, ep, len(epochs), kind, self.per_epoch)
        self.current = Bunch(cid=cid, data=data, fit=self._fits[fkey])
        self.redraw()

    def redraw(self):
        c, v = self.current, self.view
        if c is None:
            return
        k = self.sigma
        c.mask = c.fit.d > k
        out = np.flatnonzero(c.mask)
        # Draw the outside spikes at the density the FeatureView draws the unit (it shows a
        # subset of n_spikes_features), so red marks the share of the cloud that goes; but
        # at least MIN_DRAW of them, so a small cut is still visible.
        n_view = getattr(self.controller, "n_spikes_features", None) or len(c.mask)
        n_draw = round(len(out) * min(1., n_view / len(c.mask)))
        n_draw = min(len(out), N_DRAW, max(n_draw, MIN_DRAW))
        if n_draw < len(out):
            out = np.sort(np.random.default_rng(0).choice(out, n_draw, replace=False))
        dim_x, dim_y = self._dims(self.box)

        # The chosen box.
        a = .985
        self.box_visual.reset_batch()
        self.box_visual.add_batch_data(
            pos=_segments(np.array([[-a, -a], [a, -a], [a, a], [-a, a], [-a, -a]]),
                          LINE_WIDTH_NDC / 2),
            color=BOX_COLOR, data_bounds=None, box_index=self.box)

        # The contour(s).
        r = self._range(self._axis(c.data, dim_x, c.cid), self._axis(c.data, dim_y, c.cid),
                        dim_x, dim_y)
        self.contour_visual.reset_batch()
        epochs = self._get_epochs()
        only_pooled = all(p.epoch is None for p in c.fit.parts)
        for poly, e in contour_lines(c.fit, k, epochs):
            color = contour_color(0 if only_pooled else e)
            self.contour_visual.add_batch_data(
                pos=_segments(r.apply(poly), LINE_WIDTH_NDC), color=color, data_bounds=None,
                box_index=self.box)

        # The spikes outside, in every box: where the noise sits in the other projections.
        self.outside_visual.reset_batch()
        if len(out):
            size = max(getattr(v, "_marker_size", 5.), 3.)
            for i, j, dx, dy in v._iter_subplots():
                pos = self._ndc(c.data, dx, dy, c.cid, out)
                self.outside_visual.add_batch_data(
                    x=pos[:, 0], y=pos[:, 1], color=OUTSIDE_COLOR, size=size,
                    data_bounds=None, box_index=(i, j))
        for vis in (self.box_visual, self.contour_visual, self.outside_visual):
            v.canvas.update_visual(vis)
            vis.show()
        if not len(out):
            self.outside_visual.hide()

        n, n_out = len(c.mask), int(c.mask.sum())
        how = {"ellipse": "per-epoch ellipses" if self.per_epoch else "ellipse"}.get(
            c.fit.kind, "per-epoch band")
        legend = ""
        if not only_pooled:
            legend = " (" + ", ".join(
                f"e{p.epoch} {CONTOUR_NAMES[p.epoch % len(CONTOUR_NAMES)]}"
                if p.epoch is not None else "pooled grey" for p in c.fit.parts) + ")"
        v.ex_status = (f"| contour {dim_x} x {dim_y}, {how}{legend}, {k:.2f} sigma: unit "
                       f"{c.cid}, {n_out} of {n} spikes outside "
                       f"({100 * n_out / max(n, 1):.1f}%)")
        v.update_status()
        v.canvas.update()

    def _hide(self):
        for vis in (self.box_visual, self.contour_visual, self.outside_visual):
            vis.hide()
        self.view.ex_status = ""
        self.view.update_status()
        self.view.canvas.update()

    # controls ----------------------------------------------------------------
    def set_box(self, box):
        self.box = None if box is None else tuple(int(b) for b in box)
        self.refresh()

    def set_sigma(self, sigma):
        self.sigma = float(np.clip(sigma, *SIGMA_RANGE))
        if self.current is not None:
            self.redraw()

    def set_per_epoch(self, checked):
        self.per_epoch = bool(checked)
        self.refresh()

    def on_mouse_click(self, e):
        if tuple(e.modifiers) != ("Shift",):
            return
        if e.button == "Left":
            ndc = self.view.canvas.window_to_ndc(e.pos)
            self.on_active(self)
            self.set_box(self.view.canvas.grid.get_closest_box(ndc))
        elif e.button == "Right":
            self.set_box(None)

    def on_mouse_wheel(self, e):
        if tuple(e.modifiers) == ("Shift",) and self.box is not None and e.delta:
            self.set_sigma(self.sigma + SIGMA_STEP * np.sign(e.delta))

    # split -------------------------------------------------------------------
    def split_plan(self):
        """-> (spike_ids, rel) for phy's split, rel 0 = inside, 1 = outside; or None."""
        c = self.current
        if c is None:
            logger.warning("Contour split: shift+click a FeatureView box first.")
            return None
        sup = self.controller.supervisor
        if c.cid not in sup.selected:
            logger.warning("Contour split: the preview is for unit %d, which is no longer "
                           "selected.", c.cid)
            return None
        spike_ids = np.asarray(c.data.spike_ids, np.int64)
        if len(spike_ids) != len(sup.clustering.spikes_per_cluster[c.cid]):
            logger.warning("Contour split: the FeatureView has features for %d of the unit's "
                           "%d spikes; not splitting.", len(spike_ids),
                           len(sup.clustering.spikes_per_cluster[c.cid]))
            return None
        mask = c.fit.d > self.sigma
        if not mask.any():
            logger.warning("Contour split: no spikes outside %.2f sigma.", self.sigma)
            return None
        if mask.all():
            logger.warning("Contour split: every spike is outside %.2f sigma.", self.sigma)
            return None
        return spike_ids, mask.astype(np.int64)

    def split(self):
        plan = self.split_plan()
        if plan is None:
            return
        spike_ids, rel = plan
        sup = self.controller.supervisor
        # phy numbers the pieces in rel order: inside gets new_cluster_id(), outside the next.
        inside = sup.clustering.new_cluster_id()
        outside = inside + 1
        logger.info("Contour split of unit %d at %.2f sigma: %d spikes inside -> %d, %d "
                    "outside -> %d (%s).", self.current.cid, self.sigma, int((rel == 0).sum()),
                    inside, int(rel.sum()), outside, OUTSIDE_LABEL)
        # Through phy's task queue, as its own split action goes, so both steps sit in the
        # undo history. phy follows a split by selecting both pieces (TaskLogger._after_split,
        # run once the split is done, i.e. after anything queued here). Replace that, for this
        # split only, by selecting the inside piece, so curation continues on the cleaned unit.
        #
        # Then label the outside piece, but only once that select has completed (the cluster
        # view answers asynchronously), for two reasons:
        # - While the split is being processed, its completion handler still listens for
        #   cluster events. A label queued inside that chain is taken for the end of the
        #   split, and phy's follow-up then selects the label's (empty) new clusters, leaving
        #   nothing selected.
        # - Ctrl+Z on the label reselects whatever was selected before the label: the inside
        #   piece, rather than the parent, which no longer exists.
        tl = sup.task_logger
        st = dict(in_split=True, selected=False, labelled=False)

        def label():
            st["labelled"] = True
            tl.enqueue(sup, "label", "group", OUTSIDE_LABEL, cluster_ids=[outside])

        def after_select(task, output):
            if list(task[2][0]) != [inside]:
                return                           # someone else's select: keep waiting
            del tl._after_select
            st["selected"] = True
            if not st["in_split"]:
                label()                          # TaskLogger processes it next

        def after_split(task, output):
            del tl._after_split                  # back to phy's own for the next split
            tl._after_select = after_select
            tl.enqueue(sup.cluster_view, "select", [inside])

        tl._after_split = after_split
        tl.enqueue(sup, "split", spike_ids, rel)
        try:
            tl.process()
        finally:
            st["in_split"] = False
            tl.__dict__.pop("_after_split", None)  # if the split failed before its follow-up
        if st["selected"] and not st["labelled"]:  # the select completed synchronously
            tl.__dict__.pop("_after_select", None)
            label()
            tl.process()
        sup.cluster_view.scroll_to(inside)


# --------------------------------------------------------------------------- #
# Plugin
# --------------------------------------------------------------------------- #
class FeatureContourPlugin(IPlugin):
    def attach_to_controller(self, controller):
        # phy attaches every plugin named in phy_config.py *plus* those passed to the
        # controller, so a plugin listed in both is attached twice. Only the first counts.
        if getattr(controller, "feature_contour_plugin", None) is not None:
            return
        model = controller.model
        epochs_cache = []

        def get_epochs():
            ed = getattr(controller, "epoch_drift", None)    # the epoch_drift plugin's
            if ed is not None:
                return list(ed.epochs)
            if not epochs_cache:
                duration = float(model.duration)
                if load_epochs is not None:
                    epochs, source = load_epochs(Path(controller.dir_path), duration)
                else:  # pragma: no cover
                    epochs, source = [(0., duration)], "one epoch"
                logger.info("feature_contour: %d epochs (%s)", len(epochs), source)
                epochs_cache.extend(epochs)
            return epochs_cache

        # One tool per FeatureView (a layout can hold several: "FeatureView (1)", ...), but
        # one set of actions, in a Contour menu, acting on the view last shift+clicked.
        # Per-view actions would register alt+x once per view: Qt fires neither of two
        # actions sharing a shortcut, and the `:cx` snippet went to whichever view was
        # attached last, which need not be the one with the contour.
        self.tools, self.active = [], None
        controller.feature_contour_plugin = self
        self.per_epoch = False

        def activate(tool):
            self.active = tool
            controller.feature_contour = tool    # for tests and the IPython view

        def active():
            if self.active is None or self.active.view._closed:
                live = [t for t in self.tools if not t.view._closed]
                with_box = [t for t in live if t.box is not None]
                activate((with_box or live or [None])[0])
            return self.active

        @connect
        def on_view_attached(view, gui):
            if not isinstance(view, FeatureView) or getattr(view, "_contour", None):
                return
            tool = ContourTool(view, controller, get_epochs)
            tool.per_epoch = self.per_epoch
            tool.on_active = activate
            view._contour = tool
            self.tools.append(tool)
            if self.active is None:
                activate(tool)

        def on_active(f):
            def run(*args):
                tool = active()
                if tool is None:
                    logger.warning("Contour: no FeatureView is open.")
                    return
                return f(tool, *args)
            run.__name__, run.__doc__ = f.__name__, f.__doc__   # phy names actions by these
            return run

        @on_active
        def contour_split(tool):
            """Split the selected unit along the contour: outside -> noise, inside kept
            and selected."""
            tool.split()

        @on_active
        def contour_sigma(tool, sigma):
            """Contour level in sigma. Example: `3`"""
            tool.set_sigma(sigma)

        @on_active
        def contour_sigma_up(tool):
            """Widen the contour."""
            tool.set_sigma(tool.sigma + SIGMA_STEP)

        @on_active
        def contour_sigma_down(tool):
            """Tighten the contour."""
            tool.set_sigma(tool.sigma - SIGMA_STEP)

        @on_active
        def contour_clear(tool):
            """Remove the contour."""
            tool.set_box(None)

        def contour_per_epoch_ellipses(checked):
            """Off-diagonal boxes: one ellipse per drift epoch."""
            self.per_epoch = bool(checked)
            for t in self.tools:
                t.set_per_epoch(self.per_epoch)

        @connect
        def on_gui_ready(sender, gui):
            if sender is not controller:
                return
            from phy.gui import Actions
            a = Actions(gui, name="Contour", menu="&Contour")
            self.actions = controller.feature_contour_actions = a
            a.add(contour_split, shortcut="alt+x", alias="cx")
            a.add(contour_sigma, alias="sig", prompt=True, n_args=1,
                  prompt_default=lambda: f"{active().sigma:g}" if active() else "3")
            a.add(contour_sigma_up, shortcut="alt+shift+up")
            a.add(contour_sigma_down, shortcut="alt+shift+down")
            a.separator()
            a.add(contour_per_epoch_ellipses, checkable=True, checked=self.per_epoch)
            a.add(contour_clear)
