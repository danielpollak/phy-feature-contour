"""GUI check for feature_contour on a COPY of a sort (phy3 env). Opens a phy window.

    python tests/gui_check.py COPY_OF_KILOSORT_DIR OUT_DIR

Selects the largest good unit, previews an ellipse (box 0,1), per-epoch ellipses and a
per-epoch band (box 1,1), splits at 2.75 sigma, checks the pieces, undoes twice, and closes
without saving. Screenshots go to OUT_DIR. Point it at a copy: phy writes its .phy cache
into the sort folder. phy's global window layout is left alone (GUIState.save is patched).
"""
import sys, time, numpy as np
from pathlib import Path
from phy.gui.state import GUIState
GUIState.save = lambda self, *a, **k: None          # leave ~/.phy/TemplateGUI/state.json alone
from phy.apps.template import TemplateController
from phy.gui.qt import create_app, QApplication
from phylib.io.model import load_model
from phylib.utils import Bunch
from phy.cluster.views import FeatureView
ks = Path(sys.argv[1]); out = Path(sys.argv[2])
create_app(); app = QApplication.instance()
def pump(n=200):
    t=time.time()
    while time.time()-t < .6: app.processEvents()
def snap(name):
    v.canvas.update(); pump(); v.canvas.grabFramebuffer().save(str(out/name)); print('saved', name, flush=True)
c = TemplateController(model=load_model(ks/"params.py"), dir_path=ks,
                       plugins=["EpochDriftPlugin", "FeatureContourPlugin"],
                       plugin_dirs=[str(Path(__file__).resolve().parents[2])], clear_state=False)
gui = c.create_gui(); gui.show()
t0 = time.time()
while not c.supervisor.cluster_view.is_ready() and time.time()-t0 < 120: app.processEvents()
from phy.cluster.views import FeatureView as _FV
if len([x for x in gui.views if isinstance(x, _FV)]) < 2:   # two FeatureViews, as in a saved layout
    gui.create_and_add_view("FeatureView"); pump()
fvs = [x for x in gui.views if isinstance(x, _FV)]
print("feature views", [x.name for x in fvs], flush=True)
sup = c.supervisor; v = fvs[0]; tool = v._contour
spc = sup.clustering.spikes_per_cluster
good = [x for x in sup.clustering.cluster_ids if sup.cluster_meta.get("group", x) == "good"]
cid = max(good, key=lambda x: len(spc[x]))
print("unit", cid, "n", len(spc[cid]), "epochs", tool._get_epochs())
sup.select([cid]); t0=time.time()
while sup.selected != [cid] and time.time()-t0 < 30: app.processEvents()
pump(400)
# shift+click on box (0, 1) through the mouse handler
w, h = v.canvas.width(), v.canvas.height(); r, cc = v.n_rows, v.n_cols
def click(i, j, button="Left"):
    x = -1 + (2*j+1)/cc; y = 1 - (2*i+1)/r
    tool.on_mouse_click(Bunch(modifiers=("Shift",), button=button, pos=((x+1)/2*w, (1-y)/2*h)))
click(0, 1); pump()
print(flush=True); print("box", tool.box, "dims", v.grid_dim[0][1], "kind", tool.current.fit.kind, "status:", v.ex_status)
tool.on_mouse_wheel(Bunch(modifiers=("Shift",), delta=-1.)); pump()
print("after wheel down sigma", tool.sigma, v.ex_status)
snap("fc_ellipse.png")
c.feature_contour_actions.run("contour_per_epoch_ellipses", True); pump()
print("per-epoch ellipses", [p.epoch for p in tool.current.fit.parts], v.ex_status, flush=True)
snap("fc_ellipse_epochs.png")
c.feature_contour_actions.run("contour_per_epoch_ellipses", False)
c.feature_contour_actions.run("contour_sigma", 2.75)
click(1, 1); pump()     # diagonal: time,1A
print("diag", v.grid_dim[1][1], tool.current.fit.kind, [p.epoch for p in tool.current.fit.parts], v.ex_status)
snap("fc_band.png")
# split
parent_group = sup.cluster_meta.get("group", cid)
mask = tool.current.fit.d > tool.sigma
spikes = np.asarray(tool.current.data.spike_ids)
before = set(sup.clustering.cluster_ids)
from phy.gui.qt import Qt
from PyQt5.QtTest import QTest
gui.activateWindow(); gui.raise_(); pump()
QTest.keyClick(gui, Qt.Key_X, Qt.AltModifier)
t0=time.time()
while (set(sup.clustering.cluster_ids) == before or sup.selected == [cid] or len(sup.selected) != 1) and time.time()-t0 < 30: app.processEvents()
pump(400)
new = sorted(set(sup.clustering.cluster_ids) - before)
pump(); pump(); print("new", new, "selected", sup.selected, "waited", round(time.time()-t0,1))
for n_ in new:
    s = spc[n_]
    print(" ", n_, len(s), sup.cluster_meta.get("group", n_), "all outside" if np.isin(s, spikes[mask]).all() else "all inside" if np.isin(s, spikes[~mask]).all() else "MIXED")
print("expected outside", mask.sum(), "inside", (~mask).sum(), "parent group", parent_group)
snap("fc_after.png")
sup.actions.run('undo'); pump(); print('after undo 1: groups', {n_: sup.cluster_meta.get('group', n_) for n_ in new}, 'selected', sup.selected, flush=True); sup.actions.run('undo'); pump(); pump()
print("after 2 undos: parent back", cid in sup.clustering.cluster_ids, "parent group", sup.cluster_meta.get("group", cid), "new gone", not (set(new) & set(sup.clustering.cluster_ids)), "selected", sup.selected)
sup._is_dirty = False
gui.close()
