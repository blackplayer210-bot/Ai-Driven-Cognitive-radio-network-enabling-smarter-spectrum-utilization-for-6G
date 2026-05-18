import sys
import time
import threading
from collections import deque

import numpy as np
from PyQt6 import QtWidgets, QtCore, QtGui  # type: ignore
import pyqtgraph as pg
import torch


try:
    from crns_research_v7 import LIVE_STATE, LIVE_LOCK, run_once, cfg # type: ignore
except ImportError:
    print("Error: Make sure crns_research_v7.py is in the same folder!")
    sys.exit()


pg.setConfigOption("background", "#05070a")
pg.setConfigOption("foreground", "#00ffcc")

HISTORY_LEN = 500   


# =============================================================
# WORKER THREAD
# =============================================================
class SimulationWorker(QtCore.QThread):
   
    finished = QtCore.pyqtSignal()

    def __init__(self, mode: str = "RL"):
        super().__init__()
        self.mode = mode
        self._stop_flag = False

    def stop(self):
        self._stop_flag = True

    def run(self):
        run_once(cfg, self.mode)
        self.finished.emit()


# =============================================================
# DEMO THREAD (للاختبار بدون تشغيل المحاكاة الكاملة)
# =============================================================
class DemoThread(threading.Thread):
    """يُولّد بيانات وهمية لاختبار الواجهة فقط."""
    def __init__(self):
        super().__init__(daemon=True)
        self._stop = False

    def stop(self):
        self._stop = True

    def run(self):
        step = 0
        while not self._stop:
            with LIVE_LOCK:
                LIVE_STATE["reward"]     = float(np.sin(step * 0.07) * 2.5)
                LIVE_STATE["throughput"] = int(step * 1.3 % 300)
                LIVE_STATE["step"]       = step
                LIVE_STATE["collision"]  = int(step * 0.4 % 50)
                LIVE_STATE["su_collision"] = int(step * 0.2 % 30)
                LIVE_STATE["spectrum"]   = np.abs(np.random.randn(64)) * 0.5
                LIVE_STATE["pu_state"]   = (np.random.rand(64) > 0.75).astype(int)
                LIVE_STATE["backlog"]    = list(np.random.randint(0, 40, 12))
                LIVE_STATE["episode"]    = min(step // 50, cfg.episodes - 1)
            step += 1
            time.sleep(0.04)


# =============================================================
# MAIN WINDOW
# =============================================================
class CRNCommandCenter(QtWidgets.QMainWindow):

    NEON     = "#00ffcc"
    NEON_DIM = "#007755"
    BG_DARK  = "#05070a"
    BG_PANEL = "#0b1219"
    RED      = "#ff4455"
    YELLOW   = "#fbff00"
    GREEN    = "#00ff66"
    BLUE     = "#00d9ff"
    PURPLE   = "#bb44ff"
    ORANGE   = "#ff9900"

    STYLESHEET = """
        QMainWindow, QWidget { background-color: #05070a; }
        QFrame#StatsPanel {
            background-color: #0b1219;
            border-left: 2px solid #00ffcc;
            border-radius: 4px;
        }
        QLabel {
            color: #00ffcc;
            font-family: 'Segoe UI';
            font-weight: bold;
            font-size: 12px;
        }
        QLabel#StatVal {
            color: #ffffff;
            font-family: 'Consolas';
            font-size: 13px;
            font-weight: normal;
        }
        QLabel#StatusLabel {
            font-size: 13px;
            padding: 4px 8px;
            border-radius: 4px;
        }
        QLCDNumber {
            color: #00ffcc;
            background-color: #0b1219;
            border: 1px solid #00ffcc;
            border-radius: 5px;
        }
        QPushButton {
            color: #00ffcc;
            font-size: 13px;
            font-weight: bold;
            background-color: #0b1219;
            border: 1px solid #00ffcc;
            border-radius: 5px;
            padding: 6px 14px;
        }
        QPushButton:hover  { background-color: #00ffcc; color: #000; }
        QPushButton:disabled { color: #336655; border-color: #336655; background: #05070a; }
        QPushButton#StopBtn {
            color: #ff4455;
            border-color: #ff4455;
        }
        QPushButton#StopBtn:hover { background-color: #ff4455; color: #000; }
        QComboBox {
            color: #00ffcc;
            background-color: #0b1219;
            border: 1px solid #00ffcc;
            border-radius: 4px;
            padding: 4px 8px;
            font-size: 13px;
            font-weight: bold;
        }
        QComboBox QAbstractItemView {
            background-color: #0b1219;
            color: #00ffcc;
            selection-background-color: #00ffcc;
            selection-color: #000;
        }
        QProgressBar {
            background-color: #0b1219;
            border: 1px solid #00ffcc;
            border-radius: 4px;
            text-align: center;
            color: #000;
            font-weight: bold;
        }
        QProgressBar::chunk { background-color: #00ffcc; border-radius: 3px; }
        QSplitter::handle { background-color: #00ffcc; width: 1px; }
    """

    def __init__(self):
        super().__init__()
        self.setWindowTitle("CRN Research Command Center  v5.0")
        self.resize(1680, 980)
        self.setStyleSheet(self.STYLESHEET)

        self._worker     = None
        self._demo_thread = None
        self._running    = False

        # ---- historique (deque = O(1) append/pop) ----
        self._h_reward  = deque(maxlen=HISTORY_LEN)
        self._h_tp      = deque(maxlen=HISTORY_LEN)
        self._h_backlog = deque(maxlen=HISTORY_LEN)
        self._h_pu_col  = deque(maxlen=HISTORY_LEN)
        self._h_su_col  = deque(maxlen=HISTORY_LEN)
        self._waterfall = np.zeros((64, 80), dtype=np.float32)

        self._build_ui()

        # ---- timer ----
        self._timer = QtCore.QTimer()
        self._timer.timeout.connect(self._update_ui)

    
        root = QtWidgets.QWidget()
        self.setCentralWidget(root)
        root_layout = QtWidgets.QHBoxLayout(root)
        root_layout.setSpacing(6)
        root_layout.setContentsMargins(8, 8, 8, 8)

        # ====================== LEFT: plots ======================
        left = QtWidgets.QWidget()
        gl = QtWidgets.QGridLayout(left)
        gl.setSpacing(6)

        # --- row 0: 4 LCD counters ---
        hdr = QtWidgets.QHBoxLayout()
        self._lcd_reward  = self._make_lcd("REWARD / STEP")
        self._lcd_tp      = self._make_lcd("THROUGHPUT")
        self._lcd_steps   = self._make_lcd("GLOBAL STEP")
        self._lcd_episode = self._make_lcd("EPISODE")
        for w in [self._lcd_reward, self._lcd_tp, self._lcd_steps, self._lcd_episode]:
            hdr.addWidget(w)
        gl.addLayout(hdr, 0, 0, 1, 2)

        # --- row 1: spectrum | waterfall ---
        self._spec_plot = self._make_plot("LIVE SPECTRUM ENERGY")
        self._spec_bar  = pg.BarGraphItem(
            x=np.arange(64), height=np.zeros(64), width=0.7,
            brush=pg.mkBrush(self.YELLOW + "cc")
        )
        # threshold line for reference
        self._spec_thresh = pg.InfiniteLine(
            pos=0.5, angle=0, movable=False,
            pen=pg.mkPen(self.RED, width=1, style=QtCore.Qt.PenStyle.DashLine)
        )
        self._spec_plot.addItem(self._spec_bar)
        self._spec_plot.addItem(self._spec_thresh)
        self._spec_plot.setLabel("bottom", "Channel")
        self._spec_plot.setLabel("left",   "Energy")

        self._wfall_plot = self._make_plot("PU OCCUPANCY WATERFALL")
        self._wfall_img  = pg.ImageItem()
        cmap = pg.colormap.get("viridis")
        self._wfall_img.setLookupTable(cmap.getLookupTable(nPts=256))
        self._wfall_plot.addItem(self._wfall_img)
        self._wfall_plot.setLabel("bottom", "Time →")
        self._wfall_plot.setLabel("left",   "Channel")

        gl.addWidget(self._spec_plot,  1, 0)
        gl.addWidget(self._wfall_plot, 1, 1)

        # --- row 2: reward | throughput ---
        self._rew_plot  = self._make_plot("AI REWARD  (per step, rolling)")
        self._rew_curve = self._rew_plot.plot(pen=pg.mkPen(self.GREEN,  width=2))
        self._rew_plot.setLabel("left", "Reward")

        self._tp_plot   = self._make_plot("NETWORK THROUGHPUT")
        self._tp_curve  = self._tp_plot.plot(pen=pg.mkPen(self.BLUE,   width=2))
        self._tp_plot.setLabel("left", "Packets/slot")

        gl.addWidget(self._rew_plot, 2, 0)
        gl.addWidget(self._tp_plot,  2, 1)

        # --- row 3: backlog | collisions ---
        self._bl_plot   = self._make_plot("AVG QUEUE BACKLOG")
        self._bl_curve  = self._bl_plot.plot(pen=pg.mkPen(self.PURPLE, width=2))
        self._bl_plot.setLabel("left", "Packets")

        self._col_plot     = self._make_plot("COLLISION RATES")
        self._pu_col_curve = self._col_plot.plot(pen=pg.mkPen(self.RED,    width=2),
                                                  name="PU coll")
        self._su_col_curve = self._col_plot.plot(pen=pg.mkPen(self.ORANGE, width=2),
                                                  name="SU coll")
        legend = self._col_plot.addLegend(offset=(10, 10))
        legend.addItem(self._pu_col_curve, "PU collision")
        legend.addItem(self._su_col_curve, "SU collision")
        self._col_plot.setLabel("left", "Count")

        gl.addWidget(self._bl_plot,  3, 0)
        gl.addWidget(self._col_plot, 3, 1)

        # --- row 4: progress bar ---
        self._progress = QtWidgets.QProgressBar()
        self._progress.setRange(0, cfg.episodes)
        self._progress.setValue(0)
        self._progress.setFixedHeight(22)
        self._progress.setFormat("Episode  %v / " + str(cfg.episodes))
        gl.addWidget(self._progress, 4, 0, 1, 2)

        # --- row 5: controls ---
        ctrl = QtWidgets.QHBoxLayout()

        mode_lbl = QtWidgets.QLabel("MODE:")
        self._mode_combo = QtWidgets.QComboBox()
        self._mode_combo.addItems(["RL", "RANDOM", "GREEDY"])
        self._mode_combo.setFixedWidth(120)

        self._launch_btn = QtWidgets.QPushButton("⚡  LAUNCH SIMULATION")
        self._launch_btn.setFixedHeight(48)
        self._launch_btn.clicked.connect(self._on_launch)

        self._demo_btn = QtWidgets.QPushButton("🔬  DEMO MODE")
        self._demo_btn.setFixedHeight(48)
        self._demo_btn.clicked.connect(self._on_demo)

        self._stop_btn = QtWidgets.QPushButton("■  STOP")
        self._stop_btn.setObjectName("StopBtn")
        self._stop_btn.setFixedHeight(48)
        self._stop_btn.setEnabled(False)
        self._stop_btn.clicked.connect(self._on_stop)

        ctrl.addWidget(mode_lbl)
        ctrl.addWidget(self._mode_combo)
        ctrl.addSpacing(12)
        ctrl.addWidget(self._launch_btn, stretch=3)
        ctrl.addWidget(self._demo_btn,   stretch=2)
        ctrl.addWidget(self._stop_btn,   stretch=1)
        gl.addLayout(ctrl, 5, 0, 1, 2)

        # row stretch
        for r in range(1, 4):
            gl.setRowStretch(r, 1)

        root_layout.addWidget(left, stretch=4)

        # ====================== RIGHT: stats panel ======================
        panel = QtWidgets.QFrame()
        panel.setObjectName("StatsPanel")
        panel.setFixedWidth(268)
        pl = QtWidgets.QVBoxLayout(panel)
        pl.setSpacing(10)
        pl.setContentsMargins(12, 12, 12, 12)

        # Status badge
        status_row = QtWidgets.QHBoxLayout()
        QtWidgets.QLabel("STATUS:", parent=panel)
        self._status_lbl = QtWidgets.QLabel("IDLE")
        self._status_lbl.setObjectName("StatusLabel")
        self._set_status("IDLE")
        status_row.addWidget(QtWidgets.QLabel("STATUS:"))
        status_row.addWidget(self._status_lbl)
        pl.addLayout(status_row)

        pl.addWidget(self._hsep())
        pl.addWidget(self._section("▼  REAL-TIME METRICS"))
        self._sv_pu_col  = self._stat_row(pl, "PU Collisions:")
        self._sv_su_col  = self._stat_row(pl, "SU Collisions:")
        self._sv_pkt_ok  = self._stat_row(pl, "Packets TX:")
        self._sv_backlog = self._stat_row(pl, "Avg Backlog:")
        self._sv_reward  = self._stat_row(pl, "Last Reward:")

        pl.addWidget(self._hsep())
        pl.addWidget(self._section("▼  SYSTEM INFO"))

        dev = "CUDA  " + torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        self._stat_row(pl, "Compute:", dev)
        self._stat_row(pl, "Channels:", str(cfg.n_channels))
        self._stat_row(pl, "SU Nodes:", str(cfg.n_su))
        self._stat_row(pl, "Sensing:", "CNN" if cfg.use_cnn_sensing else "Energy")
        self._stat_row(pl, "Fading:", cfg.fading.capitalize())
        self._stat_row(pl, "Episodes:", str(cfg.episodes))
        self._stat_row(pl, "Steps/Ep:", str(cfg.steps_per_episode))

        pl.addWidget(self._hsep())
        pl.addWidget(self._section("▼  RL HYPERPARAMS"))
        self._stat_row(pl, "γ (gamma):", f"{cfg.gamma}")
        self._stat_row(pl, "LR:", f"{cfg.lr}")
        self._stat_row(pl, "Batch:", f"{cfg.batch_size}")
        self._stat_row(pl, "Replay cap:", f"{cfg.replay_capacity:,}")
        self._stat_row(pl, "ε start:",   f"{cfg.eps_start}")
        self._stat_row(pl, "ε end:",     f"{cfg.eps_end}")
        self._stat_row(pl, "Warmup:",    f"{cfg.warmup_steps:,}")

        pl.addStretch()
        root_layout.addWidget(panel, stretch=1)

    # ----------------------------------------------------------
    # helpers
    # ----------------------------------------------------------
    def _make_plot(self, title: str) -> pg.PlotWidget:
        p = pg.PlotWidget(title=f"<span style='color:#00ffcc;font-size:11px'>{title}</span>")
        p.showGrid(x=True, y=True, alpha=0.25)
        p.enableAutoRange()
        p.getAxis("bottom").setPen(pg.mkPen(self.NEON_DIM))
        p.getAxis("left").setPen(pg.mkPen(self.NEON_DIM))
        return p

    def _make_lcd(self, title: str) -> QtWidgets.QWidget:
        vb  = QtWidgets.QVBoxLayout()
        lbl = QtWidgets.QLabel(title)
        lbl.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        lcd = QtWidgets.QLCDNumber()
        lcd.setDigitCount(8)
        lcd.setMinimumHeight(60)
        lcd.setSmallDecimalPoint(True)
        vb.addWidget(lbl)
        vb.addWidget(lcd)
        w = QtWidgets.QWidget()
        w.setLayout(vb)
        w._lcd = lcd         
        return w

    def _stat_row(self, layout, label: str, default: str = "—") -> QtWidgets.QLabel:
        row = QtWidgets.QHBoxLayout()
        l   = QtWidgets.QLabel(label)
        v   = QtWidgets.QLabel(default)
        v.setObjectName("StatVal")
        v.setAlignment(QtCore.Qt.AlignmentFlag.AlignRight)
        row.addWidget(l)
        row.addWidget(v)
        layout.addLayout(row)
        return v

    def _section(self, text: str) -> QtWidgets.QLabel:
        lbl = QtWidgets.QLabel(text)
        lbl.setStyleSheet("color:#00ffcc; font-size:11px; font-weight:bold;")
        return lbl

    def _hsep(self) -> QtWidgets.QFrame:
        line = QtWidgets.QFrame()
        line.setFrameShape(QtWidgets.QFrame.Shape.HLine)
        line.setStyleSheet("color: #1a3030;")
        return line

    def _set_status(self, text: str):
        colors = {
            "IDLE":    ("color:#888; background:#111;"),
            "DEMO":    ("color:#fbff00; background:#222200;"),
            "RUNNING": ("color:#000;   background:#00ffcc;"),
            "DONE":    ("color:#000;   background:#00ff66;"),
            "STOPPED": ("color:#ff4455; background:#330011;"),
        }
        self._status_lbl.setText(text)
        self._status_lbl.setStyleSheet(
            "QLabel#StatusLabel {" + colors.get(text, colors["IDLE"]) + "}"
        )

    # ----------------------------------------------------------
    # control slots
    # ----------------------------------------------------------
    def _on_launch(self):
        if self._running:
            return
        self._stop_demo()
        self._clear_history()
        self._progress.setValue(0)

        mode = self._mode_combo.currentText()
        self._worker = SimulationWorker(mode)
        self._worker.finished.connect(self._on_sim_finished)
        self._worker.start()                       

        self._running = True
        self._timer.start(33)                     
        self._launch_btn.setEnabled(False)
        self._demo_btn.setEnabled(False)
        self._stop_btn.setEnabled(True)
        self._mode_combo.setEnabled(False)
        self._set_status("RUNNING")

    def _on_demo(self):
        if self._running:
            return
        self._clear_history()
        self._progress.setValue(0)
        self._demo_thread = DemoThread()
        self._demo_thread.start()

        self._running = True
        self._timer.start(33)
        self._launch_btn.setEnabled(False)
        self._demo_btn.setEnabled(False)
        self._stop_btn.setEnabled(True)
        self._mode_combo.setEnabled(False)
        self._set_status("DEMO")

    def _on_stop(self):
        if self._worker and self._worker.isRunning():
            self._worker.stop()
            self._worker.quit()
            self._worker.wait(2000)
        self._stop_demo()
        self._timer.stop()
        self._running = False
        self._launch_btn.setEnabled(True)
        self._demo_btn.setEnabled(True)
        self._stop_btn.setEnabled(False)
        self._mode_combo.setEnabled(True)
        self._set_status("STOPPED")

    def _on_sim_finished(self):
        self._timer.stop()
        self._running = False
        self._launch_btn.setEnabled(True)
        self._demo_btn.setEnabled(True)
        self._stop_btn.setEnabled(False)
        self._mode_combo.setEnabled(True)
        self._progress.setValue(cfg.episodes)
        self._set_status("DONE")

    def _stop_demo(self):
        if self._demo_thread and self._demo_thread.is_alive():
            self._demo_thread.stop()
            self._demo_thread = None

    def _clear_history(self):
        for h in [self._h_reward, self._h_tp, self._h_backlog,
                  self._h_pu_col, self._h_su_col]:
            h.clear()
        self._waterfall[:] = 0

    # ----------------------------------------------------------
    # UI refresh (called by QTimer ~30fps)
    # ----------------------------------------------------------
    def _update_ui(self):
        with LIVE_LOCK:
            reward   = float(LIVE_STATE.get("reward",      0.0))
            tp       = int(  LIVE_STATE.get("throughput",  0))
            step     = int(  LIVE_STATE.get("step",        0))
            pu_col   = int(  LIVE_STATE.get("collision",   0))
            su_col   = int(  LIVE_STATE.get("su_collision",0)) 
            episode  = int(  LIVE_STATE.get("episode",     0))
            energies = np.asarray(LIVE_STATE.get("spectrum",  np.zeros(64)), dtype=float)
            pu_state = np.asarray(LIVE_STATE.get("pu_state",  np.zeros(64)), dtype=float)
            backlog  = LIVE_STATE.get("backlog", [0])

        avg_bl = float(np.mean(backlog))

        # ---- LCD counters ----
        self._lcd_reward._lcd.display(f"{reward:.3f}")
        self._lcd_tp._lcd.display(tp)
        self._lcd_steps._lcd.display(step)
        self._lcd_episode._lcd.display(episode)

        # ---- side stats (FIX #2: su_col now updates) ----
        self._sv_pu_col.setText(str(pu_col))
        self._sv_su_col.setText(str(su_col))        
        self._sv_pkt_ok.setText(str(tp))
        self._sv_backlog.setText(f"{avg_bl:.1f}")
        self._sv_reward.setText(f"{reward:.4f}")

        # ---- progress bar ----
        self._progress.setValue(min(episode, cfg.episodes))

        # ---- spectrum bar chart ----
        self._spec_bar.setOpts(height=energies)

        # ---- waterfall ----
        self._waterfall = np.roll(self._waterfall, -1, axis=1)
        self._waterfall[:, -1] = pu_state
        self._wfall_img.setImage(self._waterfall.T, levels=[0, 1])  

        # ---- history curves ----
        self._h_reward.append(reward)
        self._h_tp.append(tp)
        self._h_backlog.append(avg_bl)
        self._h_pu_col.append(pu_col)
        self._h_su_col.append(su_col)

        self._rew_curve.setData(list(self._h_reward))
        self._tp_curve.setData(list(self._h_tp))
        self._bl_curve.setData(list(self._h_backlog))
        self._pu_col_curve.setData(list(self._h_pu_col))
        self._su_col_curve.setData(list(self._h_su_col))


# =============================================================
# ENTRY POINT
# =============================================================
if __name__ == "__main__":
    app = QtWidgets.QApplication(sys.argv)
    win = CRNCommandCenter()
    win.show()
    sys.exit(app.exec())