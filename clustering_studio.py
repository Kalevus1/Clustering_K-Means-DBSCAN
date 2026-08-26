# -*- coding: utf-8 -*-
"""
Día 8 - Clustering Studio  ·  PySide6
-------------------------------------
Un mismo motor de agrupamiento (K-means y DBSCAN) con tres usos, en pestañas:
  🎨 Paleta      -> extrae los colores dominantes de una imagen (K-means sobre píxeles).
  📊 Mis datos   -> agrupa un CSV de 2 columnas (clientes, alumnos, productos...).
  📚 Aprende     -> demo educativa paso a paso (dataset tipo Iris 2D).

Versión de escritorio del sistema web. Todo local, sin internet.
Ejecuta con "ClusteringStudio.bat".
Autor: KALEVI LATVA AIJO ALEGRIA
"""

import sys

import numpy as np
from PIL import Image

from PySide6.QtCore import Qt, QPointF, QRectF
from PySide6.QtGui import QColor, QPainter, QPen, QBrush, QFont
from PySide6.QtWidgets import (
    QApplication, QWidget, QLabel, QPushButton, QComboBox, QSlider, QFileDialog,
    QHBoxLayout, QVBoxLayout, QGridLayout, QTabWidget, QFrame, QPlainTextEdit,
    QMessageBox, QSizePolicy,
)

CLUSTER_COLORS = ["#38bdf8", "#a855f7", "#22c55e", "#f97316", "#e11d48",
                  "#facc15", "#2dd4bf", "#6366f1", "#f472b6", "#84cc16"]
NOISE_COLOR = "#6b7280"


# =====================================================================
#  MOTOR DE CLUSTERING (NumPy)
# =====================================================================
def kmeans(X, k, max_iter=40, seed=None):
    """K-means++ genérico. X: (n, dim) -> (labels, centroids)."""
    rng = np.random.default_rng(seed)
    n = len(X)
    if n == 0 or k <= 0:
        return np.zeros(0, dtype=int), np.zeros((0, X.shape[1] if X.ndim == 2 else 1))
    k = min(k, n)
    # Inicialización k-means++
    centers = [X[rng.integers(n)]]
    for _ in range(1, k):
        d2 = np.min(np.stack([np.sum((X - c) ** 2, axis=1) for c in centers]), axis=0)
        s = d2.sum()
        probs = d2 / s if s > 0 else np.full(n, 1.0 / n)
        centers.append(X[rng.choice(n, p=probs)])
    C = np.array(centers, dtype=float)
    labels = np.full(n, -1, dtype=int)
    for _ in range(max_iter):
        dists = ((X[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)
        new = np.argmin(dists, axis=1)
        for c in range(k):
            m = new == c
            if m.any():
                C[c] = X[m].mean(axis=0)
        if np.array_equal(new, labels):
            labels = new
            break
        labels = new
    return labels, C


def kmeans_history(X, k, max_iter=12, seed=None):
    """Historial de iteraciones para la demo: lista de (labels, centroids)."""
    rng = np.random.default_rng(seed)
    n = len(X)
    if n == 0 or k <= 0:
        return []
    k = min(k, n)
    C = X[rng.choice(n, size=k, replace=False)].astype(float).copy()
    history = []
    for _ in range(max_iter):
        dists = ((X[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)
        labels = np.argmin(dists, axis=1)
        history.append((labels.copy(), C.copy()))
        newC = C.copy()
        for c in range(k):
            m = labels == c
            if m.any():
                newC[c] = X[m].mean(axis=0)
        if np.allclose(newC, C):
            break
        C = newC
    return history


def dbscan(X, eps, min_pts):
    """DBSCAN genérico. -1 = ruido. -> (labels, n_clusters, n_noise)."""
    n = len(X)
    if n == 0:
        return np.zeros(0, dtype=int), 0, 0
    D = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(axis=2))
    labels = np.full(n, -2, dtype=int)   # -2 = sin visitar
    cid = 0
    for i in range(n):
        if labels[i] != -2:
            continue
        neighbors = list(np.where(D[i] <= eps)[0])
        if len(neighbors) < min_pts:
            labels[i] = -1
            continue
        labels[i] = cid
        k = 0
        while k < len(neighbors):
            j = int(neighbors[k]); k += 1
            if labels[j] == -1:
                labels[j] = cid
            elif labels[j] == -2:
                labels[j] = cid
                nb2 = np.where(D[j] <= eps)[0]
                if len(nb2) >= min_pts:
                    for p in nb2.tolist():
                        if p not in neighbors:
                            neighbors.append(p)
        cid += 1
    labels[labels == -2] = -1
    return labels, cid, int((labels == -1).sum())


def normaliza(arr):
    a = np.asarray(arr, dtype=float)
    mn, mx = a.min(), a.max()
    d = mx - mn if mx > mn else 1.0
    return (a - mn) / d


# =====================================================================
#  WIDGET DE GRÁFICO (scatter con QPainter)
# =====================================================================
class PlotWidget(QWidget):
    def __init__(self, height=280):
        super().__init__()
        self.setMinimumHeight(height)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.pts = None            # (n,2)
        self.labels = None
        self.centroids = None      # (k,2) o None
        self.name_x = "X"
        self.name_y = "Y"

    def set_data(self, pts, labels, centroids=None, name_x="X", name_y="Y"):
        self.pts = np.asarray(pts, dtype=float) if pts is not None and len(pts) else None
        self.labels = labels
        self.centroids = np.asarray(centroids, dtype=float) if centroids is not None and len(centroids) else None
        self.name_x = name_x
        self.name_y = name_y
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, QColor("#020617"))
        pad = 44
        if self.pts is None or len(self.pts) == 0:
            p.setPen(QColor("#6b7280"))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Sin datos para mostrar")
            return

        xs, ys = self.pts[:, 0], self.pts[:, 1]
        minX, maxX = float(xs.min()), float(xs.max())
        minY, maxY = float(ys.min()), float(ys.max())
        rx = (maxX - minX) or 1.0
        ry = (maxY - minY) or 1.0

        def px(x): return pad + (x - minX) / rx * (w - 2 * pad)
        def py(y): return h - pad - (y - minY) / ry * (h - 2 * pad)

        # ejes
        p.setPen(QPen(QColor(148, 163, 184, 140), 1))
        p.drawLine(pad, h - pad, w - pad, h - pad)
        p.drawLine(pad, h - pad, pad, pad)
        p.setFont(QFont("Segoe UI", 7))
        p.setPen(QColor(148, 163, 184, 220))
        for i in range(5):
            t = i / 4
            vx = minX + rx * t
            p.drawText(QRectF(px(vx) - 22, h - pad + 4, 44, 12),
                       Qt.AlignmentFlag.AlignCenter, f"{vx:.1f}")
            vy = minY + ry * t
            p.drawText(QRectF(2, py(vy) - 7, pad - 8, 14),
                       Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, f"{vy:.1f}")
        p.drawText(QRectF(0, h - 16, w, 14), Qt.AlignmentFlag.AlignCenter, self.name_x)
        p.save()
        p.translate(12, h / 2)
        p.rotate(-90)
        p.drawText(QRectF(-60, -7, 120, 14), Qt.AlignmentFlag.AlignCenter, self.name_y)
        p.restore()

        # puntos
        for i in range(len(self.pts)):
            lab = int(self.labels[i]) if self.labels is not None else 0
            col = QColor(NOISE_COLOR) if lab == -1 else QColor(CLUSTER_COLORS[(lab if lab >= 0 else 0) % len(CLUSTER_COLORS)])
            p.setBrush(QBrush(col))
            p.setPen(QPen(QColor("#020617"), 1))
            p.drawEllipse(QPointF(px(xs[i]), py(ys[i])), 5, 5)

        # centroides
        if self.centroids is not None:
            for ci in range(len(self.centroids)):
                col = QColor(CLUSTER_COLORS[ci % len(CLUSTER_COLORS)])
                p.setBrush(QBrush(QColor("#020617")))
                p.setPen(QPen(col, 2))
                cx, cy = px(self.centroids[ci, 0]), py(self.centroids[ci, 1])
                p.drawRect(QRectF(cx - 7, cy - 7, 14, 14))


# =====================================================================
#  PESTAÑA 1: PALETA
# =====================================================================
class PaletaTab(QWidget):
    def __init__(self):
        super().__init__()
        self.pixels = None
        self.paleta = []
        lay = QVBoxLayout(self)

        intro = QLabel("🎨  Sube una imagen y K-means agrupa sus píxeles para darte los "
                       "colores dominantes, con su código HEX listo para copiar.")
        intro.setWordWrap(True); intro.setObjectName("muted")
        lay.addWidget(intro)

        top = QHBoxLayout()
        b = QPushButton("🖼️  Elegir imagen"); b.setObjectName("primary"); b.clicked.connect(self._elegir)
        top.addWidget(b)
        top.addWidget(QLabel("Colores (k):"))
        self.k = QSlider(Qt.Orientation.Horizontal); self.k.setMinimum(2); self.k.setMaximum(10)
        self.k.setValue(6); self.k.setFixedWidth(140); self.k.valueChanged.connect(self._k_changed)
        self.k_lbl = QLabel("6")
        top.addWidget(self.k); top.addWidget(self.k_lbl)
        top.addStretch()
        self.btn_copyall = QPushButton("Copiar todos"); self.btn_copyall.setObjectName("ghost")
        self.btn_copyall.clicked.connect(self._copy_all); self.btn_copyall.setEnabled(False)
        top.addWidget(self.btn_copyall)
        lay.addLayout(top)

        self.info = QLabel("Aún no hay imagen."); self.info.setObjectName("muted")
        lay.addWidget(self.info)

        self.swatches = QGridLayout(); self.swatches.setSpacing(12)
        cont = QWidget(); cont.setLayout(self.swatches)
        lay.addWidget(cont)
        lay.addStretch()

    def _k_changed(self, v):
        self.k_lbl.setText(str(v))
        if self.pixels is not None:
            self._extraer()

    def _elegir(self):
        ruta, _ = QFileDialog.getOpenFileName(self, "Elegir imagen", "",
                                              "Imágenes (*.png *.jpg *.jpeg *.bmp *.gif *.webp)")
        if not ruta:
            return
        try:
            img = Image.open(ruta).convert("RGB")
        except Exception as e:
            QMessageBox.warning(self, "Error", f"No se pudo abrir la imagen:\n{e}")
            return
        img.thumbnail((120, 120))
        self.pixels = np.asarray(img, dtype=float).reshape(-1, 3)
        self._extraer()

    def _extraer(self):
        k = self.k.value()
        labels, C = kmeans(self.pixels, k)
        counts = np.bincount(labels, minlength=len(C))
        total = counts.sum()
        orden = np.argsort(-counts)
        self.paleta = []
        for c in orden:
            if counts[c] == 0:
                continue
            r, g, b = [int(round(v)) for v in C[c]]
            self.paleta.append((f"#{r:02X}{g:02X}{b:02X}", counts[c] / total, r, g, b))
        self._render()

    def _render(self):
        while self.swatches.count():
            it = self.swatches.takeAt(0)
            if it.widget():
                it.widget().deleteLater()
        self.info.setVisible(not self.paleta)
        self.btn_copyall.setEnabled(bool(self.paleta))
        for idx, (hexc, share, r, g, b) in enumerate(self.paleta):
            card = QFrame(); card.setObjectName("swatch"); card.setFixedSize(120, 118)
            card.setCursor(Qt.CursorShape.PointingHandCursor)
            v = QVBoxLayout(card); v.setContentsMargins(0, 0, 0, 0); v.setSpacing(0)
            color = QFrame(); color.setStyleSheet(f"background:{hexc}; border-top-left-radius:11px; border-top-right-radius:11px;")
            color.setFixedHeight(74)
            meta = QLabel(f"<b style='font-family:Consolas'>{hexc}</b><br>"
                          f"<span style='color:#9ca3af'>{share*100:.1f}%</span>")
            meta.setContentsMargins(10, 6, 10, 6)
            v.addWidget(color); v.addWidget(meta)
            card.mousePressEvent = (lambda e, h=hexc: self._copy(h))
            self.swatches.addWidget(card, idx // 4, idx % 4)

    def _copy(self, hexc):
        QApplication.clipboard().setText(hexc)
        self.window().statusMsg(f"Copiado {hexc}")

    def _copy_all(self):
        QApplication.clipboard().setText(", ".join(c[0] for c in self.paleta))
        self.window().statusMsg("Paleta copiada")


# =====================================================================
#  PESTAÑA 2: MIS DATOS
# =====================================================================
DEMO_CSV = """cliente,gasto_mensual,visitas_mes
Ana,320,2
Beto,290,3
Caro,340,2
Dani,25,14
Eva,40,12
Fabi,30,16
Gino,180,7
Hugo,160,8
Ivo,200,6
Juli,35,13
Keila,310,3
Leo,150,9"""


class DatosTab(QWidget):
    def __init__(self):
        super().__init__()
        self.headers = []
        self.rows = []
        self.numeric = []
        self.last_labels = None
        lay = QVBoxLayout(self)

        intro = QLabel("📊  Pega o sube un CSV con al menos dos columnas numéricas "
                       "(ej.: clientes = gasto vs. frecuencia). Elige dos columnas y agrupa.")
        intro.setWordWrap(True); intro.setObjectName("muted")
        lay.addWidget(intro)

        row = QHBoxLayout()
        b1 = QPushButton("📁  Subir CSV"); b1.setObjectName("primary"); b1.clicked.connect(self._subir)
        b2 = QPushButton("Cargar ejemplo"); b2.setObjectName("ghost"); b2.clicked.connect(self._demo)
        b3 = QPushButton("Limpiar"); b3.setObjectName("ghost"); b3.clicked.connect(self._limpiar)
        row.addWidget(b1); row.addWidget(b2); row.addWidget(b3); row.addStretch()
        lay.addLayout(row)

        self.text = QPlainTextEdit()
        self.text.setPlaceholderText("Pega aquí tu CSV:\nnombre,gasto,frecuencia\nAna,120,3\nLuis,20,12\n...")
        self.text.setFixedHeight(120)
        lay.addWidget(self.text)

        row2 = QHBoxLayout()
        bp = QPushButton("Leer datos"); bp.setObjectName("primary"); bp.clicked.connect(self._leer)
        self.status = QLabel("Sin datos"); self.status.setObjectName("pill")
        row2.addWidget(bp); row2.addWidget(self.status); row2.addStretch()
        lay.addLayout(row2)

        # configuración (oculta hasta leer)
        self.config = QWidget()
        cfg = QVBoxLayout(self.config); cfg.setContentsMargins(0, 0, 0, 0)
        r3 = QHBoxLayout()
        r3.addWidget(QLabel("Eje X:")); self.colx = QComboBox(); r3.addWidget(self.colx)
        r3.addWidget(QLabel("Eje Y:")); self.coly = QComboBox(); r3.addWidget(self.coly)
        r3.addWidget(QLabel("Método:"))
        self.algo = QComboBox()
        self.algo.addItem("K-means (elijo cuántos grupos)", "kmeans")
        self.algo.addItem("DBSCAN (por densidad, detecta ruido)", "dbscan")
        self.algo.currentIndexChanged.connect(self._algo_changed)
        r3.addWidget(self.algo); r3.addStretch()
        cfg.addLayout(r3)

        self.km_ctrl = QWidget()
        r4 = QHBoxLayout(self.km_ctrl); r4.setContentsMargins(0, 0, 0, 0)
        r4.addWidget(QLabel("Grupos (k):"))
        self.k = QSlider(Qt.Orientation.Horizontal); self.k.setMinimum(2); self.k.setMaximum(8)
        self.k.setValue(3); self.k.setFixedWidth(140)
        self.k_lbl = QLabel("3"); self.k.valueChanged.connect(lambda v: self.k_lbl.setText(str(v)))
        r4.addWidget(self.k); r4.addWidget(self.k_lbl); r4.addStretch()
        cfg.addWidget(self.km_ctrl)

        self.db_ctrl = QWidget()
        r5 = QHBoxLayout(self.db_ctrl); r5.setContentsMargins(0, 0, 0, 0)
        r5.addWidget(QLabel("ε (radio):"))
        self.eps = QSlider(Qt.Orientation.Horizontal); self.eps.setMinimum(1); self.eps.setMaximum(100)
        self.eps.setValue(30); self.eps.setFixedWidth(120)
        self.eps_lbl = QLabel("–")
        r5.addWidget(self.eps); r5.addWidget(self.eps_lbl)
        r5.addWidget(QLabel("minPts:"))
        self.minpts = QSlider(Qt.Orientation.Horizontal); self.minpts.setMinimum(2); self.minpts.setMaximum(10)
        self.minpts.setValue(4); self.minpts.setFixedWidth(100)
        self.min_lbl = QLabel("4"); self.minpts.valueChanged.connect(lambda v: self.min_lbl.setText(str(v)))
        r5.addWidget(self.minpts); r5.addWidget(self.min_lbl); r5.addStretch()
        self.db_ctrl.setVisible(False)
        cfg.addWidget(self.db_ctrl)

        r6 = QHBoxLayout()
        br = QPushButton("Agrupar"); br.setObjectName("primary"); br.clicked.connect(self._agrupar)
        self.btn_exp = QPushButton("⬇  Descargar CSV con grupos"); self.btn_exp.setObjectName("ghost")
        self.btn_exp.clicked.connect(self._exportar); self.btn_exp.setEnabled(False)
        r6.addWidget(br); r6.addWidget(self.btn_exp); r6.addStretch()
        cfg.addLayout(r6)
        self.config.setVisible(False)
        lay.addWidget(self.config)

        self.plot = PlotWidget(height=300)
        self.plot.setVisible(False)
        lay.addWidget(self.plot, 1)
        self.result_info = QLabel(""); self.result_info.setObjectName("muted"); self.result_info.setWordWrap(True)
        lay.addWidget(self.result_info)

    # --- parseo ---
    def _parse(self, raw):
        lines = [l for l in raw.replace("\r", "").split("\n") if l.strip()]
        if not lines:
            return False
        delim = ";" if lines[0].count(";") > lines[0].count(",") else ("\t" if "\t" in lines[0] else ",")
        cells = [[c.strip() for c in l.split(delim)] for l in lines]

        def is_num(s):
            try:
                float(s.replace(",", "."))
                return True
            except ValueError:
                return False

        first_numeric = all(c != "" and is_num(c) for c in cells[0])
        if first_numeric:
            self.headers = [f"Columna {i+1}" for i in range(len(cells[0]))]
            self.rows = cells
        else:
            self.headers = cells[0]
            self.rows = cells[1:]
        self.numeric = [i for i in range(len(self.headers))
                        if all(i < len(r) and r[i] != "" and is_num(r[i]) for r in self.rows)]
        return len(self.numeric) >= 2

    def _leer(self):
        if not self._parse(self.text.toPlainText()):
            self.status.setText("❌ Necesito al menos 2 columnas numéricas")
            self.config.setVisible(False); self.plot.setVisible(False); self.result_info.setText("")
            return
        self.status.setText(f"✅ {len(self.rows)} filas · {len(self.numeric)} columnas numéricas")
        self.colx.clear(); self.coly.clear()
        for i in self.numeric:
            self.colx.addItem(self.headers[i], i)
            self.coly.addItem(self.headers[i], i)
        self.colx.setCurrentIndex(0)
        self.coly.setCurrentIndex(min(1, len(self.numeric) - 1))
        self.config.setVisible(True); self.plot.setVisible(False)

    def _col(self, i):
        return np.array([float(r[i].replace(",", ".")) for r in self.rows])

    def _algo_changed(self):
        km = self.algo.currentData() == "kmeans"
        self.km_ctrl.setVisible(km)
        self.db_ctrl.setVisible(not km)

    def _agrupar(self):
        xi, yi = self.colx.currentData(), self.coly.currentData()
        xs, ys = self._col(xi), self._col(yi)
        X = np.column_stack([normaliza(xs), normaliza(ys)])
        if self.algo.currentData() == "kmeans":
            labels, _ = kmeans(X, self.k.value())
            sizes = np.bincount(labels)
            resumen = (f"<b>K-means · {len(np.unique(labels))} grupos.</b> Tamaños: "
                       + "  ".join(f"Grupo {g+1}: {n}" for g, n in enumerate(sizes)))
        else:
            eps = 0.02 + (self.eps.value() - 1) / 99 * 0.58
            min_pts = self.minpts.value()
            self.eps_lbl.setText(f"{eps:.2f}")
            labels, ncl, nnoise = dbscan(X, eps, min_pts)
            resumen = (f"<b>DBSCAN · {ncl} grupos</b> (ruido: {nnoise} puntos). "
                       "Ajusta ε y minPts para cambiar la sensibilidad.")
        self.last_labels = labels
        self.plot.set_data(np.column_stack([xs, ys]), labels, None, self.headers[xi], self.headers[yi])
        self.plot.setVisible(True)
        self.result_info.setText(resumen)
        self.btn_exp.setEnabled(True)

    def _exportar(self):
        if self.last_labels is None:
            return
        ruta, _ = QFileDialog.getSaveFileName(self, "Guardar CSV con grupos",
                                              "datos_agrupados.csv", "CSV (*.csv)")
        if not ruta:
            return
        out = [",".join(self.headers + ["grupo"])]
        for r, lab in zip(self.rows, self.last_labels):
            g = "ruido" if lab == -1 else f"grupo_{lab+1}"
            out.append(",".join(list(r) + [g]))
        with open(ruta, "w", encoding="utf-8") as f:
            f.write("\n".join(out))
        self.window().statusMsg("CSV guardado")

    def _subir(self):
        ruta, _ = QFileDialog.getOpenFileName(self, "Subir CSV", "", "CSV (*.csv *.txt)")
        if not ruta:
            return
        try:
            with open(ruta, "r", encoding="utf-8-sig") as f:
                self.text.setPlainText(f.read())
        except Exception as e:
            QMessageBox.warning(self, "Error", f"No se pudo leer el archivo:\n{e}")
            return
        self._leer()

    def _demo(self):
        self.text.setPlainText(DEMO_CSV)
        self._leer()

    def _limpiar(self):
        self.text.clear(); self.status.setText("Sin datos")
        self.config.setVisible(False); self.plot.setVisible(False)
        self.result_info.setText(""); self.last_labels = None


# =====================================================================
#  PESTAÑA 3: APRENDE
# =====================================================================
def gen_iris(total):
    k = 3
    base = total // k
    rest = total - base * k
    sizes = [base + (1 if i < rest else 0) for i in range(k)]
    rng = np.random.default_rng()
    blobs = [(4.9, 1.5, 0.15, 0.10), (5.9, 4.0, 0.25, 0.20), (6.7, 5.2, 0.30, 0.25)]
    pts = []
    for (cx, cy, sx, sy), n in zip(blobs, sizes):
        pts.append(np.column_stack([rng.normal(cx, sx, n), rng.normal(cy, sy, n)]))
    return np.vstack(pts)


class AprendeTab(QWidget):
    def __init__(self):
        super().__init__()
        self.base = gen_iris(120)
        self.total = 60
        self.history = []
        lay = QVBoxLayout(self)

        intro = QLabel("📚  Explora paso a paso cómo se forman los clusters. K-means mueve sus "
                       "centroides en cada iteración; DBSCAN agrupa por densidad y marca el ruido.")
        intro.setWordWrap(True); intro.setObjectName("muted")
        lay.addWidget(intro)

        top = QHBoxLayout()
        top.addWidget(QLabel("Total de puntos:"))
        self.dec = QPushButton("−"); self.dec.setObjectName("step"); self.dec.setFixedWidth(34); self.dec.clicked.connect(lambda: self._set_total(self.total - 6))
        self.total_lbl = QLabel("60"); self.total_lbl.setMinimumWidth(30); self.total_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.inc = QPushButton("+"); self.inc.setObjectName("step"); self.inc.setFixedWidth(34); self.inc.clicked.connect(lambda: self._set_total(self.total + 6))
        top.addWidget(self.dec); top.addWidget(self.total_lbl); top.addWidget(self.inc); top.addStretch()
        lay.addLayout(top)

        grid = QHBoxLayout()

        # --- K-means ---
        kmbox = QVBoxLayout()
        kmhead = QHBoxLayout()
        kmhead.addWidget(QLabel("<b>K-means</b>"))
        self.km_clusters = QLabel("Clusters: 0"); self.km_clusters.setObjectName("pill")
        kmhead.addStretch(); kmhead.addWidget(self.km_clusters)
        kmbox.addLayout(kmhead)
        kmc = QHBoxLayout()
        kmc.addWidget(QLabel("k:"))
        self.k = QSlider(Qt.Orientation.Horizontal); self.k.setMinimum(1); self.k.setMaximum(8); self.k.setValue(3); self.k.setFixedWidth(90)
        self.k_lbl = QLabel("3")
        kmc.addWidget(self.k); kmc.addWidget(self.k_lbl)
        kmc.addWidget(QLabel("Iteración:"))
        self.it = QSlider(Qt.Orientation.Horizontal); self.it.setMinimum(0); self.it.setMaximum(0); self.it.setFixedWidth(90)
        self.it_lbl = QLabel("0")
        kmc.addWidget(self.it); kmc.addWidget(self.it_lbl); kmc.addStretch()
        kmbox.addLayout(kmc)
        self.plot_km = PlotWidget(height=250); kmbox.addWidget(self.plot_km, 1)
        self.km_info = QLabel(""); self.km_info.setObjectName("muted"); self.km_info.setWordWrap(True); kmbox.addWidget(self.km_info)
        grid.addLayout(kmbox, 1)

        # --- DBSCAN ---
        dbbox = QVBoxLayout()
        dbhead = QHBoxLayout()
        dbhead.addWidget(QLabel("<b>DBSCAN</b>"))
        self.db_clusters = QLabel("Clusters: 0"); self.db_clusters.setObjectName("pill")
        dbhead.addStretch(); dbhead.addWidget(self.db_clusters)
        dbbox.addLayout(dbhead)
        dbc = QHBoxLayout()
        dbc.addWidget(QLabel("ε:"))
        self.eps = QSlider(Qt.Orientation.Horizontal); self.eps.setMinimum(0); self.eps.setMaximum(100); self.eps.setValue(30); self.eps.setFixedWidth(90)
        self.eps_lbl = QLabel("–")
        dbc.addWidget(self.eps); dbc.addWidget(self.eps_lbl)
        dbc.addWidget(QLabel("minPts:"))
        self.minpts = QSlider(Qt.Orientation.Horizontal); self.minpts.setMinimum(2); self.minpts.setMaximum(10); self.minpts.setValue(4); self.minpts.setFixedWidth(90)
        self.min_lbl = QLabel("4")
        dbc.addWidget(self.minpts); dbc.addWidget(self.min_lbl); dbc.addStretch()
        dbbox.addLayout(dbc)
        self.plot_db = PlotWidget(height=250); dbbox.addWidget(self.plot_db, 1)
        self.db_info = QLabel(""); self.db_info.setObjectName("muted"); self.db_info.setWordWrap(True); dbbox.addWidget(self.db_info)
        grid.addLayout(dbbox, 1)

        lay.addLayout(grid, 1)

        self.k.valueChanged.connect(self._recompute_km)
        self.it.valueChanged.connect(self._update_km)
        self.eps.valueChanged.connect(self._recompute_db)
        self.minpts.valueChanged.connect(self._recompute_db)

        self._set_total(self.total)

    def _set_total(self, n):
        n = max(6, min(n, 120))
        self.total = n
        self.total_lbl.setText(str(n))
        self.dec.setEnabled(n > 6); self.inc.setEnabled(n < 120)
        self.points = self.base[:n]
        self._recompute_km()
        self._recompute_db()

    def _recompute_km(self):
        k = min(self.k.value(), len(self.points))
        self.k_lbl.setText(str(self.k.value()))
        self.history = kmeans_history(self.points, k, 12)
        maxit = max(len(self.history) - 1, 0)
        self.it.blockSignals(True)
        self.it.setMaximum(maxit)
        if self.it.value() > maxit:
            self.it.setValue(0)
        self.it.blockSignals(False)
        self._update_km()

    def _update_km(self):
        i = self.it.value()
        self.it_lbl.setText(str(i))
        if not self.history:
            self.plot_km.set_data(None, None)
            self.km_clusters.setText("Clusters: 0")
            return
        i = min(i, len(self.history) - 1)
        labels, cents = self.history[i]
        self.plot_km.set_data(self.points, labels, cents, "Característica 1", "Característica 2")
        self.km_clusters.setText(f"Clusters: {len(np.unique(labels))}")
        maxit = len(self.history) - 1
        if i == 0:
            self.km_info.setText("Iteración 0: centroides al azar y primera asignación.")
        elif i == maxit:
            self.km_info.setText(f"Iteración {i} (final): K-means convergió; los grupos son estables.")
        else:
            self.km_info.setText(f"Iteración {i}: cada punto va al centroide más cercano y se recalculan.")

    def _recompute_db(self):
        pts = self.points
        dx = float(np.ptp(pts[:, 0])) or 1.0
        dy = float(np.ptp(pts[:, 1])) or 1.0
        diag = float(np.hypot(dx, dy))
        eps_min, eps_max = diag * 0.03, diag * 0.3
        eps = eps_min + (eps_max - eps_min) * (self.eps.value() / 100)
        min_pts = self.minpts.value()
        self.eps_lbl.setText(f"{eps:.2f}"); self.min_lbl.setText(str(min_pts))
        labels, ncl, nnoise = dbscan(pts, eps, min_pts)
        self.plot_db.set_data(pts, labels, None, "Característica 1", "Característica 2")
        self.db_clusters.setText(f"Clusters: {ncl}")
        if ncl == 0:
            self.db_info.setText("Sin clusters: casi todo es ruido. Sube ε o baja minPts.")
        else:
            self.db_info.setText(f"{ncl} clusters (ruido: {nnoise}). DBSCAN agrupa zonas densas.")


# =====================================================================
#  VENTANA PRINCIPAL
# =====================================================================
class ClusteringStudio(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Clustering Studio")
        self.resize(1060, 760)
        self.setStyleSheet(ESTILO)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 16, 18, 12)

        title = QLabel("Clustering <span style='color:#38bdf8'>Studio</span>")
        title.setObjectName("h1")
        lay.addWidget(title)
        sub = QLabel("Un mismo motor de agrupamiento con tres usos: paleta de colores, "
                     "segmentar tus datos y aprender cómo funciona.")
        sub.setObjectName("muted"); sub.setWordWrap(True)
        lay.addWidget(sub)

        tabs = QTabWidget()
        tabs.addTab(PaletaTab(), "🎨  Paleta de colores")
        tabs.addTab(DatosTab(), "📊  Segmentar mis datos")
        tabs.addTab(AprendeTab(), "📚  Aprende cómo funciona")
        lay.addWidget(tabs, 1)

        self.status = QLabel("Listo. · Desarrollado por KALEVI LATVA AIJO ALEGRIA")
        self.status.setObjectName("status")
        lay.addWidget(self.status)

    def statusMsg(self, msg):
        self.status.setText(msg)


ESTILO = """
* { font-family: 'Segoe UI'; }
QWidget { background: #0b1020; color: #e5e7eb; font-size: 13px; }
QLabel#h1 { font-size: 22px; font-weight: 800; color: #f9fafb; }
QLabel#muted { color: #9ca3af; }
QLabel#pill { background: #131a2e; border: 1px solid #2b3550; border-radius: 999px; padding: 3px 10px; color: #9ca3af; }
QLabel#status { color: #9ca3af; padding-top: 6px; border-top: 1px solid #1f2740; }
QTabWidget::pane { border: 1px solid #2b3550; border-radius: 12px; top: -1px; background: #0d1426; }
QTabBar::tab { background: transparent; color: #9ca3af; padding: 9px 16px; margin-right: 4px;
  border: 1px solid transparent; border-bottom: none; border-top-left-radius: 10px; border-top-right-radius: 10px; font-weight: 600; }
QTabBar::tab:selected { color: #f9fafb; background: #0d1426; border-color: #2b3550; }
QTabBar::tab:hover { color: #f9fafb; }
QFrame#swatch { background: #0f1729; border: 1px solid #2b3550; border-radius: 12px; }
QPlainTextEdit { background: #060a16; color: #e5e7eb; border: 1px solid #2b3550; border-radius: 10px; font-family: Consolas, monospace; }
QComboBox { background: #0f1729; color: #e5e7eb; border: 1px solid #2b3550; border-radius: 8px; padding: 5px 8px; }
QComboBox QAbstractItemView { background: #0f1729; color: #e5e7eb; selection-background-color: #1e293b; }
QPushButton#primary { background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 #38bdf8, stop:1 #22c55e);
  color: #041016; border: none; border-radius: 9px; padding: 8px 14px; font-weight: 700; }
QPushButton#ghost { background: #0f1729; color: #9ca3af; border: 1px solid #2b3550; border-radius: 9px; padding: 8px 14px; font-weight: 600; }
QPushButton#ghost:hover { color: #f9fafb; }
QPushButton#ghost:disabled { color: #4b5563; }
QPushButton#step { background: #131a2e; color: #e5e7eb; border: 1px solid #2b3550; border-radius: 999px; font-size: 16px; font-weight: 700; }
QPushButton#step:disabled { color: #4b5563; }
QSlider::groove:horizontal { height: 4px; background: #2b3550; border-radius: 2px; }
QSlider::handle:horizontal { background: #38bdf8; width: 14px; height: 14px; margin: -6px 0; border-radius: 7px; }
"""


def main():
    app = QApplication(sys.argv)
    app.setStyleSheet(ESTILO)
    v = ClusteringStudio()
    v.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
