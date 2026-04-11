/**
 * ____        _           _                       
 * |  _ \ _   _| | ___ _ __| |_   _ _ __   __ _  ___ 
 * | |_) | | | | |/ _ \ '__| | | | | '_ \ / _` |/ _ \
 * |  _ <| |_| | |  __/ |  | | |_| | | | | (_| |  __/
 * |_| \_\\__,_|_|\___|_|  |_|\__,_|_| |_|\__,_|\___|
 * * Project: fractal
 * Author: Rulerlunae
 * Repository: https://github.com/Rulerlunae18/fractal
 * Description: A fractal rendering program with zoom capability up to 1.5x
 * * "Any sufficiently advanced bug is indistinguishable from a feature."
 */

from PyQt5 import QtCore, QtGui, QtWidgets
import sys
import numpy as np
import time

try:
    from numba import njit, prange
    NUMBA_AVAILABLE = True
except Exception:
    NUMBA_AVAILABLE = False

FT_MANDELBROT = 0
FT_JULIA = 1
FT_BURNINGSHIP = 2
FT_MULTIBROT = 3
FT_TRICORN = 4
FT_PHOENIX = 5
FT_NEWTON = 6
FT_LAMBDA = 7
FT_NOVA = 8
FT_BUFFALO = 9
FT_CELTIC = 10

def complex_div(re_a, im_a, re_b, im_b):
    denom = re_b * re_b + im_b * im_b
    if denom == 0.0:
        return 0.0, 0.0
    return ((re_a * re_b + im_a * im_b) / denom,
            (im_a * re_b - re_a * im_b) / denom)

if NUMBA_AVAILABLE:
    @njit(parallel=True, fastmath=True)
    def compute_escape_times(zr_flat, zi_flat, cr_flat, ci_flat,
                             max_iter, escape_radius, power, fractal_type):
        n = zr_flat.shape[0]
        results = np.full(n, np.nan, dtype=np.float64)
        esc2 = escape_radius * escape_radius

        for idx in prange(n):
            zrr = zr_flat[idx]
            zii = zi_flat[idx]
            cr = cr_flat[idx]
            ci = ci_flat[idx]

            zr_prev = 0.0
            zi_prev = 0.0

            for i in range(max_iter):
                if fractal_type == FT_BURNINGSHIP:
                    zr_abs = abs(zrr)
                    zi_abs = abs(zii)
                    zr2 = zr_abs * zr_abs - zi_abs * zi_abs
                    zi2 = 2.0 * zr_abs * zi_abs

                elif fractal_type == FT_MULTIBROT:
                    r = (zrr * zrr + zii * zii) ** 0.5
                    theta = np.arctan2(zii, zrr)
                    rp = r ** power
                    zr2 = rp * np.cos(power * theta)
                    zi2 = rp * np.sin(power * theta)

                elif fractal_type == FT_TRICORN:
                    zr2 = zrr * zrr - zii * zii
                    zi2 = -2.0 * zrr * zii

                elif fractal_type == FT_PHOENIX:
                    p = 0.56667
                    zr2 = zrr * zrr - zii * zii + p * zr_prev
                    zi2 = 2.0 * zrr * zii + p * zi_prev

                elif fractal_type == FT_NEWTON:
                    a = zrr * (zrr * zrr - 3.0 * zii * zii) - 1.0
                    b = zii * (3.0 * zrr * zrr - zii * zii)
                    c = 3.0 * (zrr * zrr - zii * zii)
                    d = 6.0 * zrr * zii
                    denom = c * c + d * d
                    if denom == 0.0:
                        break
                    re_div = (a * c + b * d) / denom
                    im_div = (b * c - a * d) / denom
                    zr2 = zrr - re_div
                    zi2 = zii - im_div

                elif fractal_type == FT_LAMBDA:
                    lam_re = cr
                    lam_im = ci
                    zr_sq = zrr * zrr - zii * zii
                    zi_sq = 2.0 * zrr * zii
                    mul_re = zrr - zr_sq
                    mul_im = zii - zi_sq
                    zr2 = lam_re * mul_re - lam_im * mul_im
                    zi2 = lam_re * mul_im + lam_im * mul_re

                elif fractal_type == FT_NOVA:
                    alpha = 1.0
                    r = (zrr * zrr + zii * zii) ** 0.5
                    theta = np.arctan2(zii, zrr)
                    rp = r ** power
                    rp1 = r ** (power - 1.0)
                    zr_pow = rp * np.cos(power * theta)
                    zi_pow = rp * np.sin(power * theta)
                    zr_powm1 = rp1 * np.cos((power - 1.0) * theta)
                    zi_powm1 = rp1 * np.sin((power - 1.0) * theta)
                    num_re = zr_pow - 1.0
                    num_im = zi_pow
                    den_re = power * zr_powm1
                    den_im = power * zi_powm1
                    denom = den_re * den_re + den_im * den_im
                    if denom == 0.0:
                        zr2 = zrr
                        zi2 = zii
                    else:
                        re_div = (num_re * den_re + num_im * den_im) / denom
                        im_div = (num_im * den_re - num_re * den_im) / denom
                        zr2 = zrr - alpha * re_div
                        zi2 = zii - alpha * im_div

                elif fractal_type == FT_BUFFALO:
                    zr2 = abs(zrr * zrr - zii * zii)
                    zi2 = abs(2.0 * zrr * zii)

                elif fractal_type == FT_CELTIC:
                    zr2 = abs(zrr * zrr - zii * zii)
                    zi2 = 2.0 * zrr * zii

                else:
                    if power == 2.0:
                        zr2 = zrr * zrr - zii * zii
                        zi2 = 2.0 * zrr * zii
                    else:
                        r = (zrr * zrr + zii * zii) ** 0.5
                        theta = np.arctan2(zii, zrr)
                        rp = r ** power
                        zr2 = rp * np.cos(power * theta)
                        zi2 = rp * np.sin(power * theta)

                zrr = zr2 + cr
                zii = zi2 + ci

                if fractal_type == FT_PHOENIX:
                    zr_prev = zr2
                    zi_prev = zi2

                mag2 = zrr * zrr + zii * zii
                if mag2 > esc2:
                    mod = np.sqrt(mag2)
                    if mod <= 0.0:
                        cont = float(i + 1)
                    else:
                        pw = power if power > 1.0 else 2.0
                        cont = float(i + 1) - np.log(np.log(mod)) / np.log(pw)
                    results[idx] = cont
                    break

        return results

else:
    def compute_escape_times(zr_flat, zi_flat, cr_flat, ci_flat,
                             max_iter, escape_radius, power, fractal_type):
        n = zr_flat.shape[0]
        results = np.full(n, np.nan, dtype=np.float64)
        esc2 = escape_radius * escape_radius

        for idx in range(n):
            zrr = zr_flat[idx]
            zii = zi_flat[idx]
            cr = cr_flat[idx]
            ci = ci_flat[idx]

            zr_prev = 0.0
            zi_prev = 0.0

            for i in range(max_iter):
                if fractal_type == FT_BURNINGSHIP:
                    zr_abs = abs(zrr)
                    zi_abs = abs(zii)
                    zr2 = zr_abs * zr_abs - zi_abs * zi_abs
                    zi2 = 2.0 * zr_abs * zi_abs

                elif fractal_type == FT_MULTIBROT:
                    r = (zrr * zrr + zii * zii) ** 0.5
                    theta = np.arctan2(zii, zrr)
                    rp = r ** power
                    zr2 = rp * np.cos(power * theta)
                    zi2 = rp * np.sin(power * theta)

                elif fractal_type == FT_TRICORN:
                    zr2 = zrr * zrr - zii * zii
                    zi2 = -2.0 * zrr * zii

                elif fractal_type == FT_PHOENIX:
                    p = 0.56667
                    zr2 = zrr * zrr - zii * zii + p * zr_prev
                    zi2 = 2.0 * zrr * zii + p * zi_prev

                elif fractal_type == FT_NEWTON:
                    a = zrr * (zrr * zrr - 3.0 * zii * zii) - 1.0
                    b = zii * (3.0 * zrr * zrr - zii * zii)
                    c = 3.0 * (zrr * zrr - zii * zii)
                    d = 6.0 * zrr * zii
                    denom = c * c + d * d
                    if denom == 0.0:
                        break
                    re_div = (a * c + b * d) / denom
                    im_div = (b * c - a * d) / denom
                    zr2 = zrr - re_div
                    zi2 = zii - im_div

                elif fractal_type == FT_LAMBDA:
                    lam_re = cr
                    lam_im = ci
                    zr_sq = zrr * zrr - zii * zii
                    zi_sq = 2.0 * zrr * zii
                    mul_re = zrr - zr_sq
                    mul_im = zii - zi_sq
                    zr2 = lam_re * mul_re - lam_im * mul_im
                    zi2 = lam_re * mul_im + lam_im * mul_re

                elif fractal_type == FT_NOVA:
                    alpha = 1.0
                    r = (zrr * zrr + zii * zii) ** 0.5
                    theta = np.arctan2(zii, zrr)
                    rp = r ** power
                    rp1 = r ** (power - 1.0)
                    zr_pow = rp * np.cos(power * theta)
                    zi_pow = rp * np.sin(power * theta)
                    zr_powm1 = rp1 * np.cos((power - 1.0) * theta)
                    zi_powm1 = rp1 * np.sin((power - 1.0) * theta)
                    num_re = zr_pow - 1.0
                    num_im = zi_pow
                    den_re = power * zr_powm1
                    den_im = power * zi_powm1
                    denom = den_re * den_re + den_im * den_im
                    if denom == 0.0:
                        zr2 = zrr
                        zi2 = zii
                    else:
                        re_div = (num_re * den_re + num_im * den_im) / denom
                        im_div = (num_im * den_re - num_re * den_im) / denom
                        zr2 = zrr - alpha * re_div
                        zi2 = zii - alpha * im_div

                elif fractal_type == FT_BUFFALO:
                    zr2 = abs(zrr * zrr - zii * zii)
                    zi2 = abs(2.0 * zrr * zii)

                elif fractal_type == FT_CELTIC:
                    zr2 = abs(zrr * zrr - zii * zii)
                    zi2 = 2.0 * zrr * zii

                else:
                    if power == 2.0:
                        zr2 = zrr * zrr - zii * zii
                        zi2 = 2.0 * zrr * zii
                    else:
                        r = (zrr * zrr + zii * zii) ** 0.5
                        theta = np.arctan2(zii, zrr)
                        rp = r ** power
                        zr2 = rp * np.cos(power * theta)
                        zi2 = rp * np.sin(power * theta)

                zrr = zr2 + cr
                zii = zi2 + ci

                if fractal_type == FT_PHOENIX:
                    zr_prev = zr2
                    zi_prev = zi2

                mag2 = zrr * zrr + zii * zii
                if mag2 > esc2:
                    mod = np.sqrt(mag2)
                    if mod <= 0.0:
                        cont = float(i + 1)
                    else:
                        pw = power if power > 1.0 else 2.0
                        cont = float(i + 1) - np.log(np.log(mod)) / np.log(pw)
                    results[idx] = cont
                    break

        return results

def palette_viridis(norm):
    r = 0.280 * np.exp(2.0 * norm) - 0.1 * norm
    g = np.clip(0.7 * norm + 0.2, 0, 1)
    b = 1 - norm**1.5
    rgb = np.stack([r, g, b], axis=1)
    return np.clip(rgb, 0, 1)

def hsv_to_rgb_vector(h, s, v):
    h = np.asarray(h)
    if h.ndim == 0:
        h = np.array([h])
    n = h.shape[0]
    rgb = np.zeros((n, 3), dtype=float)
    for i in range(n):
        hh = float(h[i]) % 1.0
        si = s
        vi = v
        i6 = int(np.floor(hh * 6.0)) % 6
        f = hh * 6.0 - np.floor(hh * 6.0)
        p = vi * (1 - si)
        q = vi * (1 - f * si)
        t = vi * (1 - (1 - f) * si)
        if i6 == 0:
            rgb[i] = [vi, t, p]
        elif i6 == 1:
            rgb[i] = [q, vi, p]
        elif i6 == 2:
            rgb[i] = [p, vi, t]
        elif i6 == 3:
            rgb[i] = [p, q, vi]
        elif i6 == 4:
            rgb[i] = [t, p, vi]
        else:
            rgb[i] = [vi, p, q]
    return rgb

def palette_rainbow(norm):
    h = (0.7 + norm * 0.8) % 1.0
    s = 0.9
    v = 0.95
    return hsv_to_rgb_vector(h, s, v)

def palette_fire(norm):
    r = np.clip(1.5 * norm, 0, 1)
    g = np.clip(0.4 * norm, 0, 1)
    b = np.clip(0.05 * norm, 0, 1)
    return np.stack([r, g, b], axis=1)

def palette_fire2(norm):
    r = np.clip(2.0 * norm, 0, 1)
    g = np.clip(1.2 * norm**1.2, 0, 1)
    b = np.clip(0.4 * norm**3, 0, 1)
    return np.stack([r, g, b], axis=1)

def palette_fire_blue(norm):
    r = np.clip(1.2 * norm**1.3, 0, 1)
    g = np.clip(0.8 * norm**1.5 + 0.2, 0, 1)
    b = np.clip(1.5 * (1 - (1 - norm)**2), 0, 1)
    return np.stack([r, g, b], axis=1)

def palette_fire_plasma(norm):
    r = np.clip(1.5 * norm, 0, 1)
    g = np.clip(0.8 * norm**0.8, 0, 1)
    b = np.clip(0.6 - 0.6 * norm, 0, 1)
    return np.stack([r, g, b], axis=1)

def color_map_escape_times(escaped, palette_func):
    h, w = escaped.shape
    img = np.zeros((h, w, 3), dtype=np.uint8)
    mask = ~np.isnan(escaped)
    if mask.any():
        vals = escaped[mask]
        vmin = vals.min()
        vmax = vals.max()
        norm = (vals - vmin) / (vmax - vmin + 1e-12)
        rgb = palette_func(norm)
        img[mask] = (rgb * 255).astype(np.uint8)
    return img

class FractalRenderWorker(QtCore.QThread):
    progress = QtCore.pyqtSignal(int)
    finished = QtCore.pyqtSignal(object, float)

    def __init__(self, params, rows_per_chunk=32):
        super().__init__()
        self.params = params
        self._running = True
        self.rows_per_chunk = max(8, rows_per_chunk)

    def stop(self):
        self._running = False

    def run(self):
        start_time = time.time()
        p = self.params
        width = p['width']
        height = p['height']
        center = p['center']
        scale = p['scale']
        fractal_type = p['fractal_type']
        max_iter = p['max_iter']
        escape_radius = p['escape_radius']
        power = p['power']
        julia_c = p['julia_c']
        palette_name = p['palette_name']

        span_x = width * scale
        span_y = height * scale
        x0 = center[0] - span_x / 2
        x1 = center[0] + span_x / 2
        y0 = center[1] - span_y / 2
        y1 = center[1] + span_y / 2

        xs = np.linspace(x0, x1, width, dtype=np.float64)
        ys = np.linspace(y0, y1, height, dtype=np.float64)

        escaped_counts = np.full((height, width), np.nan, dtype=np.float64)

        map_types = {
            'Mandelbrot': FT_MANDELBROT,
            'Julia': FT_JULIA,
            'Burning Ship': FT_BURNINGSHIP,
            'Multibrot': FT_MULTIBROT,
            'Tricorn': FT_TRICORN,
            'Phoenix': FT_PHOENIX,
            'Newton': FT_NEWTON,
            'Lambda': FT_LAMBDA,
            'Nova': FT_NOVA,
            'Buffalo': FT_BUFFALO,
            'Celtic': FT_CELTIC
        }
        ftype_int = map_types.get(fractal_type, FT_MANDELBROT)

        for row_start in range(0, height, self.rows_per_chunk):
            if not self._running:
                return
            row_end = min(height, row_start + self.rows_per_chunk)
            h_chunk = row_end - row_start

            XR = np.repeat(xs[np.newaxis, :], h_chunk, axis=0)
            YR = np.repeat(ys[row_start:row_end, np.newaxis], width, axis=1)
            Zr = XR.ravel().astype(np.float64)
            Zi = YR.ravel().astype(np.float64)

            if fractal_type == 'Julia':
                Cr = np.full_like(Zr, julia_c.real)
                Ci = np.full_like(Zi, julia_c.imag)
            else:
                Cr = Zr.copy()
                Ci = Zi.copy()

            flat_results = compute_escape_times(Zr, Zi, Cr, Ci, max_iter, escape_radius, power, ftype_int)
            flat_results = flat_results.reshape((h_chunk, width))
            escaped_counts[row_start:row_end, :] = flat_results

            try:
                prog = int(100 * (row_end / height))
                self.progress.emit(prog)
            except Exception:
                pass

        palette = {
            'Viridis': palette_viridis,
            'Rainbow': palette_rainbow,
            'Fire': palette_fire,
            'Fire 2': palette_fire2,
            'Fire Blue': palette_fire_blue,
            'Fire Plasma': palette_fire_plasma,
        }.get(palette_name, palette_viridis)

        img = color_map_escape_times(escaped_counts, palette)
        elapsed = time.time() - start_time
        self.finished.emit(img, elapsed)

class FractalExplorer(QtWidgets.QMainWindow):
    DEBOUNCE_MS = 250

    def __init__(self):
        super().__init__()
        self.setWindowTitle('Дослідження фракталів з комплексними змінними!')
        self.resize(1200, 800)
        self._setup_ui()
        self._setup_defaults()
        self._connect_signals()
        self.worker = None

        self._debounce_timer = QtCore.QTimer(self)
        self._debounce_timer.setSingleShot(True)
        self._debounce_timer.timeout.connect(self._do_debounced_render)

        self._panning = False
        self._pan_start = None
        self._center_at_pan_start = None

    def _setup_ui(self):
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        main_layout = QtWidgets.QHBoxLayout(central)

        ctrl = QtWidgets.QFrame()
        ctrl.setFrameShape(QtWidgets.QFrame.StyledPanel)
        ctrl.setMinimumWidth(320)
        ctrl_layout = QtWidgets.QVBoxLayout(ctrl)
        ctrl_layout.setContentsMargins(12, 12, 12, 12)

        title = QtWidgets.QLabel('Дослідження фракталів')
        title.setStyleSheet('font-size: 18px; font-weight: 600;')
        subtitle = QtWidgets.QLabel('Робота виконана Сивенюк Ольгою та Ревою Дариною в рамках курсу "Вища математика-3"')
        subtitle.setWordWrap(True)
        subtitle.setStyleSheet('color: gray;')

        ctrl_layout.addWidget(title)
        ctrl_layout.addWidget(subtitle)
        ctrl_layout.addSpacing(8)

        form = QtWidgets.QFormLayout()

        self.combo_type = QtWidgets.QComboBox()
        self.combo_type.addItems([
            'Mandelbrot', 'Julia', 'Burning Ship', 'Multibrot', 'Tricorn',
            'Phoenix', 'Newton', 'Lambda', 'Nova', 'Buffalo', 'Celtic'
        ])
        form.addRow('Тип фрактала:', self.combo_type)

        self.input_iter = QtWidgets.QSpinBox()
        self.input_iter.setRange(10, 5000)
        self.input_iter.setValue(300)
        form.addRow('Макс ітерацій:', self.input_iter)

        self.input_power = QtWidgets.QDoubleSpinBox()
        self.input_power.setRange(2.0, 10.0)
        self.input_power.setDecimals(3)
        self.input_power.setValue(2.0)
        form.addRow('Степінь (power):', self.input_power)

        self.input_escape = QtWidgets.QDoubleSpinBox()
        self.input_escape.setRange(2.0, 1e6)
        self.input_escape.setValue(2.0)
        form.addRow('Поріг (escape):', self.input_escape)

        julia_box = QtWidgets.QHBoxLayout()
        self.input_julia_r = QtWidgets.QDoubleSpinBox()
        self.input_julia_r.setRange(-2.0, 2.0)
        self.input_julia_r.setDecimals(6)
        self.input_julia_r.setValue(-0.8)
        self.input_julia_i = QtWidgets.QDoubleSpinBox()
        self.input_julia_i.setRange(-2.0, 2.0)
        self.input_julia_i.setDecimals(6)
        self.input_julia_i.setValue(0.156)
        julia_box.addWidget(QtWidgets.QLabel('Re:'))
        julia_box.addWidget(self.input_julia_r)
        julia_box.addWidget(QtWidgets.QLabel('Im:'))
        julia_box.addWidget(self.input_julia_i)
        form.addRow('Julia c (тільки для Julia):', julia_box)

        self.combo_palette = QtWidgets.QComboBox()
        self.combo_palette.addItems(['Viridis', 'Rainbow', 'Fire', 'Fire 2', 'Fire Blue', 'Fire Plasma'])
        form.addRow('Палітра кольорів:', self.combo_palette)

        self.button_render = QtWidgets.QPushButton('Візуалізувати')
        self.button_render.setMinimumHeight(40)
        self.button_render.setStyleSheet('font-weight: 600;')

        ctrl_layout.addLayout(form)
        ctrl_layout.addSpacing(10)
        ctrl_layout.addWidget(self.button_render)
        ctrl_layout.addStretch()

        right = QtWidgets.QFrame()
        right_layout = QtWidgets.QVBoxLayout(right)
        right_layout.setContentsMargins(6, 6, 6, 6)

        self.canvas = QtWidgets.QLabel()
        self.zoom_label = QtWidgets.QLabel("Zoom: 1.00×", self.canvas)
        self.zoom_label.setStyleSheet("""
            color: white;
            background-color: rgba(0, 0, 0, 160);
            padding: 4px 8px;
            border-radius: 4px;
            font-weight: 500;
        """)
        self.zoom_label.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignBottom)
        self.zoom_label.move(self.canvas.width() - 100, self.canvas.height() - 30)
        self.zoom_label.show()
        self.canvas.setAlignment(QtCore.Qt.AlignCenter)
        self.canvas.setBackgroundRole(QtGui.QPalette.Base)
        self.canvas.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
        self.canvas.setStyleSheet('background: black; border-radius: 6px;')

        right_layout.addWidget(self.canvas)

        bottom = QtWidgets.QHBoxLayout()
        self.label_status = QtWidgets.QLabel('Готово')
        self.progress_bar = QtWidgets.QProgressBar()
        self.progress_bar.setMaximum(100)
        self.btn_save = QtWidgets.QPushButton('Сохранить изображение')
        bottom.addWidget(self.label_status)
        bottom.addWidget(self.progress_bar)
        bottom.addWidget(self.btn_save)

        right_layout.addLayout(bottom)

        main_layout.addWidget(ctrl)
        main_layout.addWidget(right, 1)

        self.canvas.installEventFilter(self)
        self._dragging = False
        self._drag_start = None
        self._selection_rect = None

    def _setup_defaults(self):
        self.center = (-0.5, 0.0)
        self.scale = 3.0 / 800.0
        self.base_scale = self.scale
        self.image = None
        self.current_size = (800, 600)
        self.update_canvas_placeholder()

    def _connect_signals(self):
        self.button_render.clicked.connect(self.on_render_clicked)
        self.btn_save.clicked.connect(self.on_save_clicked)
        self.combo_type.currentTextChanged.connect(self.on_type_changed)

    def schedule_render(self):
        self._debounce_timer.start(self.DEBOUNCE_MS)

    def _do_debounced_render(self):
        self.on_render_clicked()

    def on_type_changed(self, txt):
        if txt == 'Julia':
            self.label_status.setText('Julia: не забудьте указать c (Re/Im)')
        else:
            self.label_status.setText('Готово')

    def update_canvas_placeholder(self):
        w = max(400, self.width() - 360)
        h = max(300, self.height() - 140)
        self.current_size = (w, h)
        placeholder = QtGui.QPixmap(w, h)
        placeholder.fill(QtGui.QColor('black'))
        painter = QtGui.QPainter(placeholder)
        painter.setPen(QtGui.QPen(QtGui.QColor('#999999')))
        painter.setFont(QtGui.QFont('Arial', 14))
        painter.drawText(20, 30, 'Натисніть "Візуалізувати" для початку. Перетягніть мишкою для виділення області, колесо — для збільшення.\n'
                     'Виділіть область лівою кнопкою миші, щоб збільшити її. Правою кнопкою — панорамування.\n')
        painter.end()
        self.canvas.setPixmap(placeholder)

    def on_render_clicked(self):
        if hasattr(self, 'worker') and self.worker is not None and self.worker.isRunning():
            self.worker.stop()
            self.worker.wait()

        w, h = self.canvas.width(), self.canvas.height()
        fractal_type = self.combo_type.currentText()
        max_iter = int(self.input_iter.value())
        power = float(self.input_power.value())
        escape = float(self.input_escape.value())
        julia_c = complex(float(self.input_julia_r.value()), float(self.input_julia_i.value()))
        palette = self.combo_palette.currentText()

        params = dict(
            width=w, height=h, center=self.center, scale=self.scale,
            fractal_type=fractal_type, max_iter=max_iter, escape_radius=escape,
            power=power, julia_c=julia_c, palette_name=palette,
        )

        self.label_status.setText('Запуск рендера...')
        self.progress_bar.setValue(0)
        self.button_render.setEnabled(False)
        self.worker = FractalRenderWorker(params, rows_per_chunk= max(8, h // 40))
        self.worker.progress.connect(self.progress_bar.setValue)
        self.worker.finished.connect(self.on_render_finished)
        self.worker.start()

    def on_render_finished(self, img_array, elapsed):
        self.image = img_array
        h, w, _ = img_array.shape
        qimg = QtGui.QImage(img_array.data, w, h, 3 * w, QtGui.QImage.Format_RGB888)
        pix = QtGui.QPixmap.fromImage(qimg).scaled(self.canvas.size(), QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation)
        self.canvas.setPixmap(pix)
        self.button_render.setEnabled(True)
        self.label_status.setText(f'Готово — {w}×{h}, рендер: {elapsed:.2f}s')
        self.progress_bar.setValue(100)
        self.update_zoom_label()

    def on_save_clicked(self):
        if self.image is None:
            QtWidgets.QMessageBox.information(self, 'Нема зображення', 'Спочатку згенеруйте фрактал.')
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, 'Зберегти зображення', 'fractal.png', 'PNG Files (*.png);;JPEG Files (*.jpg *.jpeg)')
        if not path:
            return
        h, w, _ = self.image.shape
        qimg = QtGui.QImage(self.image.data, w, h, 3 * w, QtGui.QImage.Format_RGB888)
        qimg.save(path)
        self.label_status.setText(f'Збережено: {path}')

    def eventFilter(self, obj, event):
        if obj is self.canvas:
            if event.type() == QtCore.QEvent.MouseButtonPress:
                if event.button() == QtCore.Qt.LeftButton:
                    self._dragging = True
                    self._drag_start = event.pos()
                    self._selection_rect = QtCore.QRect(self._drag_start, QtCore.QSize())
                elif event.button() == QtCore.Qt.RightButton:
                    self._panning = True
                    self._pan_start = event.pos()
                    self._center_at_pan_start = self.center
            elif event.type() == QtCore.QEvent.MouseMove:
                if self._dragging:
                    self._selection_rect = QtCore.QRect(self._drag_start, event.pos()).normalized()
                    self.update_selection_overlay()
                elif self._panning:
                    delta = event.pos() - self._pan_start
                    pm = self.canvas.pixmap()
                    if pm is None: return True
                    pix_w, pix_h = pm.width(), pm.height()
                    dx = -delta.x() * (pix_w * self.scale / pix_w)
                    dy = -delta.y() * (pix_h * self.scale / pix_h)
                    self.center = (self._center_at_pan_start[0] + dx, self._center_at_pan_start[1] + dy)
                    self.schedule_render()
            elif event.type() == QtCore.QEvent.MouseButtonRelease:
                if event.button() == QtCore.Qt.LeftButton and self._dragging:
                    self._dragging = False
                    self.on_selection_made(self._selection_rect)
                    self._selection_rect = None
                    self.update_selection_overlay()
                elif event.button() == QtCore.Qt.RightButton and self._panning:
                    self._panning = False
            elif event.type() == QtCore.QEvent.Wheel:
                delta = event.angleDelta().y()
                factor = 0.8 if delta > 0 else 1.25
                self.zoom_at(event.pos(), factor)
                self.schedule_render()
            elif event.type() == QtCore.QEvent.Resize:
                self.schedule_render()
        return super().eventFilter(obj, event)

    def update_selection_overlay(self):
        pm = self.canvas.pixmap()
        if pm is None: return
        overlay = pm.copy()
        if self._selection_rect:
            painter = QtGui.QPainter(overlay)
            pen = QtGui.QPen(QtGui.QColor(255, 255, 255, 180))
            pen.setWidth(2)
            painter.setPen(pen)
            painter.setBrush(QtGui.QColor(255, 255, 255, 40))
            painter.drawRect(self._selection_rect)
            painter.end()
        self.canvas.setPixmap(overlay)

    def on_selection_made(self, rect: QtCore.QRect):
        if rect is None or rect.width() < 10 or rect.height() < 10: return
        pm = self.canvas.pixmap()
        if pm is None: return
        label_w, label_h = self.canvas.width(), self.canvas.height()
        pix_w, pix_h = pm.width(), pm.height()
        x_offset, y_offset = (label_w - pix_w) // 2, (label_h - pix_h) // 2
        x1, x2 = np.clip([rect.left() - x_offset, rect.right() - x_offset], 0, pix_w-1)
        y1, y2 = np.clip([rect.top() - y_offset, rect.bottom() - y_offset], 0, pix_h-1)
        if x2 <= x1 or y2 <= y1: return
        span_x, span_y = pix_w * self.scale, pix_h * self.scale
        left, top = self.center[0] - span_x/2, self.center[1] - span_y/2
        sel_left, sel_right = left + (x1 / pix_w) * span_x, left + (x2 / pix_w) * span_x
        sel_top, sel_bottom = top + (y1 / pix_h) * span_y, top + (y2 / pix_h) * span_y
        self.center = ((sel_left + sel_right)/2, (sel_top + sel_bottom)/2)
        self.scale = (sel_right - sel_left) / pix_w
        self.update_zoom_label()
        self.on_render_clicked()

    def zoom_at(self, pos, factor):
        pm = self.canvas.pixmap()
        if pm is None: return
        label_w, label_h = self.canvas.width(), self.canvas.height()
        pix_w, pix_h = pm.width(), pm.height()
        px, py = pos.x() - (label_w - pix_w) // 2, pos.y() - (label_h - pix_h) // 2
        if 0 <= px < pix_w and 0 <= py < pix_h:
            span_x, span_y = pix_w * self.scale, pix_h * self.scale
            left, top = self.center[0] - span_x/2, self.center[1] - span_y/2
            self.center = (left + (px / pix_w) * span_x, top + (py / pix_h) * span_y)
        self.scale *= factor
        self.update_zoom_label()

    def keyPressEvent(self, event):
        step = 0.15
        pm = self.canvas.pixmap()
        if pm is None: return
        span_x, span_y = pm.width() * self.scale, pm.height() * self.scale
        dx, dy = 0.0, 0.0
        if event.key() == QtCore.Qt.Key_Left: dx = -step * span_x
        elif event.key() == QtCore.Qt.Key_Right: dx = step * span_x
        elif event.key() == QtCore.Qt.Key_Up: dy = -step * span_y
        elif event.key() == QtCore.Qt.Key_Down: dy = step * span_y
        if dx != 0.0 or dy != 0.0:
            self.center = (self.center[0] + dx, self.center[1] + dy)
            self.schedule_render()

    def closeEvent(self, event):
        if hasattr(self, 'worker') and self.worker is not None and self.worker.isRunning():
            self.worker.stop()
            self.worker.wait()
        event.accept()
        
    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, 'zoom_label') and self.zoom_label:
            self.zoom_label.move(12, 12)
            
    def update_zoom_label(self):
        zoom_factor = self.base_scale / self.scale
        self.zoom_label.setText(f"Zoom: {zoom_factor:.2f}×")

def main():
    app = QtWidgets.QApplication(sys.argv)
    app.setStyle('Fusion')
    palette = app.palette()
    palette.setColor(QtGui.QPalette.Window, QtGui.QColor(245, 245, 247))
    palette.setColor(QtGui.QPalette.WindowText, QtGui.QColor(20, 20, 20))
    app.setPalette(palette)
    window = FractalExplorer()
    window.show()
    sys.exit(app.exec_())

if __name__ == '__main__':
    main()
