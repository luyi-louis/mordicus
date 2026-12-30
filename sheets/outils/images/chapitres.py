#!/usr/bin/env python3
"""The pictures that open the chapters of the book, for the chapters that no picture of the day suits: light on pure black, golden rectangle.

Louis, 30 December 2026: « à chaque chapitre, juste en dessous du sommaire, mettre une belle image […] qui a été calculée et qui a un
lien avec le chapitre en question ». Each function computes one picture from the equation named in its first line; the look comes
from style.py. Which chapter takes which picture, and its caption: Images/chapitres/chapitres.json.

  python3 -B outils/images/chapitres.py [name ...]      Images/chapitres/<name>.webp"""
# SPDX-License-Identifier: Apache-2.0
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ctypes
import numpy as np
from PIL import Image
from scipy import ndimage, special
import style
from style import at, f32, glow, lib, shade, signed, srgb

OUT = style.OUT / "chapitres"
W, H, K, A = 1618, 1000, 2, 1.618          # the picture spans x in [-A, A], y in [-1, 1]
DRAW = {}


def picture(f):
    DRAW[f.__name__.replace("_", "-")] = f
    return f


def field(k=1):
    """The coordinates of each pixel."""
    x, y = np.meshgrid(np.linspace(-A, A, W * k), np.linspace(1, -1, H * k))
    return x, y


class Sheet:
    """Lines of light on a plane."""
    def __init__(self):
        self.light = np.zeros((H * K, W * K, 3), np.float32)

    def line(self, x, y, colour, r=1.1, gain=1.):
        """A curve; colour: a linear colour, or one for each point."""
        x, y = np.asarray(x, float), np.asarray(y, float)
        p = f32(np.stack([(x + A) / (2 * A) * W * K, (1 - y) / 2 * H * K], -1)); c = f32(np.broadcast_to(colour, (len(x), 3)) * gain)
        good = np.isfinite(p).all(1); good = good[1:] & good[:-1]
        a, b, ca, cb = (np.ascontiguousarray(v[good]) for v in (p[:-1], p[1:], c[:-1], c[1:])); s = f32(np.full(len(a), r * K / 2))
        if len(a):
            lib().lines(ctypes.c_long(len(a)), at(a), at(b), at(ca), at(cb), at(s), at(s), W * K, H * K, at(self.light))
        return self

    def done(self, halo=.35, gain=1.):
        light = self.light.reshape(H, K, W, K, 3).mean((1, 3)) * gain
        soft = sum(ndimage.gaussian_filter(light, (s, s, 0)) for s in (3, 9, 24)) / 3
        light = light + halo * soft
        return srgb(1 - np.exp(-1.6 * light)) / srgb(1 - np.exp(-1.6 * 2.2))


def contour(v, levels, width=1.2):
    """1 on the level lines of v, a few pixels wide whatever the slope."""
    g = np.hypot(*np.gradient(v)) + 1e-12; t = np.zeros_like(v)
    for c in levels:
        t = np.maximum(t, np.exp(-((v - c) / g / width) ** 2))
    return t


def panels(draw, n, columns, name=None, margin=.06):
    """n square drawings, each a function of (i, x, y) in [-1, 1]; returns one field."""
    rows = -(-n // columns); side = min(W / columns, H / rows); out = np.zeros((H, W), np.float32); m = int(side * (1 - margin)); g = np.linspace(-1, 1, m)
    x, y = np.meshgrid(g, -g)
    for i in range(n):
        r, c = divmod(i, columns); left = int((W - side * columns) / 2 + c * side + (side - m) / 2); top = int((H - side * rows) / 2 + r * side + (side - m) / 2)
        out[top:top + m, left:left + m] = draw(i, x, y)
    return out


# ----- Mathematics -----
@picture
def sinus_et_ses_developpements():
    """sin x and its Taylor polynomials of orders 1 to 59."""
    s = Sheet(); x = np.linspace(-24, 24, 3000); term, total = x.copy(), x.copy(); n = 30
    for k in range(n):
        s.line(x / 24 * A, np.where(abs(total) < 3.4, total, np.nan) / 2.6, glow(.35 + .6 * k / n, "aube"), 1.3, .75)
        term = -term * x * x / ((2 * k + 2) * (2 * k + 3)); total = total + term
    return s.line(x / 24 * A, np.sin(x) / 2.6, glow(1., "aube"), 2.2, 1.).done()


@picture
def sommes_de_riemann():
    """The area under a curve cut into 4, 8, 16... 512 slices: the staircases close in on the curve."""
    s = Sheet(); f = lambda u: .62 + .30 * np.sin(2.6 * u) + .16 * np.sin(6.1 * u + 1) + .07 * np.sin(13 * u); X, Y = lambda u: u * A * .95, lambda v: v * 1.72 - .90
    for k in range(8):
        n = 4 * 2 ** k; e = np.linspace(-1, 1, n + 1); h = f((e[1:] + e[:-1]) / 2); c = glow(.92 - .085 * k, "aurore"); s.line(X(np.repeat(e, 2)[1:-1]), Y(np.repeat(h, 2)), c, 2.0 - .16 * k, .9)
        for a, b in zip(e[:-1], h):
            s.line([X(a)] * 2, [Y(0), Y(b)], c, 1.2 - .1 * k, .55 / (1 + .35 * k))
    s.line([X(1)] * 2, [Y(0), Y(f(1.))], glow(.6, "aurore"), 1.2, .5); u = np.linspace(-1, 1, 2000)
    return s.line(X(u), Y(f(u)), glow(1., "aurore"), 2.6, 1.).done()


@picture
def solutions_en_faisceaux():
    """y' = sin(xy): 220 solutions, by their starting value."""
    s = Sheet(); n = 220; y = np.linspace(-5.4, 5.4, n); xs = np.linspace(0, 9, 1800); Y = [y]; f = lambda x, y: np.sin(x * y); d = xs[1]
    for x in xs[:-1]:
        a = f(x, y); b = f(x + d / 2, y + d / 2 * a); c = f(x + d / 2, y + d / 2 * b); e = f(x + d, y + d * c); y = y + d / 6 * (a + 2 * b + 2 * c + e); Y.append(y)
    Y = np.array(Y)
    for i in range(n):
        s.line(xs / 9 * 2 * A - A, Y[:, i] / 5.6, glow(.3 + .65 * i / n, "orchidee"), 1., .7)
    return s.done()


@picture
def directions_propres():
    """x' = Ax with eigenvalues 1 and -0.6: the flow lines leave one eigenvector and join the other."""
    s = Sheet(); P = np.array([[1, -.55], [.38, 1.]]); t = np.linspace(-6, 6, 1500)
    for a in np.r_[-np.geomspace(.004, 1.6, 26), np.geomspace(.004, 1.6, 26)]:
        for side in (1, -1):
            u, v = a * np.exp(t), side * .55 * np.exp(-.6 * t); q = P @ np.stack([u, v]); q[:, np.hypot(*q) > 3.2] = np.nan
            speed = np.hypot(u, .6 * v); s.line(q[0], q[1], glow(np.clip(.25 + .5 * speed / (.5 + speed), 0, .95), "cuivre"), 1.1, .8)
    for v in P.T:
        s.line([-3 * v[0], 3 * v[0]], [-3 * v[1], 3 * v[1]], glow(1., "cuivre"), 2.6, 1.)
    return s.done()


@picture
def moyennes_qui_convergent():
    """The mean of n throws of a die, n from 1 to 3000 on a logarithmic axis: 260 draws, inside 1/sqrt(n)."""
    s = Sheet(); r = np.random.default_rng(7); n = np.arange(1, 3001); x = np.log(n) / np.log(3000) * 2 * A * .96 - A * .96
    for i in range(260):
        m = np.cumsum(r.integers(1, 7, 3000)) / n - 3.5; s.line(x, m / 2.7, glow(.3 + .6 * min(1, abs(m[60]) / .5), "feu"), .9, .33)
    return s.done()


@picture
def deux_populations():
    """Two normal clouds, 150 000 points: what a test has to tell apart."""
    r = np.random.default_rng(3); k = 150000; C = np.linalg.cholesky([[.085, .03], [.03, .05]]); img = np.zeros((H, W, 3))
    for c, name in (((-.48, -.12), "aube"), ((.48, .14), "orchidee")):
        p = r.normal(size=(k, 2)) @ C.T + c; h, _, _ = np.histogram2d(p[:, 1], p[:, 0], (H, W), ((-1, 1), (-A, A))); h = ndimage.gaussian_filter(h[::-1], 1.0); img += glow(np.clip((h / .75) ** .55, 0, 1) * .92, name)
    return srgb(img)


@picture
def fonction_gamma():
    """|Gamma(z)| on the complex plane: level lines, and the poles at 0, -1, -2..."""
    x, y = field(); z = (x * 2.9 - .6) + 1j * y * 2.9; v = np.log(np.abs(special.gamma(z)) + 1e-9); t = contour(v, np.arange(-9, 6, .4), 1.0)
    return shade(np.clip(t * (.42 + .5 * special.expit(.75 * v)) + .10 * special.expit(v), 0, 1), "aurore")


# ----- Mechanics and materials -----
@picture
def train_epicycloidal():
    """Points of a planet that rolls without slipping on the sun gear: from its centre, a circle, to its rim, an epicycloid."""
    s = Sheet(); R, r = .43, .43 / 3; t = np.linspace(0, 2 * np.pi, 5000)
    for i, d in enumerate(np.linspace(0, 1.0, 22) * r):
        x = (R + r) * np.cos(t) - d * np.cos((R + r) / r * t); y = (R + r) * np.sin(t) - d * np.sin((R + r) / r * t); s.line(x * 1.32, y * 1.32, glow(.3 + .65 * i / 21, "cuivre"), 1.2 + (i == 21) * 1.4, .8)
    s.line(R * 1.32 * np.cos(t), R * 1.32 * np.sin(t), glow(.55, "perle"), 1.6, .8)
    for a in (0, 2 * np.pi / 3, 4 * np.pi / 3):
        s.line(1.32 * ((R + r) * np.cos(a) + r * np.cos(t)), 1.32 * ((R + r) * np.sin(a) + r * np.sin(t)), glow(.4, "perle"), 1.2, .7)
    return s.line(1.32 * (R + 2 * r) * np.cos(t), 1.32 * (R + 2 * r) * np.sin(t), glow(.45, "perle"), 1.6, .8).done()


@picture
def contact_de_hertz():
    """Principal stress difference under a cylinder pressed on a plane (McEwen): fringes as seen between crossed polarisers."""
    x, y = field(); a = .42; z = np.maximum(.8 - y, 1e-4); q = a * a - x * x + z * z; root = np.sqrt(q * q + 4 * x * x * z * z)
    m = np.sqrt(np.maximum((root + q) / 2, 1e-9)); n = np.sqrt(np.maximum((root - q) / 2, 0)) * np.sign(x); r = (z * z + n * n) / (m * m + n * n)
    sx, sz, t = -(m * (1 + r) - 2 * z) / a, -m * (1 - r) / a, n * (m * m - z * z) / (m * m + n * n) / a; d = np.sqrt((sx - sz) ** 2 + 4 * t * t)
    v = np.sin(np.pi * 9 * d) ** 2 * np.clip(d / .10, 0, 1) ** .8; v[y > .8] = 0
    c = np.exp(-((np.hypot(x, y - 3.8) - 3.0) / .003) ** 2) * (y > .8); return shade(np.maximum(v * (.35 + .6 * np.clip(d / .6, 0, 1)), .55 * c), "feu")


@picture
def plaque_percee():
    """A plate pulled to left and right, with a hole (Kirsch, 1898): lines of equal principal stress difference."""
    x, y = field(); r, th = np.hypot(x, y), np.arctan2(y, x); a = .30; k = (a / np.maximum(r, a)) ** 2
    rr = .5 * (1 - k) + .5 * (1 - 4 * k + 3 * k * k) * np.cos(2 * th); tt = .5 * (1 + k) - .5 * (1 + 3 * k * k) * np.cos(2 * th); rt = -.5 * (1 + 2 * k - 3 * k * k) * np.sin(2 * th)
    d = np.sqrt((rr - tt) ** 2 + 4 * rt * rt); v = np.sin(np.pi * 7 * (d - 1)) ** 2; edge = np.clip((1.62 - np.hypot(x, y * 1.45)) / .5, 0, 1)
    return shade(np.where(r < a, 0, v * (.3 + .22 * d) * edge), "aube")


@picture
def dentures_en_developpante():
    """Two gears with involute teeth, 27 and 17: the flanks touch along one straight line."""
    s = Sheet(); m = .066; al = np.radians(20); inv = np.tan(al) - al
    def gear(z, cx, turn, name):
        rp = m * z / 2; rb = rp * np.cos(al); ra, rf = rp + m, rp - 1.25 * m; t = np.linspace(0, np.sqrt(max((ra / rb) ** 2 - 1, 0)), 60); rho = rb * np.sqrt(1 + t * t); ph = t - np.arctan(t); half = np.pi / 2 / z + inv
        X, Y = [], []
        for k in range(z):
            c = turn + 2 * np.pi * k / z; a1, a2 = c - half + ph, c + half - ph; ang = np.r_[c - half, a1, a2[::-1], c + half]; rad = np.r_[rf, rho, rho[::-1], rf]; X += list(cx + rad * np.cos(ang)); Y += list(rad * np.sin(ang))
        X, Y = np.r_[X, X[0]], np.r_[Y, Y[0]]
        for i, f in enumerate(np.linspace(1, .22, 15)):
            s.line(cx + (X - cx) * f, Y * f, glow(.85 - .045 * i, name), 2. if i == 0 else 1., 1. if i == 0 else .6)
        return rp
    r1, r2 = m * 27 / 2, m * 17 / 2; mid = r1 - (r1 + r2) / 2; gear(27, mid - r1, 0, "cuivre"); gear(17, mid + r2, np.pi + np.pi / 17, "orchidee"); u = np.linspace(-.24, .24, 2)
    return s.line(mid + u * np.sin(al), u * np.cos(al), glow(1., "perle"), 2., 1.).done()


@picture
def parcours_de_fraise():
    """A milling cutter that clears a pocket in trochoidal passes: its path, by time."""
    s = Sheet(); t = np.linspace(0, 1, 60000); n = 46; u = t * 5; row = np.floor(np.minimum(u, 4.9999)); f = np.minimum(u, 4.9999) - row; way = np.where(row % 2 == 0, f, 1 - f)
    cx = (way * 2 - 1) * 1.28; cy = .72 - row * .36; ph = 2 * np.pi * n * f
    return s.line(cx + .13 * np.cos(ph), cy + .165 * np.sin(ph), glow(.28 + .7 * t, "feu"), 1.3, .85).done()


# ----- Heat, thermodynamics, energy -----
@picture
def isothermes_de_van_der_waals():
    """P(v) of the van der Waals gas, T from 0.80 to 1.45 times the critical temperature."""
    s = Sheet(); v = np.geomspace(.45, 9, 1500); n = 46
    for i, T in enumerate(np.linspace(.80, 1.45, n)):
        p = 8 * T / (3 * v - 1) - 3 / v ** 2; p[(p > 3.4) | (p < -.3)] = np.nan; s.line(np.log(v / .45) / np.log(20) * 2 * A * .95 - A * .95, p / 1.75 - .8, glow(.25 + .7 * i / n, "feu"), 2.6 if abs(T - 1) < .008 else 1.2, .8)
    return s.done()


@picture
def chaleur_dans_le_sol():
    """Temperature of the ground over two years, down to ten metres: exp(-z/d) cos(wt - z/d), d = 2.2 m; black at the yearly mean."""
    x, y = field(); z = (1 - y) / 2 * 10; t = (x + A) / (2 * A) * 2; v = np.exp(-z / 2.2) * np.cos(2 * np.pi * (t - .55) - z / 2.2)
    return signed(np.sign(v) * np.abs(v) ** .62 * .93)


@picture
def panneau_solaire():
    """Power of a solar cell against its voltage, for 40 illuminations: the summits are the operating points."""
    s = Sheet(); v = np.linspace(0, .70, 1200); best = []
    for i, e in enumerate(np.linspace(.04, 1, 40)):
        p = v * (e - 1e-9 * (np.exp(v / .0295) - 1)); k = np.argmax(p); best.append((v[k], p[k])); p[p < -.02] = np.nan
        s.line(v / .70 * 2 * A * .93 - A * .93, p / .56 * 1.7 - .85, glow(.25 + .7 * e, "feu"), 1.3, .8)
    b = np.array(best); return s.line(b[:, 0] / .70 * 2 * A * .93 - A * .93, b[:, 1] / .56 * 1.7 - .85, glow(1., "feu"), 2.4, 1.).done()


# ----- Electricity -----
@picture
def circuit_de_chua():
    """Two capacitors, an inductor and a non-linear diode: the double scroll of Chua's circuit."""
    s = Sheet(); a, b, m0, m1 = 15.6, 28., -1.143, -.714; q = np.array([.7, 0, 0]); d = .004; P = np.empty((90000, 3))
    f = lambda q: np.array([a * (q[1] - q[0] - (m1 * q[0] + .5 * (m0 - m1) * (abs(q[0] + 1) - abs(q[0] - 1)))), q[0] - q[1] + q[2], -b * q[1]])
    for i in range(len(P)):
        k1 = f(q); k2 = f(q + d / 2 * k1); k3 = f(q + d / 2 * k2); k4 = f(q + d * k3); q = q + d / 6 * (k1 + 2 * k2 + 2 * k3 + k4); P[i] = q
    P = P[3000:]; u = P[:, 0] * .56; v = P[:, 2] * .20 + P[:, 1] * .55
    return s.line(u, v, glow(np.clip(.3 + .6 * (P[:, 1] + .45) / .9, .2, .95), "lagon"), .9, .32).done()


@picture
def largeur_des_impulsions():
    """Pulse width modulation: each row is one period of the carrier, the light is where the switch conducts, over two periods of the sine."""
    x, y = field(2); rows = 84; r = np.floor((1 - y) / 2 * rows); inside = ((1 - y) / 2 * rows) % 1; duty = .5 + .42 * np.sin(2 * np.pi * r / rows * 2); on = abs(x) / (A * .93) < duty
    v = on * np.exp(-((inside - .5) / .27) ** 4) * (.30 + .62 * (1 - (abs(x) / (A * .93) / duty.clip(.02)) ** 2 * .75)); v = v.reshape(H, 2, W, 2).mean((1, 3)); return shade(v, "aube")


@picture
def hacheur_chaotique():
    """Current of a chopper at each clock tick, held under a ceiling: steady while the fall is slower than the rise, chaotic beyond (ratio of the slopes from 0.9 to 2.6)."""
    k = 1100; a = np.linspace(.9, 2.6, W * 2); r = np.random.default_rng(2); i = r.random(W * 2) * .5; h = np.zeros((H, W * 2)); m = .62; c = np.arange(W * 2)
    for n in range(4 * k):
        on = (1 - i) / m; i = np.where(on >= 1, i + m, 1 - a * m * (1 - on))
        if n > 400:
            q = ((i + .62) / 1.68 * H).astype(int); g = (q >= 0) & (q < H); h[H - 1 - q[g], c[g]] += 1
    v = h.reshape(H, W, 2).sum(-1); v = ndimage.gaussian_filter(v, .5); return shade(np.clip((v / 34) ** .55, 0, 1) * .96, "aurore")


@picture
def reponses_indicielles():
    """Step response of a second-order system, damping from 0.04 to 2."""
    s = Sheet(); t = np.linspace(0, 26, 3000); n = 60
    for i, z in enumerate(np.geomspace(.04, 2., n)):
        r = np.roots([1, 2 * z, 1]).astype(complex); r[1] += 1e-6; y = 1 - (r[1] * np.exp(r[0] * t) - r[0] * np.exp(r[1] * t)).real / (r[1] - r[0]).real if abs((r[1] - r[0]).imag) < 1e-9 else (1 - (r[1] * np.exp(r[0] * t) - r[0] * np.exp(r[1] * t)) / (r[1] - r[0])).real
        s.line(t / 26 * 2 * A * .96 - A * .96, y * .92 - .92, glow(.95 - .65 * i / n, "aube"), 1.2, .75)
    return s.done()


@picture
def champ_d_un_induit():
    """Vector potential of a rotor crossed by currents, in the field of its two poles: its level lines are the field lines."""
    x, y = field(); v = 1.15 * y; r = np.hypot(x, y)
    for k in range(24):
        a = 2 * np.pi * (k + .5) / 24; sx, sy = .46 * np.cos(a), .46 * np.sin(a); v = v - .058 * np.sign(np.cos(a)) * np.log(np.hypot(x - sx, y - sy) + .012)
    t = contour(v, np.arange(-3, 3, .075), 1.1) * np.clip((1.7 - np.hypot(x, y * 1.4)) / .6, 0, 1); rim = np.exp(-((r - .52) / .003) ** 2)
    return shade(np.maximum(t * (.38 + .55 * np.exp(-((r - .5) / .35) ** 2)), .5 * rim), "cuivre")


@picture
def champ_tournant():
    """Six magnetic poles seen by a rotor that turns: field lines of r^3 cos 3(theta - a ln r)."""
    x, y = field(); r = np.hypot(x, y) + 1e-9; th = np.arctan2(y, x); g = (r / .62) ** 3 / (1 + (r / .62) ** 6) * 2; ph = 3 * th + 2.2 * np.log(r / .62); v = g * np.cos(ph)
    t = contour(v, np.arange(-.95, 1, .1), 1.2); b = g * (.35 + .65 * np.abs(np.sin(ph))); return shade(np.clip(t * (.25 + .7 * b), 0, 1), "orchidee")


@picture
def bobines_de_helmholtz():
    """Field lines of two coils one radius apart, seen from the side: level lines of r A_phi, elliptic integrals."""
    x, y = field(2); r = np.abs(y) * 1.75 + 1e-6; v = np.zeros_like(x)
    for z0 in (-.5, .5):
        z = x * 1.75 - z0; k2 = 4 * r / ((1 + r) ** 2 + z * z); v = v + np.sqrt((1 + r) ** 2 + z * z) * ((1 - k2 / 2) * special.ellipk(k2) - special.ellipe(k2))
    t = contour(v, np.geomspace(.008, 5, 40), 2.0); t = (t * (.28 + .62 * np.clip(v / 1.4, 0, 1) ** .6)).reshape(H, 2, W, 2).mean((1, 3)); return shade(t, "feu")


@picture
def effet_de_peau():
    """Current density in a round copper wire of 10 mm radius, at 50 Hz, 200 Hz, 800 Hz, 3 kHz, 12 kHz and 50 kHz: |J0(kr)|."""
    def one(i, x, y):
        f = (50, 200, 800, 3000, 12000, 50000)[i]; k = (1 - 1j) / (np.sqrt(1 / (np.pi * f * 4e-7 * np.pi * 5.9e7)) / .010); r = np.hypot(x, y) / .93; q = np.where(r < 1, r, 0)
        return np.where(r < 1, (.12 + .88 * np.abs(special.jve(0, k * q) / special.jve(0, k)) * np.exp(np.abs(k.imag) * (q - 1))) * np.clip((1 - r) / .012, 0, 1), 0) * .92
    return shade(panels(one, 6, 3), "feu")


@picture
def dipole_qui_rayonne():
    """Field lines of an oscillating electric dipole at one instant: level lines of sin^2(theta) (cos u / u + sin u), u = kr - wt."""
    x, y = field(2); r = np.hypot(x, y) * 17 + 1e-6; s2 = (x * 17 / r) ** 2; v = s2 * (np.cos(r - 1.1) / r + np.sin(r - 1.1)); t = contour(v, (-.8, -.6, -.4, -.2, -.08, .08, .2, .4, .6, .8), 2.0)
    t = (t * (.32 + .62 / (1 + (r / 11) ** 2))).reshape(H, 2, W, 2).mean((1, 3)); return shade(t, "aube")


@picture
def modes_d_un_guide():
    """Electric energy of the first eight modes of a rectangular guide, twice as wide as high."""
    M = [("TE", 1, 0), ("TE", 2, 0), ("TE", 0, 1), ("TE", 1, 1), ("TM", 1, 1), ("TE", 2, 1), ("TE", 3, 1), ("TM", 3, 1)]; w, h = 480, 240; out = np.zeros((H, W)); X, Y = np.meshgrid(np.linspace(0, np.pi, w), np.linspace(0, np.pi, h))
    for i, (k, m, n) in enumerate(M):
        kx, ky = m, 2 * n; ex, ey = (ky * np.cos(m * X) * np.sin(n * Y), kx * np.sin(m * X) * np.cos(n * Y)) if k == "TE" else (kx * np.cos(m * X) * np.sin(n * Y), ky * np.sin(m * X) * np.cos(n * Y)); e = ex ** 2 + ey ** 2; e = e / e.max()
        c, r = i % 3, i // 3
        left, top = int((W - 3 * w - 2 * 40) / 2) + c * (w + 40), int((H - 3 * h - 2 * 60) / 2) + r * (h + 60); left += (w + 40) // 2 if r == 2 else 0; out[top:top + h, left:left + w] = .10 + .85 * e
    return shade(out, "orchidee")


# ----- Relativity, chemistry -----
@picture
def temps_propre():
    """Uniformly accelerated travellers in Minkowski's plane: hyperbolas, and the lines of equal proper time, between the two light rays."""
    s = Sheet(); t = np.linspace(-3.6, 3.6, 900)
    for side in (1, -1):
        for i, a in enumerate(np.geomspace(.05, 2.4, 24)):
            s.line(side * a * np.cosh(t), a * np.sinh(t), glow(np.clip(.95 - .6 * np.abs(t) / 2.6, .15, 1), "aurore"), 1.2, .8); s.line(a * np.sinh(t), side * a * np.cosh(t), glow(np.clip(.6 - .4 * np.abs(t) / 2.6, .1, 1), "aurore"), .9, .5)
        for q in np.linspace(-2.4, 2.4, 25):
            s.line([0, side * 3 * np.cosh(q)], [0, side * 3 * np.sinh(q)], glow(.4, "aurore"), .8, .5)
    for e in (1, -1):
        s.line([-2, 2], [-2 * e, 2 * e], glow(1., "aurore"), 2.4, 1.)
    return s.done()


@picture
def liaison_de_l_hydrogene():
    """The two orbitals of H2+ built from two 1s: bonding on the left, antibonding on the right; the colour gives the sign."""
    x, y = field(); out = np.zeros_like(x)
    for c, e in ((-A / 2, 1), (A / 2, -1)):
        u = (x - c) * 6.2; v = y * 6.2; a = np.exp(-np.hypot(u - 1, v)) + e * np.exp(-np.hypot(u + 1, v)); out = np.where(np.sign(x) == np.sign(c), a / (1.14 if e > 0 else .87), out)
    lines = 1 - .55 * contour(np.log(np.abs(out) + 1e-9), np.log(np.geomspace(.02, .9, 9)), 1.0); return signed(np.sign(out) * np.abs(out) ** .62 * lines * .95)


@picture
def orbitales_d():
    """The five 3d orbitals cut by the plane that shows them best; the colour gives the sign."""
    out = np.zeros((H, W)); y, x = np.mgrid[0:H, 0:W]
    for i, (cx, cy) in enumerate(((545, 262), (1073, 262), (290, 738), (809, 738), (1328, 738))):
        X, Y = (x - cx) / 250 * 13, (cy - y) / 250 * 13; r = np.hypot(X, Y) + 1e-9; c, s = Y / r, X / r
        out += r * r * np.exp(-r / 1.12) * ((3 * c * c - 1) / 1.732 if i == 0 else s * s - c * c if i == 1 else 2 * s * c * (-1 if i == 3 else 1))
    out /= np.abs(out).max(); return signed(np.sign(out) * np.abs(out) ** .8 * .95)


@picture
def orbitales_du_benzene():
    """The six pi orbitals of benzene in Hueckel's model, seen from above, in order of energy."""
    a = np.arange(6) * np.pi / 3 + np.pi / 6; M = [np.ones(6), np.cos(a - np.pi / 6), np.sin(a - np.pi / 6), np.cos(2 * (a - np.pi / 6)), np.sin(2 * (a - np.pi / 6)), np.cos(3 * (a - np.pi / 6))]
    def one(i, x, y):
        v = sum(c * np.exp(-((x - .5 * np.cos(t)) ** 2 + (y - .5 * np.sin(t)) ** 2) / .034) for c, t in zip(M[i] / np.abs(M[i]).max(), a)); ring = np.zeros_like(x)
        for k in range(6):
            p, q = np.array([np.cos(a[k]), np.sin(a[k])]) * .5, np.array([np.cos(a[k] - np.pi / 3), np.sin(a[k] - np.pi / 3)]) * .5; d = q - p; u = np.clip(((x - p[0]) * d[0] + (y - p[1]) * d[1]) / (d @ d), 0, 1); ring = np.maximum(ring, np.exp(-(np.hypot(x - p[0] - u * d[0], y - p[1] - u * d[1]) / .008) ** 2))
        return np.where(np.abs(v) > .22 * ring, v, .22 * ring)
    return signed(np.clip(panels(one, 6, 3), -1, 1) * .93)


@picture
def deux_vallees_et_un_col():
    """Energy surface of Mueller and Brown: two stable states, and the pass a reaction has to cross."""
    x, y = field(); X = x * .98 - .32; Y = y * 1.12 + .75; v = 0
    for a, b, c, d, p, q in ((-200, -1, 0, -10, 1, 0), (-100, -1, 0, -10, 0, .5), (-170, -6.5, 11, -6.5, -.5, 1.5), (15, .7, .6, .7, -1, 1)):
        v = v + a * np.exp(b * (X - p) ** 2 + c * (X - p) * (Y - q) + d * (Y - q) ** 2)
    t = contour(v, np.arange(-145, 90, 9.), 1.1); deep = np.clip((80 - v) / 225, 0, 1); return shade(t * (.22 + .75 * deep) + .20 * deep ** 2, "feu")


@picture
def demixtion():
    """Two liquids that separate (Cahn and Hilliard, 1958): the interfaces shrink, the domains grow."""
    h, w = 400, 647; r = np.random.default_rng(5); c = r.normal(.30, .06, (h, w)); kx, ky = np.fft.rfftfreq(w) * 2 * np.pi, np.fft.fftfreq(h) * 2 * np.pi; k2 = ky[:, None] ** 2 + kx[None] ** 2; d = .5
    for _ in range(5200):
        c = np.fft.irfft2((np.fft.rfft2(c) - d * k2 * np.fft.rfft2(c ** 3 - 3 * c)) / (1 + d * k2 * (2 + k2)), (h, w))
    c = ndimage.zoom(c, (H / h, W / w), order=3, mode="grid-wrap")[:H, :W]; g = np.hypot(*np.gradient(ndimage.gaussian_filter(c, 1.5))); g /= np.percentile(g, 99.5); return shade(np.clip(.12 * (c > 0) + .85 * g ** 1.3, 0, 1), "lagon")


@picture
def courbes_de_titrage():
    """pH of a weak acid while a strong base is poured, for pKa from 1 to 12."""
    s = Sheet(); pk = np.linspace(1, 12, 56); ph = np.linspace(.6, 13.6, 2600); h = 10 ** -ph; oh = 1e-14 / h; c = .1
    for i, p in enumerate(pk):
        ka = 10 ** -p; f = ka / (ka + h); v = (c * f - h + oh) / (c + h - oh); v[(v < 0) | (v > 2)] = np.nan; s.line(v * A * .95 - A * .95, (ph - 7) / 7 * .98, glow(.28 + .68 * i / len(pk), "orchidee"), 1.2, .8)
    return s.done()


@picture
def courbes_de_butler_volmer():
    """Current against overpotential, exchange current from 1 to 10^-7: a fast couple is a vertical line, a slow one a plateau."""
    s = Sheet(); e = np.linspace(-.5, .5, 3000); n = 48
    for i, k in enumerate(np.logspace(0, -7, n)):
        a = np.exp(np.clip(e / .0257 * .5, -40, 40)); num = k * (a - 1 / a); j = num / (1 + k * (a + 1 / a)); s.line(e / .5 * A * .95, j * .88, glow(.95 - .65 * i / n, "cuivre"), 1.2, .8)
    return s.done()


@picture
def raies_de_rotation():
    """Rotation-vibration spectrum of carbon monoxide at 300 K: branch P on the left, branch R on the right."""
    x, y = field(); nu = 2143.27 + x / A * 125; v = np.zeros(W); nu = nu[0]; B, D = 1.9313, .0175; T = 300 * .695
    for J in range(0, 32):
        for new in (J - 1, J + 1):
            if new < 0:
                continue
            c = 2143.27 + (B - D) * new * (new + 1) - B * J * (J + 1); I = max(J, new) * np.exp(-B * J * (J + 1) / T); v += I / (1 + ((nu - c) / .16) ** 2)
    v = v / v.max(); fall = np.exp(-((np.abs(y) / .93) ** 10)); return shade(np.clip(v[None] ** .8 * fall, 0, 1) * .97, "feu")


# ----- Laboratory and tools -----
@picture
def dix_mille_mesures():
    """Ten thousand measurements of a point, and the circles at one, two and three standard deviations."""
    s = Sheet(); r = np.random.default_rng(11); p = r.normal(0, .27, (10000, 2)); d = np.hypot(*p.T) / .27; c = glow(np.clip(.98 - .24 * d, .15, 1), "feu")
    for q, k in zip(p, c):
        s.line([q[0] - .0012, q[0] + .0012], [q[1], q[1]], k, 2.4, 1.)
    t = np.linspace(0, 2 * np.pi, 900)
    for k in (1, 2, 3):
        s.line(.27 * k * np.cos(t), .27 * k * np.sin(t), glow(.55, "perle"), 1.4, .8)
    return s.done(.5)


@picture
def papier_logarithmique():
    """Three decades by two, and the power laws x^(1/3), x^(1/2), x, x^2, x^3: on such paper they are straight lines."""
    s = Sheet(); X, Y = lambda u: u / 3 * 2 * A * .94 - A * .94, lambda v: v / 1.854 * 1.88 - .94
    for d in range(3):
        for k in range(1, 10):
            u = d + np.log10(k); s.line([X(u)] * 2, [-.94, .94], glow(.62 if k == 1 else .34, "perle"), 1.6 if k == 1 else .9, .7)
            if d < 2 and u <= 1.854:
                s.line([-A * .94, A * .94], [Y(u)] * 2, glow(.62 if k == 1 else .34, "perle"), 1.6 if k == 1 else .9, .7)
    s.line([X(3)] * 2, [-.94, .94], glow(.62, "perle"), 1.6, .7)
    for i, p in enumerate((1 / 3, .5, 1, 2, 3)):
        u = np.linspace(0, 3, 400); v = p * u; v[v > 1.854] = np.nan; s.line(X(u), Y(v), glow(.55 + .1 * i, "feu"), 3., 1.)
    return s.done()


@picture
def lignes_d_un_champ():
    """A plane vector field with sources and whirls: 900 field lines, by the strength of the field."""
    s = Sheet(); r = np.random.default_rng(4); C = np.c_[r.uniform(-1.5, 1.5, 11), r.uniform(-.9, .9, 11)]; q = r.choice([-1, 1], 11) * r.uniform(.4, 1, 11); w = r.choice([-1, 1], 11) * r.uniform(.2, 1., 11); P = np.c_[r.uniform(-A, A, 900), r.uniform(-1, 1, 900)]
    def f(P):
        d = P[:, None] - C[None]; n = (d ** 2).sum(-1) + .02; return np.stack([((q * d[..., 0] - w * d[..., 1]) / n).sum(1), ((q * d[..., 1] + w * d[..., 0]) / n).sum(1)], -1)
    T, V = [P], []
    for _ in range(170):
        v = f(P); n = np.linalg.norm(v, axis=1, keepdims=True); V.append(n[:, 0]); m = f(P + .0025 * v / n); P = P + .005 * m / np.linalg.norm(m, axis=1, keepdims=True); T.append(P)
    T, V = np.array(T), np.array(V + [V[-1]])
    for i in range(900):
        s.line(T[:, i, 0], T[:, i, 1], glow(np.clip(.22 + .17 * V[:, i] / 1.6, 0, .97), "aurore") * np.linspace(.15, 1, len(T))[:, None], 1.1, .8)
    return s.done()


# ----- Computing -----
@picture
def ordre_de_morton():
    """Morton's order, 1966: the bits of the row and of the column interleaved. Neighbours in the plane stay close in memory."""
    s = Sheet(); n = 5; k = np.arange(4 ** n * 2); x = sum(((k >> 2 * i) & 1) << i for i in range(n + 1)); y = sum(((k >> 2 * i + 1) & 1) << i for i in range(n + 1)); m = 2 ** n
    return s.line((x + .5 - m) / m * 1.50, .94 - (y + .5) / m * 1.88, glow(.28 + .7 * k / k[-1], "aube"), 2.2, .95).done()


@picture
def hypercube():
    """The 128 processors of a seven-dimensional hypercube and their 448 links; seven steps at most from one to any other."""
    s = Sheet(); n = 7; a = np.arange(n) * np.pi / n + .11; axis = np.c_[np.cos(a), np.sin(a)] * .40; b = np.array([[(i >> j & 1) - .5 for j in range(n)] for i in range(2 ** n)]); p = b @ axis
    p *= .93 / np.abs(p[:, 1]).max(); p[:, 0] *= 1.45
    for i in range(2 ** n):
        for j in range(n):
            if not i >> j & 1:
                q = i | 1 << j; s.line(*zip(p[i], p[q]), glow(.35 + .09 * j, "orchidee"), 1.1, .7)
    for q in p:
        s.line([q[0] - .003, q[0] + .003], [q[1]] * 2, glow(1., "orchidee"), 7, 1.)
    return s.done()


@picture
def reseau_au_hasard():
    """What a network of nine layers computes before any training: its output for each point of the plane."""
    x, y = field(); r = np.random.default_rng(31); n = 32; v = np.stack([x, y], -1).reshape(-1, 2) @ r.normal(0, 2.3, (2, n)) + r.normal(0, 1.2, n); v = np.tanh(v)
    for _ in range(8):
        v = np.tanh(v @ r.normal(0, 1.75 / np.sqrt(n), (n, n)) + r.normal(0, .2, n))
    v = (v @ r.normal(0, 1.5 / np.sqrt(n), (n, 1)))[:, 0].reshape(H, W); v = (v - v.mean()) / v.std(); t = contour(v, np.arange(-3, 3.1, .3), 1.0); g = np.hypot(*np.gradient(v)); g = np.clip(g / np.percentile(g, 97), 0, 1) ** .7
    return shade(np.clip(t * (.30 + .6 * g) + .16 * g, 0, 1), "aurore")


def write(name):
    rgb = np.clip(DRAW[name](), 0, 1); rgb = np.where(rgb < 1.2 / 255, 0, rgb); OUT.mkdir(parents=True, exist_ok=True)
    Image.fromarray((rgb[:H, :W] * 255 + .5).astype(np.uint8)).save(OUT / f"{name}.webp", quality=93, method=5)


if __name__ == "__main__":
    import time
    for name in sys.argv[1:] or DRAW:
        t = time.time()
        try:
            write(name); print(f"{name}: {time.time() - t:.1f} s", flush=True)
        except Exception as e:
            print(f"{name}: FAILED {type(e).__name__}: {e}", flush=True)
