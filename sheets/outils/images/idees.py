#!/usr/bin/env python3
"""Compute the pictures of ideas from many countries of the picture of the day: Images/<id>.webp.

Usage:  python3 -B outils/images/idees.py [--out DIR] [id ...]     compute (every picture by default)
        python3 -B outils/images/idees.py --large [id ...]         the double size, Images/grand/
        python3 -B outils/images/idees.py --check [id ...]         exact values, invariants and convergence, nothing written
        python3 -B outils/images/idees.py --list

Needs numpy, scipy, Pillow and a C compiler named cc: the two loops that numpy cannot vectorise are C text, compiled once a
run into a temporary folder. Every picture is computed from its equation; the captions are in Images/idees.json.
Colour: light on pure black, gradients monotone in lightness (style.py)."""
# SPDX-License-Identifier: Apache-2.0
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
import ctypes, math, resource, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np
from scipy import linalg, ndimage, special
import style
from style import glow

pi = np.pi
PICTURES, CHECKS = {}, {}


def picture(name):
    return lambda f: PICTURES.setdefault(name, f)


def check(name):
    """The function yields (what, value, limit): the check holds when |value| <= limit."""
    return lambda f: CHECKS.setdefault(name, f)


# ---------------------------------------------------------------- C kernels
KERNELS = r"""
#include <math.h>
#include <stdlib.h>
/* A cloud with an axis of symmetry along x: light per unit length t[ix][ir][3], added up along the line of sight of each pixel */
void cloud(int w, int h, const double *eye, const double *f, const double *r, const double *u, double k, double x0, double x1, double rm, int nx, int nr, const float *t, int n, float *im) {
#pragma omp parallel for schedule(dynamic, 8) num_threads(2)
    for (int j = 0; j < h; j++) for (int i = 0; i < w; i++) {
        double a = (i + .5 - w * .5) / k, b = (h * .5 - j - .5) / k, d[3], l = 0, s[3] = {0, 0, 0};
        for (int c = 0; c < 3; c++) { d[c] = f[c] + a * r[c] + b * u[c]; l += d[c] * d[c]; }
        l = sqrt(l); for (int c = 0; c < 3; c++) d[c] /= l;
        double A = d[1] * d[1] + d[2] * d[2], B = eye[1] * d[1] + eye[2] * d[2], D = B * B - A * (eye[1] * eye[1] + eye[2] * eye[2] - rm * rm); if (D <= 0) continue;
        double e = (x0 - eye[0]) / d[0], g = (x1 - eye[0]) / d[0], p = fmax((-B - sqrt(D)) / A, fmin(e, g)), q = fmin((-B + sqrt(D)) / A, fmax(e, g)), dl = (q - p) / n; if (q <= p) continue;
        for (int m = 0; m < n; m++) {
            double v = p + (m + .5) * dl, X = (eye[0] + v * d[0] - x0) / (x1 - x0) * (nx - 1), y = eye[1] + v * d[1], z = eye[2] + v * d[2], Y = sqrt(y * y + z * z) / rm * (nr - 1);
            int ix = (int)fmin(nx - 2, fmax(0, X)), iy = (int)fmin(nr - 2, Y); X -= ix; Y -= iy; const float *o = t + 3 * ((long)ix * nr + iy);
            for (int c = 0; c < 3; c++) s[c] += (1 - X) * ((1 - Y) * o[c] + Y * o[3 + c]) + X * ((1 - Y) * o[3 * nr + c] + Y * o[3 * nr + 3 + c]);
        }
        for (int c = 0; c < 3; c++) im[3 * ((long)j * w + i) + c] = s[c] * dl;
    }
}
/* H = n^2 / 2, a periodic cubic spline of coefficients g on m x m points of step 1, and its gradient */
static inline void spline(const double *g, int m, double x, double y, double *v, double *a, double *b) {
    double X = floor(x), Y = floor(y); int i = (int)X, j = (int)Y; double t[2] = {x - X, y - Y}, p[2][4], q[2][4]; *v = *a = *b = 0;
    for (int c = 0; c < 2; c++) { double s = t[c], r = 1 - s; p[c][0] = r * r * r / 6; p[c][1] = (4 - 6 * s * s + 3 * s * s * s) / 6; p[c][2] = (4 - 6 * r * r + 3 * r * r * r) / 6; p[c][3] = s * s * s / 6;
        q[c][0] = -r * r / 2; q[c][1] = (3 * s * s - 4 * s) / 2; q[c][2] = (4 * r - 3 * r * r) / 2; q[c][3] = s * s / 2; }
    for (int k = 0; k < 4; k++) { const double *o = g + (long)((j - 1 + k + 8 * m) % m) * m; for (int l = 0; l < 4; l++) { double c = o[(i - 1 + l + 8 * m) % m]; *v += c * p[0][l] * p[1][k]; *a += c * q[0][l] * p[1][k]; *b += c * p[0][l] * q[1][k]; } }
}
/* Light rays r'' = grad(n^2 / 2), |r'| = n, all from the point (m / 2, m / 2): col[i] is left on the picture at step i. Leapfrog. Returns the largest error of |r'| / n. */
double rays(long n, const double *angle, const double *g, int m, double step, int ns, double scale, int w, const float *col, float *im) {
    double worst = 0;
#pragma omp parallel num_threads(2) reduction(max:worst)
    {
        float *own = calloc((long)w * w * 3, sizeof(float));
#pragma omp for schedule(static)
        for (long k = 0; k < n; k++) {
            double x = m * .5, y = x, v, a, b; spline(g, m, x, y, &v, &a, &b); double c = sqrt(2 * v), px = c * cos(angle[k]), py = c * sin(angle[k]), late = fmod(k * .6180339887, 1);
            for (int i = 0; i < ns; i++) {
                px += .5 * step * a; py += .5 * step * b; double ex = late * step * px, ey = late * step * py; x += step * px; y += step * py; spline(g, m, x, y, &v, &a, &b); px += .5 * step * a; py += .5 * step * b;
                double X = w * .5 + (x - ex - m * .5) * scale - .5, Y = w * .5 - (y - ey - m * .5) * scale - .5; if (X < 0 || Y < 0 || X >= w - 1 || Y >= w - 1) break;
                int I = (int)X, J = (int)Y; X -= I; Y -= J; float *o = own + 3 * ((long)J * w + I); const float *q = col + 3 * i;
                for (int c = 0; c < 3; c++) { o[c] += (1 - X) * (1 - Y) * q[c]; o[3 + c] += X * (1 - Y) * q[c]; o[3 * w + c] += (1 - X) * Y * q[c]; o[3 * w + 3 + c] += X * Y * q[c]; }
            }
            worst = fmax(worst, fabs(sqrt((px * px + py * py) / (2 * v)) - 1));
        }
#pragma omp critical
        for (long i = 0; i < (long)w * w * 3; i++) im[i] += own[i];
        free(own);
    }
    return worst;
}
"""
_LIB = None


def call(name, *args):
    """Call a C function: arrays by address, float as double, int as int; ('l', n) is a long."""
    global _LIB
    if _LIB is None:
        with tempfile.TemporaryDirectory(prefix="mordicus-idees-") as d:
            (Path(d) / "k.c").write_text(KERNELS)
            subprocess.run(["cc", "-O3", "-march=native", "-ffast-math", "-fopenmp", "-shared", "-fPIC", "-o", f"{d}/k.so", f"{d}/k.c", "-lm"], check=True)
            _LIB = ctypes.CDLL(f"{d}/k.so")
            _LIB.rays.restype = ctypes.c_double
    kind = lambda a: style.at(a) if isinstance(a, np.ndarray) else ctypes.c_long(a[1]) if isinstance(a, tuple) else ctypes.c_double(a) if isinstance(a, float) else ctypes.c_int(int(a))
    return getattr(_LIB, name)(*map(kind, args))


# ---------------------------------------------------------------- helpers
def sheet(w, h, wide, at=(0, 0)):
    """A canvas for plane figures: `wide` units across, centred on `at`."""
    return style.Canvas(style.camera((*at, 10), (*at, 0), w=w, h=h, up=(0, 1, 0), wide=wide))


def flat(z):
    """Complex numbers, or a pair (x, y), as points of the plane z = 0."""
    x, y = (z.real, z.imag) if np.iscomplexobj(z) else z
    return np.stack(np.broadcast_arrays(x, y, 0.), -1)


def dots(c, z, colour, width):
    """Points of light: round, Gaussian, `width` pixels in radius at 1/e."""
    z = np.atleast_1d(z); q, _ = c.cam.see(flat(z)); q = q * c.k; w = width * style.SCALE * c.k; m = math.ceil(2.6 * w)
    for (x, y), rgb in zip(q, np.broadcast_to(colour, (len(z), 3))):
        i, j = np.arange(max(0, int(x) - m), min(c.light.shape[1], int(x) + m + 1)), np.arange(max(0, int(y) - m), min(c.light.shape[0], int(y) + m + 1))
        if len(i) and len(j):
            c.light[j[0]:j[-1] + 1, i[0]:i[-1] + 1] += (np.exp(-((i + .5 - x) ** 2 + (j[:, None] + .5 - y) ** 2) / w ** 2)[..., None] * rgb).astype(np.float32)


def arms(c, a, b, ca, cb, width):
    """Straight threads from the points a to the points b, their colour from ca to cb; in 12 pieces, for the speed."""
    s = np.linspace(0, 1, 13)[:, None]; mix = lambda u, v: u[:, None] * (1 - s) + v[:, None] * s
    c.threads(mix(a, b), mix(*(np.broadcast_to(q, a.shape) for q in (ca, cb))), width)


def rk4(f, y, h):
    a = f(y); b = f(y + h / 2 * a); c = f(y + h / 2 * b); d = f(y + h * c)
    return y + h / 6 * (a + 2 * b + 2 * c + d)


# ---------------------------------------------------------------- Fourier, on a circle
@picture("serie-de-fourier-sur-un-cercle")
def closed_strings(count=9):
    """Strings closed into circles, from 1 to 9 wavelengths around, each at 40 instants of its vibration."""
    c = sheet(1080, 1080, 2.06); t = np.arange(4000) * 2 * pi / 4000; gap = .1
    for n in range(1, count + 1):
        for k in range(40):
            r = .055 + gap * n + .6 * gap * np.cos(n * t) * np.cos(pi * (k + .5) / 40)
            c.threads(flat((r * np.sin(t), r * np.cos(t))), glow(.30 + .60 * (n - 1) / (count - 1), "aube") * .36, .75, True)
    return c.picture(1.4)


WHEELS = ((1, 1), (.5, 7), (1j / 3, -17))     # radius and turns: the curve of F. Farris, Mathematics Magazine 69, 1996


def wheels(t):
    """The ends of the three arms, one on the tip of the other."""
    return np.cumsum([a * np.exp(1j * n * t) for a, n in WHEELS], 0)


@picture("epicycles")
def three_wheels(count=9000):
    """Three arms carried one by the other, at 9,000 instants of a turn; the end of the last one draws the curve."""
    c = sheet(1080, 1080, 3.72); t = np.arange(count) * 2 * pi / count; z = np.concatenate([[0 * t], wheels(t)]) * np.exp(-.28j)
    for a, b, g, k in zip(z[:-1], z[1:], (.42, .56, .70), (.018, .034, .050)):
        arms(c, flat(a), flat(b), glow(g, "orchidee") * k, glow(g, "orchidee") * k, .8)
    c.threads(flat(z[3]), glow(.98, "orchidee") * .9, 1.5, True)
    return c.picture(1.5)


def wind(f, t, f0=3.):
    """The signal (1 + cos 2 pi f0 t) / 2, wound f turns a second."""
    return (1 + np.cos(2 * pi * f0 * t)) / 2 * np.exp(-2j * pi * f * t)


@picture("signal-enroule")
def wound(length=8.):
    """One signal of 3 periods a second, wound at nine speeds; a dot on the centre of gravity of each."""
    c = sheet(1080, 1080, 6.42); t = np.linspace(0, length, 9001)
    for i, d in enumerate((-.62, -.37, -.18, -.07, 0, .07, .18, .37, .62)):
        z = wind(3 + d, t) + (i % 3 - 1) * 2.13 + 1j * (1 - i // 3) * 2.13
        c.threads(flat(z), glow(.3 + .64 * t / length, "aurore") * (.55 if d else .14), .85); dots(c, z[:-1].mean(), glow(1, "aurore") * 1.6, 6)
    return c.picture(1.5)


# ---------------------------------------------------------------- the birth of a laser
def at_rest(a, r):
    """P(E), at rest, of the laser of pump a: one line for each a."""
    a = np.asarray(a, float)[:, None]; p = np.exp(a * r * r / 2 - r ** 4 / 4 - np.maximum(a, 0) ** 2 / 4)
    return p / (2 * pi * np.trapz(p * r, r, axis=1))[:, None]


def switched(a0, a1, times, rmax=5., n=900):
    """P(E, t) when the pump jumps from a0 to a1 at t = 0: rings of equal width, rates in detailed balance, exact in time."""
    h = rmax / n; r = (np.arange(n) + .5) * h; u = r ** 4 / 4 - a1 * r * r / 2; e = (np.arange(1, n) * h) / h ** 2; d = np.diff(u) / 2
    up, down = e / r[:-1] * np.exp(-d), e / r[1:] * np.exp(d); out = -np.append(up, 0) - np.append(0, down)
    w, v = linalg.eigh_tridiagonal(out, np.sqrt(up * down)); s = np.exp(-(u - u.min()) / 2) * np.sqrt(r)
    m = at_rest([a0], r)[0] * r; m /= 2 * pi * m.sum() * h
    return r, np.array([v @ (np.exp(w * t) * (v.T @ (m / s))) * s / r for t in times])


def rings(p, r, count=12, size=.8, half=8.):
    """P(E) for a pump, or a time, that runs along an axis: `count` slices, each a plane of light, in the haze of all the others."""
    n = len(p); cam = style.camera((17, -17, 7), (1.71, .98, -1.62), 35.5, 1080, 720); c = style.Canvas(cam); rgb = glow(np.linspace(.32, .89, n), "aube")
    light = np.maximum(p, 0) ** .7; f = np.arange(240) * 2 * pi / 240
    for i in np.linspace(0, n - 1, count).round().astype(int):
        x = -half + 2 * half * i / (n - 1)
        c.veil(np.stack(np.broadcast_arrays(x, size * r[:, None] * np.cos(f), size * r[:, None] * np.sin(f)), -1), rgb[i] * light[i][:, None, None] * 2.6, 1., 1., (False, True))
    haze = np.zeros((cam.h, cam.w, 3), np.float32)
    call("cloud", cam.w, cam.h, cam.eye, cam.f, cam.r, cam.u, float(cam.s), -half, half, float(size * r[-1]), n, len(r), style.f32(rgb[:, None] * light[..., None]), 400, haze)
    return style.film_response(style.bloom(c.small() + .30 * haze, .12, 9 * style.SCALE), 1.5)


@picture("naissance-d-un-laser")
def laser():
    """P(E) at rest, for a pump from -6 on the left to 14 on the right: a spot, then a ring."""
    r = np.linspace(0, 5, 420)
    return rings(at_rest(np.linspace(-6, 14, 600), r), r)


@picture("naissance-d-un-laser--allumage")
def laser_switched_on():
    """The same laser, its pump raised at once from -6 to 14: P(E, t), from t = 0 on the left to 0.36 on the right."""
    r, p = switched(-6., 14., np.linspace(0, .36, 600), n=600)
    return rings(p, r)


# ---------------------------------------------------------------- two circles, six spheres, eighty-one flowers
@picture("couple-de-tusi")
def tusi():
    """The ellipses drawn by the points of a diameter of the small circle, from one straight line to the other."""
    c = sheet(1080, 1080, 2.1); t = np.arange(2400) * 2 * pi / 2400
    for s in np.linspace(0, 1, 121):
        c.threads(flat((s * np.cos(t), (1 - s) * np.sin(t))), glow(.32 + .64 * s, "cuivre") * .36, .8, True)
    a = .95; z = .5 * np.exp(1j * a)
    c.threads(flat(np.exp(1j * t)), glow(.62, "cuivre") * .8, 1.3, True); c.threads(flat(z + .5 * np.exp(1j * t)), glow(.92, "cuivre") * .8, 1.3, True)
    ends = np.array([math.cos(a), 1j * math.sin(a)]); c.threads(flat(ends), glow(1, "cuivre"), 1.4); dots(c, np.append(ends, z), glow(1, "cuivre") * 1.6, 5)
    return c.picture(1.4)


def hexlet(p=(.17, .04, .09)):
    """Centres and radii: six spheres in a ring, the two they surround, the one that holds them. Inversion, from the point p, of
    seven equal spheres laid between two planes: six around one."""
    p = np.array(p)
    def ball(o, r):
        o = o - p; k = 1 / (o @ o - r * r)
        return p + k * o, abs(k * r)
    ring = [ball(np.array([2 * math.cos(pi * k / 3), 2 * math.sin(pi * k / 3), 0]), 1) for k in range(6)]
    return ring, [(p + [0, 0, .5 / h], abs(.5 / h)) for h in (1 - p[2], -1 - p[2])], ball(np.zeros(3), 1)


@picture("collier-de-six-spheres")
def six_spheres():
    """Soap bubbles of light: a necklace of six spheres around two, in a ninth, each touching its neighbours."""
    ring, core, shell = hexlet(); o, big = shell; tilt, turn = .30, -1.3
    d = np.array([math.sin(tilt) * math.cos(turn), math.sin(tilt) * math.sin(turn), math.cos(tilt)])
    cam = style.camera(o + d * big * 6.4, o, 18.6, 1080, 1080, up=(0, 1, 0)); c = style.Canvas(cam); k = c.k
    x, y = np.meshgrid((np.arange(cam.w * k) + .5) / k - cam.w / 2, cam.h / 2 - (np.arange(cam.h * k) + .5) / k); v = cam.f + (x[..., None] * cam.r + y[..., None] * cam.u) / cam.s; v /= np.linalg.norm(v, axis=-1, keepdims=True)
    size = np.array([r for _, r in ring]); t = (size - size.min()) / (size.max() - size.min())
    for (q, r), tone, gain, power in [(b, .84 - .42 * s, .065, 1.9) for b, s in zip(ring, t)] + [(b, .66, .016, 2) for b in core] + [(shell, .55, .010, 2)]:
        e = q - cam.eye; b2 = e @ e - (v @ e) ** 2; cosine = np.sqrt(np.maximum(0, 1 - b2 / r ** 2))     # of the angle between the ray and the normal
        c.light += (gain * 2 * np.minimum(1 / np.maximum(cosine, 1e-6), 14) ** power * (b2 < r * r))[..., None].astype(np.float32) * style.f32(glow(tone, "lagon"))
    return c.picture(1.5)


CHOI = np.array([[[int(c) for c in cell] for cell in row.split()] for row in (
    "51 63 42 87 99 78 24 36 15", "43 52 61 79 88 97 16 25 34", "62 41 53 98 77 89 35 14 26", "27 39 18 54 66 45 81 93 72", "19 28 37 46 55 64 73 82 91",
    "38 17 29 65 44 56 92 71 83", "84 96 75 21 33 12 57 69 48", "76 85 94 13 22 31 49 58 67", "95 74 86 32 11 23 68 47 59")])     # J.-L. Kim et al., arXiv:1812.02202, page 3


@picture("carres-latins")
def flowers():
    """The square of Choi Seok-jeong: in each box the first figure gives the number of petals, the second the colour."""
    c = sheet(1080, 1080, 9.2); t = np.arange(1440) * 2 * pi / 1440
    for (i, j), petals in np.ndenumerate(CHOI[..., 0]):
        for m in np.linspace(.1, 1, 16):
            r = .465 * m * (.6 + .4 * np.cos(petals * t))
            c.threads(flat((j - 4 + r * np.sin(t), 4 - i + r * np.cos(t))), glow(.36 + .62 * (CHOI[i, j, 1] - 1) / 8, "orchidee") * (.12 + .42 * m * m), .8, True)
    return c.picture(1.4)


# ---------------------------------------------------------------- fuzzy clusters
def clusters(x, c, tries=2000):
    """Fuzzy c-means of degree 2 (Dunn): centres and shares, computed in turn until nothing moves."""
    for _ in range(tries):
        d = np.sum((x[:, None] - c[None]) ** 2, -1) + 1e-300; u = 1 / d; u /= u.sum(1, keepdims=True); w = u * u
        new = (w.T @ x) / w.sum(0)[:, None]; e = np.abs(new - c).max(); c = new
        if e < 1e-13:
            break
    return c, u


def cloud_of_points(seed=8, each=420):
    """Five round clouds of `each` points, normal, none beyond 2.4 standard deviations: the whole of them fits in the frame."""
    rng = np.random.default_rng(seed); groups = ((-1.75, .72, .46), (-.05, 1.02, .40), (1.72, .62, .50), (-.95, -.86, .46), (.95, -.80, .50))
    near = lambda z: z[np.hypot(*z.T) < 2.4][:each]; x = np.concatenate([np.array(g[:2]) + g[2] * near(rng.normal(size=(2 * each, 2))) for g in groups])
    return x, clusters(x, np.array([g[:2] for g in groups]))


@picture("amas-flous")
def fuzzy():
    """Points shared between five groups: a thread from each point to each centre, as bright as the square of its share."""
    x, (c5, u) = cloud_of_points(); rgb = glow(np.linspace(.40, .92, 5), "aurore")[np.argsort(np.argsort(c5[:, 0]))]; c = sheet(1080, 760, 5.9); mixed = u @ rgb
    for j in range(5):
        w = .45 * u[:, j:j + 1] ** 2; arms(c, flat(np.broadcast_to(c5[j], x.shape).T), flat(x.T), rgb[j] * w, mixed * w, .7)
    dots(c, x[:, 0] + 1j * x[:, 1], mixed * 1.6, 1.7)
    return c.picture(1.5, .16)


# ---------------------------------------------------------------- matter waves and light
def moshinsky(x, t):
    """Density behind a shutter opened at t = 0, in units where the atoms go one unit of length in one of time, and m / (pi hbar) = 1."""
    s, c = special.fresnel((t - x) / np.sqrt(np.maximum(t, 1e-12)))
    return ((c + .5) ** 2 + (s + .5) ** 2) / 2


@picture("diffraction-dans-le-temps")
def shutter():
    """A shutter opened at once: the density of the atoms, position across, time downwards. Mean of 3 x 3 values a pixel."""
    w, h = 1080 * style.SCALE, 900 * style.SCALE; x = -13 + 20 * (np.arange(3 * w) + .5) / (3 * w); d = np.empty((h, w))
    for j in range(h):
        d[j] = moshinsky(x, 20 / w * (j + (np.arange(3) + .5)[:, None] / 3)).mean(0).reshape(w, 3).mean(1)
    return style.shade((d / 1.3704) ** 3, "orchidee")


def glass(m=1024, grain=17., strength=.09, seed=5):
    """n^2 / 2 of a medium whose index is 1 + strength x a smooth random field of correlation exp(-r^2 / (2 grain^2)): coefficients of a cubic spline."""
    k = np.fft.fftfreq(m) * 2 * pi; g = np.random.default_rng(seed).normal(size=(m, m))
    g = np.fft.ifft2(np.fft.fft2(g) * np.exp(-(k[:, None] ** 2 + k ** 2) * grain ** 2 / 4)).real; g = (g - g.mean()) / g.std()
    return ndimage.spline_filter((1 + strength * g) ** 2 / 2, order=3, mode="grid-wrap", output=np.float64)


def branches(count, step=.7, reach=490., g=None):
    """Light left by `count` rays from one point, and the error of the invariant |r'| = n."""
    ns = int(round(reach / step)); w = 1080 * style.SCALE; r = np.arange(ns) * step / reach; g = glass() if g is None else g; light = np.zeros((w, w, 3), np.float32)
    angle = (np.arange(count) + np.random.default_rng(1).random(count)) * 2 * pi / count
    col = style.f32(glow(.98 - .62 * r, "aube") * np.minimum(1, 1.25 * r + .003)[:, None] * step / .7)
    return light, call("rays", ("l", count), angle, g, g.shape[0], step, ns, w / 1010, w, col, light)


@picture("lumiere-ramifiee")
def branched_light(count=400_000):
    """Rays from one point through a medium whose index wavers by 9 %: they gather into branches that divide."""
    light, _ = branches(count * style.SCALE ** 2)
    return style.film_response(style.bloom(light * 2800 / count, .10, 8 * style.SCALE), 1.)


# ---------------------------------------------------------------- shortest paths, a top, a growth
ELLIPSOID = np.array([1., .84, .69])


def star(count=720, steps=1500, length=3.4, start=(1.05, .75)):
    """Geodesics of the ellipsoid from one point: positions, velocities, index of the first conjugate point of each, step."""
    a, (th, ph) = ELLIPSOID, start; o = a * [math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th)]; n = o / a ** 2; n /= np.linalg.norm(n)
    e = np.cross(n, [0, 0, 1.]); e /= np.linalg.norm(e); f = np.arange(count)[:, None] * 2 * pi / count; h = length / steps
    y = np.stack([np.broadcast_to(o, (count, 3)), np.cos(f) * e + np.sin(f) * np.cross(n, e)]); path = [y]
    turn = lambda y: np.stack([y[1], -(np.sum(y[1] ** 2 / a ** 2, 1) / np.sum(y[0] ** 2 / a ** 4, 1))[:, None] * y[0] / a ** 2])
    for _ in range(steps):
        y = rk4(turn, y, h); path.append(y)
    x, v = np.moveaxis(np.array(path), 0, 2); away = np.sum((np.roll(x, -1, 0) - np.roll(x, 1, 0)) * np.cross(x / a ** 2, v), -1)     # distance to the neighbours, signed
    past = away * np.sign(away[:, 20:21]) < 0; past[:, :21] = False; assert past.any(1).all()
    return x, v, past.argmax(1), h


@picture("etoile-de-jacobi")
def jacobi():
    """The straightest paths from a point of an ellipsoid, seen from the other side, each stopped where it touches its neighbour."""
    x, _, end, h = star(); steps = np.arange(x.shape[1]); d = -x[0, 0] / np.linalg.norm(x[0, 0]); up = np.cross(d, np.cross([0, 0, 1.], d)); r = .12
    c = style.Canvas(style.camera(d * 4.6, (0, 0, 0), 24.5, 1080, 900, up=math.cos(r) * up + math.sin(r) * np.cross(up, d), shift=(0, .018)))
    colour = glow(.22 + .74 * np.minimum(1, steps * h / 3.1), "aurore") * (steps <= end[:, None])[..., None]
    c.threads(x[:, ::3], colour[:, ::3] * .3, .8, near=3.6, far=5.4, least=.10); c.threads(x[np.arange(len(x)), end], glow(1, "aurore") * .8, 1.6, True)
    return c.picture(1.5)


TOP = np.array([.1, .1, 4.]), np.array([.5, 0, math.sqrt(.75)])     # rotation and upward vertical at the start, in the axes of the body


def top(length=300., rate=60):
    """Kovalevskaya's top: rows of y = rotation, then the three axes of the body seen from the ground; moments 2, 2, 1, weight 1 on the first axis."""
    w, z = TOP; a = np.cross(z, [0, 1., 0]); a /= np.linalg.norm(a); y = np.vstack([w, np.stack([a, np.cross(z, a), z], 1)]); i = np.array([2., 2., 1.]); path = []
    def turn(y):
        w, m = y[0], y[1:]; g = m[:, 2]
        return np.vstack([(np.array([0, g[2], -g[1]]) - np.cross(w, i * w)) / i, np.cross(w @ m, m)])
    for _ in range(int(length * rate)):
        path.append(y); y = rk4(turn, y, 1 / rate)
    return np.array(path)


@picture("toupie-de-kovalevskaia")
def kovalevskaya():
    """The way of the centre of gravity of the top on its sphere, dark at the start, light at the end."""
    x = top()[:, 1]; c = style.Canvas(style.camera((3.2, -5, 2.6), (0, 0, .02), 18.6, 1080, 1080))
    c.threads(x, glow(np.linspace(.3, .98, len(x)), "glace") * .55, .85, near=5.3, far=7.3, least=.25)
    return c.picture(1.5)


def growth(n, seed=3):
    """Boxes (i, j), each ready a random time after its two neighbours below: time of each, and whether (i - 1, j) came last."""
    wait = np.random.default_rng(seed).exponential(size=(n, n)); g = np.zeros((n + 1, n + 1)); first = np.zeros((n, n), bool)
    for d in range(2 * n - 1):
        i = np.arange(max(0, d - n + 1), min(n, d + 1)); j = d - i; a, b = g[i, j + 1], g[i + 1, j]
        first[i, j] = a > b; g[i + 1, j + 1] = np.maximum(a, b) + wait[i, j]
    first[0] = False; first[:, 0] = True
    return g[1:, 1:], first


@picture("arbre-du-hasard")
def random_tree(n=800, least=6):
    """Random growth from a corner: each box that carries at least 6 of them is joined to the one it waited for; thick when it carries many."""
    g, first = growth(n); i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij"); seen = i + j < n; load = seen.astype(float)
    back = lambda i, j: (np.where(first[i, j], i - 1, i), np.where(first[i, j], j, j - 1))
    for d in range(n - 1, 0, -1):
        k = np.arange(d + 1); np.add.at(load, back(k, d - k), load[k, d - k])
    seen &= load >= least; i, j = i[seen][1:], j[seen][1:]; place = lambda i, j: flat(((j - i) * 1.25 / n, (i + j) / n)); load = load[i, j]
    c = sheet(1080, 860, 1.215, (0, .472)); width = .26 * load ** .23; colour = glow(.95 - .58 * g[i, j] / g[i, j].max(), "feu") * np.minimum(1, .13 * load ** .30)[:, None]
    c.threads(np.stack([place(*back(i, j)), place(i, j)], 1), np.repeat(colour[:, None], 2, 1), np.stack([width, width], 1))
    return c.picture(1.6)


# ---------------------------------------------------------------- checks
@check("serie-de-fourier-sur-un-cercle")
def _():
    t = np.arange(4000) * 2 * pi / 4000; f = .3 + np.cos(t) - .5 * np.sin(3 * t) + .2 * np.cos(9 * t); c = [np.mean(f * np.exp(-1j * n * t)) for n in range(-9, 10)]
    yield "a function rebuilt from its coefficients of rank -9 to 9", np.abs(sum(a * np.exp(1j * n * t) for a, n in zip(c, range(-9, 10))) - f).max(), 1e-12


@check("epicycles")
def _():
    t = np.linspace(0, 6, 500)
    yield "a sixth of a turn later, the same curve turned by a sixth", np.abs(wheels(t + pi / 3)[-1] - np.exp(1j * pi / 3) * wheels(t)[-1]).max(), 1e-12


@check("signal-enroule")
def _():
    t = np.arange(8000) / 1000
    yield "centre of gravity at 3 turns a second, less 1/4", abs(wind(3, t).mean() - .25), 1e-12
    t = np.linspace(0, 8, 9001)[:-1]; turn = lambda f: np.exp(-1j * pi * f * 8) * np.sinc(f * 8); d = np.array([-.62, -.37, -.18, -.07, .07, .18, .37, .62]); g = np.array([wind(3 + e, t).mean() for e in d])
    yield "the eight others, as drawn, against the exact integral", np.abs(g - turn(3 + d) / 2 - (turn(d) + turn(6 + d)) / 4).max(), 2e-4
    yield "how many of them are as far from the centre as the middle one", np.sum(abs(g) >= .25), 0


@check("naissance-d-un-laser")
def _():
    r = np.linspace(1e-3, 5, 5000); p = at_rest([-6., 3., 14.], r); a = np.array([[-6.], [3.], [14.]]); flux = (a - r * r) * r * p - np.gradient(p, r, axis=1, edge_order=2)
    yield "flux of probability at rest, on the largest drift", np.abs(flux).max() / np.abs((a - r * r) * r * p).max(), 1e-4
    def switch(n):
        r, q = switched(-6., 14., [0, .05 - 1e-5, .05, .05 + 1e-5, 3.], n=n); h = r[1] - r[0]; m = lambda f, k: 2 * pi * np.sum(f * q[k] * r) * h
        return r, q, max(abs(m(1, k) - 1) for k in range(5)), (m(r * r, 3) - m(r * r, 1)) / 2e-5 / (2 * m((14 - r * r) * r * r, 2) + 4) - 1
    r, q, lost, e = switch(600); wide = switch(300)[3]
    yield "total probability, less 1", lost, 1e-5
    yield "after a long time, the state at rest", np.abs(q[4] - at_rest([14.], r)[0]).max() / q[4].max(), 1e-9
    yield "d<|E|^2>/dt against 2 <(a - |E|^2) |E|^2> + 4", e, 2e-3
    yield "the same on rings twice as wide: how many times farther, less 4", wide / e - 4, .1


@check("couple-de-tusi")
def _():
    a = np.linspace(0, 6, 400); s = np.linspace(0, 1, 11)[:, None]; z = .5 * np.exp(1j * a) + (s - .5) * np.exp(-1j * a)
    yield "a point of the diameter, against its ellipse", np.abs(z - (s * np.cos(a) + 1j * (1 - s) * np.sin(a))).max(), 1e-12
    t = np.linspace(0, 1.5, 300); yield "the ellipses touch the astroid", np.abs((np.cos(t) ** 2 * np.cos(t)) ** (2 / 3) + (np.sin(t) ** 2 * np.sin(t)) ** (2 / 3) - 1).max(), 1e-12


@check("collier-de-six-spheres")
def _():
    ring, core, (o, big) = hexlet(); gap = lambda a, b: abs(np.linalg.norm(a[0] - b[0]) - a[1] - b[1])
    yield "distance left between neighbours", max([gap(ring[k], ring[k - 1]) for k in range(6)] + [gap(b, q) for b in ring for q in core] + [gap(*core)]), 1e-12
    yield "distance left to the great sphere", max(abs(np.linalg.norm(q - o) + r - big) for q, r in ring + core), 1e-12
    s = [1 / ring[k][1] + 1 / ring[k + 3][1] for k in range(3)]; yield "1/r of two opposite spheres: the same sum", max(s) - min(s), 1e-12
    print("    radii on the great one:", [round(r / big, 3) for _, r in ring + core])


@check("carres-latins")
def _():
    n = set(range(1, 10)); k = CHOI; lines = [s for m in (k[..., 0], k[..., 1]) for s in (*m, *m.T)]
    yield "rows and columns that miss a figure", sum(set(map(int, s)) != n for s in lines), 0
    yield "pairs missing among the 81", 81 - len({tuple(map(int, p)) for p in k.reshape(-1, 2)}), 0
    m = 9 * (k[..., 0] - 1) + k[..., 1]; yield "magic square 9 (a - 1) + b: sums that are not 369", sum(int(s) != 369 for s in (*m.sum(0), *m.sum(1), np.trace(m), np.trace(m[::-1]))), 0


@check("amas-flous")
def _():
    x, (c, u) = cloud_of_points(); cost = lambda c: np.sum(1 / np.sum(1 / np.sum((x[:, None] - c[None]) ** 2, -1), 1))
    yield "shares of a point, sum less 1", np.abs(u.sum(1) - 1).max(), 1e-12
    e = 1e-4; yield "the cost falls when a centre moves: how many times out of 20", sum(cost(c + e * d) < cost(c) for k in range(5) for d in [np.eye(5)[k][:, None] * v for v in ([1, 0], [-1, 0], [0, 1], [0, -1])]), 0
    print("    largest share of a point: from", u.max(1).min().round(2), "to", u.max(1).max().round(3), "; centres", c.round(2).tolist())


@check("diffraction-dans-le-temps")
def _():
    x = np.linspace(-20, 60, 200001); d = moshinsky(x, 30.)
    yield "largest density, less 1.3704", d.max() - 1.3704, 1e-4
    yield "density where the classical front is, less 1/4", moshinsky(np.array(30.), 30.) - .25, 1e-12
    psi = lambda x, t: np.exp(1j * pi * (x - t / 2)) * (lambda f: (f[1] + .5 + 1j * (f[0] + .5)) * (1 - 1j) / 2)(special.fresnel((t - x) / np.sqrt(t))); h = 1e-3; x = np.linspace(0, 40, 100)
    left = 1j / pi * (psi(x, 30 + h) - psi(x, 30 - h)) / (2 * h); right = -(psi(x + h, 30) - 2 * psi(x, 30) + psi(x - h, 30)) / h ** 2 / (2 * pi ** 2)
    yield "Schroedinger: i psi_t / pi + psi_xx / (2 pi^2)", np.abs(left - right).max(), 1e-4


@check("lumiere-ramifiee")
def _():
    g = glass(); a, e = branches(20000, g=g); b, _ = branches(20000, .35, g=g)
    yield "|r'| / n at the end of the rays, less 1", e, 2e-4
    s = lambda q: ndimage.gaussian_filter(q.sum(-1), 6); yield "steps twice as short: light, relative", np.abs(s(a) - s(b)).max() / s(b).max(), .01


@check("etoile-de-jacobi")
def _():
    x, v, end, h = star(); a = ELLIPSOID; j = np.sum(x ** 2 / a ** 4, -1) * np.sum(v ** 2 / a ** 2, -1)
    yield "left the ellipsoid by", np.abs(np.sum(x ** 2 / a ** 2, -1) - 1).max(), 1e-7
    yield "Joachimsthal's invariant, relative", np.abs(j / j[:, :1] - 1).max(), 1e-7
    s = end.astype(float); s = ndimage.gaussian_filter1d(s, 6, mode="wrap"); up = s > np.roll(s, 1); yield "extremes of the length, the cusps, less 4", np.sum(up != np.roll(up, 1)) - 4, 0
    near, now, k = np.zeros(len(x)), np.full(len(x), h), 1 / (np.prod(a) * np.sum(x ** 2 / a ** 4, -1)) ** 2; zero = np.zeros(len(x))     # J'' = -K J, K the curvature: J is the gap between two neighbours
    for i in range(1, x.shape[1] - 1):
        near, now = now, 2 * now - near - h * h * k[:, i] * now; zero[(zero == 0) & (now < 0)] = i + 1
    yield "length to the star, against the zero of Jacobi's equation, in steps", np.abs(zero - end).max(), 2
    print(f"    lengths to the star: {end.min() * h:.2f} to {end.max() * h:.2f}")


@check("toupie-de-kovalevskaia")
def _():
    y = top(); w, g = y[:, 0], y[:, 1:, 2]; k = (w[:, 0] + 1j * w[:, 1]) ** 2 - g[:, 0] - 1j * g[:, 1]
    for what, q in (("energy", w[:, 0] ** 2 + w[:, 1] ** 2 + w[:, 2] ** 2 / 2 + g[:, 0]), ("vertical angular momentum", 2 * w[:, 0] * g[:, 0] + 2 * w[:, 1] * g[:, 1] + w[:, 2] * g[:, 2]), ("Kovalevskaya's integral", np.abs(k) ** 2), ("length of the vertical", np.sum(g * g, 1))):
        yield what + ", drift", np.ptp(q), 1e-3
    yield "distance to the path found with steps twice as short", np.linalg.norm(top(rate=120)[::2, 1] - y[:, 1], axis=1).max(), .02


@check("arbre-du-hasard")
def _():
    m = [growth(800, s)[0][-1, -1] for s in range(12)]
    yield "time of the box (n, n), mean of 12: 4 n - 1.77 (16 n)^(1/3), relative", np.mean(m) / (3200 - 1.77 * 12800 ** (1 / 3)) - 1, .002
    for n, many in ((50, 1500), (400, 300)):
        yield f"spread of that time over {many} draws, n = {n}, on 0.902 (16 n)^(1/3), less 1", np.std([growth(n, s)[0][-1, -1] for s in range(many)]) / (.902 * (16 * n) ** (1 / 3)) - 1, .1


# ---------------------------------------------------------------- run
def main():
    args = sys.argv[1:]; folder = style.OUT
    if "--list" in args:
        return print("\n".join(PICTURES))
    if "--check" in args:
        args.remove("--check"); bad = 0
        for name in args or CHECKS:
            for what, value, limit in CHECKS[name]():
                bad += abs(value) > limit; print(f"{'BAD' if abs(value) > limit else 'ok '} {name}: {what} = {value:.3g} (limit {limit:g})", flush=True)
        sys.exit(bool(bad))
    if "--large" in args:
        args.remove("--large")
        for name in args or PICTURES:
            print(f"grand/{name}: {style.large(name, PICTURES[name])}", flush=True)
        return
    if "--out" in args:
        i = args.index("--out"); folder = Path(args[i + 1]); del args[i:i + 2]; folder.mkdir(parents=True, exist_ok=True)
    for name in args or PICTURES:
        t = time.time(); print(f"{name}: {style.save(name, PICTURES[name](), 170_000, folder)}, {time.time() - t:.0f} s, {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
