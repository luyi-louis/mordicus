#!/usr/bin/env python3
"""Compute the pictures of waves, lasers and motion of the picture of the day: Images/<id>.webp.

Usage:  python3 -B outils/images/dynamique.py [--out DIR] [id ...]     compute (every picture by default)
        python3 -B outils/images/dynamique.py --large [id ...]         the double size, Images/grand/, for the pictures in LARGE
        python3 -B outils/images/dynamique.py --check [id ...]         convergence and invariants, nothing written
        python3 -B outils/images/dynamique.py --list

Needs numpy, scipy, Pillow and a C compiler named cc: the loops that numpy cannot vectorise are C text, next to the picture
they serve, compiled once a run into a temporary folder.
Every picture is computed from its equation; the captions are in Images/dynamique.json.
Colour: light on pure black (style.py); lightness carries the information, in gradients monotone in lightness."""
# SPDX-License-Identifier: Apache-2.0
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
import ctypes, math, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np
from scipy import fft as sfft, linalg, ndimage, special
import style

ROOT = Path(__file__).resolve().parent.parent.parent
OUT = ROOT / "Images"
PICTURES, CHECKS = {}, {}
LARGE = ("chat-de-schrodinger", "trois-corps-en-huit")     # drawn with style.Canvas: the double size is computed too
W, H = 1080, 720
CORES = 2


def picture(name):
    return lambda f: PICTURES.setdefault(name, f)


def check(name):
    """The function yields (what, value, limit): the check holds when |value| <= limit."""
    return lambda f: CHECKS.setdefault(name, f)


# ---------------------------------------------------------------- C kernels
_C = [r"""
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#define PI 3.14159265358979323846
#define L 16                                              /* lanes integrated together */
"""]
_LIB = None


def kernel(text):
    _C.append(text)


def call(name, *args):
    """Call a C function: arrays by address, float as double, int as int; ('l', n) is a long."""
    global _LIB
    if _LIB is None:
        with tempfile.TemporaryDirectory(prefix="mordicus-images-") as d:
            src, so = Path(d) / "k.c", Path(d) / "k.so"
            src.write_text("\n".join(_C))
            subprocess.run(["cc", "-O3", "-march=native", "-mprefer-vector-width=512", "-ffast-math", "-fno-finite-math-only", "-fopenmp", "-shared", "-fPIC",
                            "-o", str(so), str(src), "-lm"], check=True)
            _LIB = ctypes.CDLL(str(so))
            _LIB.buoyant.restype = ctypes.c_double
    conv = []
    for a in args:
        if isinstance(a, np.ndarray):
            assert a.flags.c_contiguous
            conv.append(a.ctypes.data_as(ctypes.c_void_p))
        elif isinstance(a, tuple):
            conv.append(ctypes.c_long(a[1]))
        elif isinstance(a, (float, np.floating)):
            conv.append(ctypes.c_double(a))
        else:
            conv.append(ctypes.c_int(int(a)))
    return getattr(_LIB, name)(*conv)


# ---------------------------------------------------------------- colour
CUSTOM = {   # monotone in lightness, but the last one, cyclic
    "froid": "#000000 #0d2745 #15497c #3079b8 #74b0dd #d5eaf8",
    "chaud": "#000000 #391a10 #7d3510 #c4661a #eda84a #fdeccb",
    "phase": "#24508f #6fa9dc #f4ecd8 #f0a24c #a43c22 #4a2a52 #24508f",
}


def colour(t, name):
    """Map t in [0, 1] to sRGB floats, with linear interpolation between the entries of a map of CUSTOM."""
    return style.shade(t, CUSTOM[name])


def wheel(z, top=None, power=.6):
    """A complex field: lightness gives its modulus, dark at zero, and a cyclic map its phase."""
    a = np.abs(z)
    a = np.clip(a / (a.max() if top is None else top), 0, 1) ** power
    return colour(np.angle(z) / (2 * np.pi) % 1, "phase") * a[..., None].astype(np.float32)


def shrink(a, k):
    """Mean over k x k blocks."""
    h, w = a.shape[0] // k * k, a.shape[1] // k * k
    a = a[:h, :w]
    return a.reshape(h // k, k, w // k, k, *a.shape[2:]).mean(axis=(1, 3))


def halve(rgb):
    """Mean over 2 x 2 pixels, in linear light: thin curves keep their brightness."""
    return style.srgb(shrink(style.linear(rgb), 2))


def enlarge(a, w, h):
    """Bicubic enlargement of a smooth field sampled at pixel centres."""
    y = (np.arange(h) + .5) * a.shape[0] / h - .5; x = (np.arange(w) + .5) * a.shape[1] / w - .5
    return ndimage.map_coordinates(a, np.meshgrid(y, x, indexing="ij"), order=3, mode="nearest").astype(np.float32)


# ---------------------------------------------------------------- the hydrogen atom, in atomic units

def radial(n, l, r):
    """R_nl(r), normalised to the integral of R^2 r^2, positive near the nucleus."""
    x = 2 * np.asarray(r, float) / n
    log = .5 * (3 * np.log(2 / n) + special.gammaln(n - l) - np.log(2 * n) - special.gammaln(n + l + 1))
    with np.errstate(divide="ignore"):
        return np.exp(log - x / 2 + l * np.log(x)) * special.eval_genlaguerre(n - l - 1, 2 * l + 1, x) if l else \
            np.exp(log - x / 2) * special.eval_genlaguerre(n - 1, 1, x)


def equator(l, m):
    """Y_lm at theta = pi/2, without exp(i m phi)."""
    if (l + m) % 2:
        return 0.0
    k = abs(m)
    # P_l^m(0) = (-1)^((l+m)/2) (l+m-1)!! / (l-m)!!, with the Condon-Shortley phase in it.
    up, down = l + k - 1, l - k
    log2 = lambda j: special.gammaln(j + 1) - special.gammaln(j // 2 + 1) - (j // 2) * np.log(2) if j % 2 else \
        special.gammaln(j / 2 + 1) + j / 2 * np.log(2)                                         # log of j!!
    size = np.exp((log2(up) if up > 0 else 0) - (log2(down) if down > 0 else 0)
                  + .5 * (np.log((2 * l + 1) / (4 * np.pi)) + special.gammaln(l - k + 1) - special.gammaln(l + k + 1)))
    return (-1) ** ((l + k) // 2) * size * ((-1) ** k if m < 0 else 1)


def polar_picture(f, orders, step, X, Y):
    """Sum of f[m](r) exp(i m phi) at the points X, Y; f is sampled every `step` from r = 0."""
    r, phi = np.hypot(X, Y), np.arctan2(Y, X)
    out = np.zeros(X.shape, complex)
    for g, m in zip(f, orders):
        if np.abs(g).max() < 1e-12:
            continue
        out += ndimage.map_coordinates(np.asarray(g, float), [r / step], order=3, mode="constant") * np.exp(1j * m * phi)
    return out


def plane(w, h, width, cx=0., cy=0.):
    """Coordinates of the pixel centres, y upwards."""
    d = width / w
    return np.meshgrid(cx + (np.arange(w) + .5 - w / 2) * d, cy + (h / 2 - np.arange(h) - .5) * d)


def ellipse_state(n, e):
    """The stationary state of level n that follows a Kepler ellipse of eccentricity e: in the states |l m> even across the plane, the
    eigenvector of cos(a) Lz + sin(a) Ax with the largest eigenvalue, n - 1; sin a = e, A the scaled Runge-Lenz vector."""
    index = {(l, m): i for i, (l, m) in enumerate((l, m) for l in range(n) for m in range(-l, l + 1) if (l + m) % 2 == 0)}
    M = np.zeros((len(index), len(index)))
    a = math.asin(e)
    for (l, m), i in index.items():
        M[i, i] = m * math.cos(a)
        if l + 1 < n:
            c = math.sqrt((n * n - (l + 1) ** 2) / ((2 * l + 1) * (2 * l + 3)))
            for s in (1, -1):
                j = index[l + 1, m + s]
                # <l+1 m+s| Ax |l m>: matrix element of x/r between spherical harmonics, times the radial factor.
                M[i, j] = M[j, i] = s * c * .5 * math.sqrt((l + s * m + 1) * (l + s * m + 2)) * math.sin(a)
    val, vec = linalg.eigh(M, subset_by_index=[len(index) - 1, len(index) - 1])
    return index, vec[:, 0], val[0]


def kepler_wave(n=34, e=.6, step=.25):
    index, c, val = ellipse_state(n, e)
    r = np.arange(0, 2.6 * n * n, step)
    f = np.zeros((2 * n - 1, len(r)))
    for (l, m), i in index.items():
        if abs(c[i]) > 1e-10:
            f[m + n - 1] += c[i] * equator(l, m) * radial(n, l, r)
    return f, np.arange(1 - n, n), val


@picture("ellipse-de-kepler-quantique")
def quantum_ellipse():
    n, e = 34, .6
    f, m, _ = kepler_wave(n, e)
    X, Y = plane(W, 940, 3.6 * n * n, cx=e * n * n)
    z = polar_picture(f, m, .25, X, Y)
    return wheel(z, np.abs(z).max() * .75, .7)


ROSE = [(18, 7, 7), (18, 14, -14)]                         # same level, so the superposition stands still


def rose_wave(X, Y, step=.25):
    """The two states of ROSE, each of integral 1 in the plane of the picture."""
    r = np.arange(0, 1.05 * np.hypot(X, Y).max(), step)
    f = [equator(l, m) * radial(n, l, r) for n, l, m in ROSE]
    f = [g / np.sqrt((g ** 2 * r).sum() * step) for g in f]
    return polar_picture(f, [m for _, _, m in ROSE], step, X, Y)


@picture("rosace-de-l-hydrogene")
def rose():
    """The real part of the wave at one instant: rose where positive, lilac where negative, black at zero."""
    X, Y = plane(W * style.SCALE, 1000 * style.SCALE, 1420.)
    z = -rose_wave(X, Y) * np.sqrt(np.hypot(X, Y))                             # the sign of the whole wave is free: the pale petals are rose
    f = z.real / (.8 * np.abs(z).max())
    return style.signed(np.sign(f) * np.abs(f) ** .85, "rose-lilas")


def parabolic(n1, n2, m, xi, eta):
    """Stark state, field along z, without its factor exp(i m phi) / sqrt(pi) n^2."""
    n = n1 + n2 + abs(m) + 1
    return np.exp(-(xi + eta) / (2 * n)) * (xi * eta / n ** 2) ** (abs(m) / 2) * special.eval_genlaguerre(n1, abs(m), xi / n) \
        * special.eval_genlaguerre(n2, abs(m), eta / n)


@picture("etat-de-stark")
def stark_state():
    """The wave across a plane that holds the field: rose where positive, lilac where negative, black at zero."""
    n1, n2, m = 13, 4, 0
    n = n1 + n2 + m + 1
    X, Y = plane(2 * W, 2 * W, 4.8 * n * n, cx=.62 * n * n)
    r = np.hypot(X, Y)
    psi = parabolic(n1, n2, m, r + X, r - X) * np.sqrt(np.abs(Y))
    psi /= np.abs(psi).max()                                                   # no clipping: a gradient up to the brightest point
    return halve(style.signed(np.sign(psi) * np.abs(psi) ** .6, "rose-lilas"))


# ---------------------------------------------------------------- semiconductor laser under optical injection
# E' = K + (n (1 + i a) / 2 - i w) E,  n' = -2 G n - (1 + 2 B n) (|E|^2 - 1); time in units of the relaxation oscillation,
# a: linewidth enhancement factor, K: injected field, w: detuning, B = 0.015 and G = 0.035 (Wieczorek, Krauskopf, Simpson
# and Lenstra, Physics Reports 416, 2005).
INJ_A, INJ_B, INJ_G = 2.0, .015, .035
kernel(r"""
#define INJ(x,y,n,k,w,dx,dy,dn) { REAL g = .5f * n; \
    dx = k + g * (x - a * y) + w * y; dy = g * (y + a * x) - w * x; dn = -2 * G * n - (1 + 2 * B * n) * (x * x + y * y - 1); }
/* tangent flow of the same equations */
#define TAN(x,y,n,w,u,v,m,du,dv,dm) { REAL g = .5f * n; \
    du = g * (u - a * v) + w * v + .5f * m * (x - a * y); dv = g * (v + a * u) - w * u + .5f * m * (y + a * x); \
    dm = -2 * G * m - 2 * B * m * (x * x + y * y - 1) - (1 + 2 * B * n) * 2 * (x * u + y * v); }

#define REAL float
/* For each (k, w): after `skip` steps, over `keep` steps: largest Lyapunov exponent, lowest and highest intensity,
   maxima of the intensity a unit of time, and number of distinct maxima (up to `most`, relative gap `gap`). */
void injection_map(int np_, const double *kk, const double *ww, double a_, double B_, double G_, double dt, int skip, int keep,
                   float *lyap, float *lo, float *hi, float *rate, float *distinct) {
    const float a = a_, B = B_, G = G_;
    #pragma omp parallel for schedule(dynamic, 8)
    for (int b = 0; b < np_; b += L) {
        float x[L], y[L], n[L], u[L], v[L], m[L], K[L], w[L], sum[L], i0[L], i1[L], mn[L], mx[L], cnt[L];
        static const int R = 48; float ring[48][L]; int fill[L];
        for (int q = 0; q < L; q++) {
            int p = b + q < np_ ? b + q : np_ - 1;
            K[q] = kk[p]; w[q] = ww[p]; x[q] = 1.01; y[q] = .02; n[q] = .01; u[q] = 1; v[q] = .3; m[q] = .2;
            sum[q] = i0[q] = i1[q] = mx[q] = cnt[q] = 0; mn[q] = 1e9; fill[q] = 0;
        }
        for (int t = 0; t < skip + keep; t++) {
            #pragma omp simd
            for (int q = 0; q < L; q++) {
                float X = x[q], Y = y[q], N = n[q], U = u[q], V = v[q], M = m[q], k = K[q], o = w[q], h = dt;
                float a1, a2, a3, a4, a5, a6, b1, b2, b3, b4, b5, b6, c1, c2, c3, c4, c5, c6, d1, d2, d3, d4, d5, d6, xx, yy, nn, uu, vv, mm;
                INJ(X, Y, N, k, o, a1, a2, a3) TAN(X, Y, N, o, U, V, M, a4, a5, a6)
                xx = X + .5f * h * a1; yy = Y + .5f * h * a2; nn = N + .5f * h * a3; uu = U + .5f * h * a4; vv = V + .5f * h * a5; mm = M + .5f * h * a6;
                INJ(xx, yy, nn, k, o, b1, b2, b3) TAN(xx, yy, nn, o, uu, vv, mm, b4, b5, b6)
                xx = X + .5f * h * b1; yy = Y + .5f * h * b2; nn = N + .5f * h * b3; uu = U + .5f * h * b4; vv = V + .5f * h * b5; mm = M + .5f * h * b6;
                INJ(xx, yy, nn, k, o, c1, c2, c3) TAN(xx, yy, nn, o, uu, vv, mm, c4, c5, c6)
                xx = X + h * c1; yy = Y + h * c2; nn = N + h * c3; uu = U + h * c4; vv = V + h * c5; mm = M + h * c6;
                INJ(xx, yy, nn, k, o, d1, d2, d3) TAN(xx, yy, nn, o, uu, vv, mm, d4, d5, d6)
                h /= 6;
                x[q] = X + h * (a1 + 2 * b1 + 2 * c1 + d1); y[q] = Y + h * (a2 + 2 * b2 + 2 * c2 + d2); n[q] = N + h * (a3 + 2 * b3 + 2 * c3 + d3);
                u[q] = U + h * (a4 + 2 * b4 + 2 * c4 + d4); v[q] = V + h * (a5 + 2 * b5 + 2 * c5 + d5); m[q] = M + h * (a6 + 2 * b6 + 2 * c6 + d6);
            }
            if (t % 16 == 0) for (int q = 0; q < L; q++) {                       /* stretch, with the size brought back to 1 */
                float r = sqrtf(u[q] * u[q] + v[q] * v[q] + m[q] * m[q]);
                if (t >= skip) sum[q] += logf(r);
                u[q] /= r; v[q] /= r; m[q] /= r;
            }
            if (t < skip) continue;
            float i2[L]; int any = 0;
            #pragma omp simd reduction(|:any)
            for (int q = 0; q < L; q++) {
                i2[q] = x[q] * x[q] + y[q] * y[q];
                mn[q] = i2[q] < mn[q] ? i2[q] : mn[q]; mx[q] = i2[q] > mx[q] ? i2[q] : mx[q];
                any |= (i1[q] > i0[q]) & (i1[q] >= i2[q]) & (t > skip + 2);
            }
            if (any) for (int q = 0; q < L; q++) if (i1[q] > i0[q] && i1[q] >= i2[q]) {
                float c = i0[q] - 2 * i1[q] + i2[q], s = .5 * (i2[q] - i0[q]);
                ring[fill[q]++ % R][q] = i1[q] - (c != 0 ? s * s / (2 * c) : 0); cnt[q]++;
            }
            for (int q = 0; q < L; q++) { i0[q] = i1[q]; i1[q] = i2[q]; }
        }
        for (int q = 0; q < L && b + q < np_; q++) {
            int p = b + q, have = fill[q] < R ? fill[q] : R, d = 0; float seen[48];
            for (int i = 0; i < have; i++) {
                int k = 0;
                while (k < d && fabsf(seen[k] - ring[i][q]) > 2e-3f * (float)(mx[q] + .1)) k++;
                if (k == d) seen[d++] = ring[i][q];
            }
            lyap[p] = sum[q] / (keep * dt); lo[p] = mn[q]; hi[p] = mx[q]; rate[p] = cnt[q] / (keep * dt); distinct[p] = d;
        }
    }
}
#undef REAL
#define REAL double
/* Extrema of the intensity along one line of detuning: `across` long runs a column, counted in two pictures, maxima and minima;
   upwards: square root of the intensity, from y0 to y1. */
void injection_extrema(int w, int h, double k1, double o, double a, double B, double G, double dt, int skip, int keep, double y0, double y1,
                       int across, float *high, float *low) {
    #pragma omp parallel for schedule(static) num_threads(2)
    for (int b = 0; b < w * across; b += L) {
        double x[L], y[L], n[L], K[L], i0[L], i1[L];
        for (int q = 0; q < L; q++) { K[q] = k1 * (b + q + .5) / (w * across); x[q] = 1.01; y[q] = .02; n[q] = .01; i0[q] = i1[q] = 0; }
        for (int t = 0; t < skip + keep; t++) {
            int any = 0; double i2[L];
            #pragma omp simd reduction(|:any)
            for (int q = 0; q < L; q++) {
                double X = x[q], Y = y[q], N = n[q], k = K[q], h_ = dt, a1, a2, a3, b1, b2, b3, c1, c2, c3, d1, d2, d3, xx, yy, nn;
                INJ(X, Y, N, k, o, a1, a2, a3)
                xx = X + .5 * h_ * a1; yy = Y + .5 * h_ * a2; nn = N + .5 * h_ * a3; INJ(xx, yy, nn, k, o, b1, b2, b3)
                xx = X + .5 * h_ * b1; yy = Y + .5 * h_ * b2; nn = N + .5 * h_ * b3; INJ(xx, yy, nn, k, o, c1, c2, c3)
                xx = X + h_ * c1; yy = Y + h_ * c2; nn = N + h_ * c3; INJ(xx, yy, nn, k, o, d1, d2, d3)
                x[q] = X + h_ / 6 * (a1 + 2 * b1 + 2 * c1 + d1); y[q] = Y + h_ / 6 * (a2 + 2 * b2 + 2 * c2 + d2);
                n[q] = N + h_ / 6 * (a3 + 2 * b3 + 2 * c3 + d3);
                i2[q] = x[q] * x[q] + y[q] * y[q];
                any |= (i1[q] - i0[q]) * (i2[q] - i1[q]) <= 0;
            }
            if (any && t > skip) for (int q = 0; q < L && b + q < w * across; q++) if ((i1[q] - i0[q]) * (i2[q] - i1[q]) <= 0) {
                double c = i0[q] - 2 * i1[q] + i2[q], s = .5 * (i2[q] - i0[q]), v = i1[q] - (fabs(c) > 1e-14 ? s * s / (2 * c) : 0);
                int j = floor((y1 - sqrt(fmax(v, 0))) / (y1 - y0) * h);
                if (j >= 0 && j < h) (c > 0 ? low : high)[(long)j * w + (b + q) / across] += 1;
            }
            for (int q = 0; q < L; q++) { i0[q] = i1[q]; i1[q] = i2[q]; }
        }
    }
}
""")


def injection(k, w, dt=.1, skip=500., keep=700., a=INJ_A):
    k, w = np.broadcast_arrays(np.asarray(k, float), np.asarray(w, float))
    out = [np.zeros(k.shape, np.float32) for _ in range(5)]
    call("injection_map", k.size, np.ascontiguousarray(k), np.ascontiguousarray(w), a, INJ_B, INJ_G, dt, int(skip / dt),
         int(keep / dt), *out)
    return out


@picture("laser-injecte-bifurcations")
def injected_bifurcations():
    """Maxima (orange) and minima (blue) of the intensity, column by column: brightness for their number."""
    high, low = np.zeros((2 * H, W), np.float32), np.zeros((2 * H, W), np.float32)
    call("injection_extrema", W, 2 * H, 1.32, 1.2, INJ_A, INJ_B, INJ_G, .05, 20000, 100000, -.09, 3.05, 16, high, low)
    tone = lambda a: np.clip(np.log1p(ndimage.gaussian_filter(a, (1.1, .5)) / 5) / np.log1p(1000 / 5), 0, 1) ** .85
    return shrink(np.repeat(colour(tone(high), "chaud") + colour(tone(low), "froid"), 2, 1), 2)


@picture("laser-injecte-regimes")
def injected_map():
    """A map of the regimes. One run a pixel, then three more where the neighbours differ: edges and chaos."""
    dk, do = 1.33 / W, 4.4 / H
    k, o = np.meshgrid(.03 + (np.arange(W) + .25) * dk, 2.35 - (np.arange(H) + .25) * do)
    rgb = regime_colour(k, o)
    grey = rgb @ np.array([.2126, .7152, .0722], np.float32)
    rough = ndimage.maximum_filter(grey, 3) - ndimage.minimum_filter(grey, 3) > .06
    more = [regime_colour(k[rough] + a * dk, o[rough] - b * do) for a, b in ((.5, 0), (0, .5), (.5, .5))]
    rgb[rough] = (rgb[rough] + sum(more)) / 4
    return rgb


def regime_colour(k, o):
    """Locked: green, darker where the laser comes back faster to its steady state. Free: violet, lighter for a wider swing of the
    intensity, then pink to white for chaos, lighter for a larger Lyapunov exponent."""
    lyap, lo, hi, rate, distinct = injection(k, o)
    still = (np.clip(1 - (hi - lo) / 2e-2, 0, 1) * (lyap < -.003))[..., None]
    beat = style.shade(.54 * np.clip(np.sqrt(hi - lo) / 2.8, 0, 1) ** 1.8 + .035 * np.log2(np.clip(distinct, 1, 8)), "orchidee")
    chaos = style.shade(.62 + .36 * np.clip(lyap / .14, 0, 1) ** .8, "orchidee")
    t = np.clip((lyap - .004) / .008, 0, 1)[..., None]
    locked = style.shade(.88 - .88 * np.clip(-lyap / .44, 0, 1) ** .6, "lagon")
    return (beat * (1 - t) + chaos * t) * (1 - still) + locked * still


# ---------------------------------------------------------------- semiconductor laser with delayed feedback (Lang and Kobayashi)
# E' = (1 + i a) N E + c exp(-i f) E(t - D),  T N' = P - N - (1 + 2 N) |E|^2; time in photon lifetimes.
FEEDBACK = dict(a=5., c=.012, f=0., D=1000., T=1000., P=.05)
kernel(r"""
/* Runge-Kutta 4; the delayed field at half steps by cubic interpolation. Counts the points (phase gained in one trip, N). */
void feedback(double a, double c, double f, double D, double T, double P, double dt, long skip, long keep, int w, int h,
              double x0, double x1, double y0, double y1, float *out, long every, long rows, double *trace) {
    int m = (int)(D / dt + .5); long row = 0;
    double *hx = malloc(8 * (m + 4)), *hy = malloc(8 * (m + 4)), *hp = malloc(8 * (m + 4));       /* ring of the past */
    int M = m + 4;
    for (int i = 0; i < M; i++) { hx[i] = .1 + 1e-3 * sin(i * .01); hy[i] = 0; hp[i] = 0; }
    double x = .1, y = 0, n = 0, ph = 0, cr = c * cos(f), ci = -c * sin(f);
    #define AT(b, k) b[(((k) % M) + M) % M]
    #define LK(x, y, n, u, v, dx, dy, dn) dx = n * (x - a * y) + cr * u - ci * v; dy = n * (y + a * x) + cr * v + ci * u; \
        dn = (P - n - (1 + 2 * n) * (x * x + y * y)) / T;
    for (long t = 0; t < skip + keep; t++) {
        /* time t is stored in slot t; the past t-m, t-m+1/2, t-m+1 */
        AT(hx, t) = x; AT(hy, t) = y; AT(hp, t) = ph;
        double u0 = AT(hx, t - m), v0 = AT(hy, t - m), u2 = AT(hx, t - m + 1), v2 = AT(hy, t - m + 1);
        double u1 = (9 * (u0 + u2) - AT(hx, t - m - 1) - AT(hx, t - m + 2)) / 16, v1 = (9 * (v0 + v2) - AT(hy, t - m - 1) - AT(hy, t - m + 2)) / 16;
        double a1, a2, a3, b1, b2, b3, c1, c2, c3, d1, d2, d3, h_ = dt;
        LK(x, y, n, u0, v0, a1, a2, a3)
        { double X = x + .5 * h_ * a1, Y = y + .5 * h_ * a2, N = n + .5 * h_ * a3; LK(X, Y, N, u1, v1, b1, b2, b3) }
        { double X = x + .5 * h_ * b1, Y = y + .5 * h_ * b2, N = n + .5 * h_ * b3; LK(X, Y, N, u1, v1, c1, c2, c3) }
        { double X = x + h_ * c1, Y = y + h_ * c2, N = n + h_ * c3; LK(X, Y, N, u2, v2, d1, d2, d3) }
        double ox = x, oy = y;
        x += h_ / 6 * (a1 + 2 * b1 + 2 * c1 + d1); y += h_ / 6 * (a2 + 2 * b2 + 2 * c2 + d2); n += h_ / 6 * (a3 + 2 * b3 + 2 * c3 + d3);
        ph += atan2(ox * y - oy * x, ox * x + oy * y);
        if (t < skip) continue;
        double g = ph - AT(hp, t - m + 1);
        int i = floor((g - x0) / (x1 - x0) * w), j = floor((y1 - n) / (y1 - y0) * h);
        if (i >= 0 && i < w && j >= 0 && j < h) out[(long)j * w + i] += 1;
        if (every && (t - skip) % every == 0 && row < rows) { trace[3 * row] = g; trace[3 * row + 1] = n; trace[3 * row++ + 2] = x * x + y * y; }
    }
    free(hx); free(hy); free(hp);
}
""")


def feedback(w, h, box, dt=.5, skip=400_000., keep=8e6, every=0, rows=1, **change):
    q = {**FEEDBACK, **change}
    out, trace = np.zeros((h, w), np.float32), np.zeros((rows, 3))
    call("feedback", *(q[k] for k in ("a", "c", "f", "D", "T", "P")), dt, ("l", int(skip / dt)), ("l", int(keep / dt)), w, h,
         *map(float, box), out, ("l", every), ("l", rows), trace)
    return out, trace


# ---------------------------------------------------------------- the ring cavity of Ikeda
kernel(r"""
void ikeda(double A, double B, double k, double p, long turns, int runs, int w, int h, double x0, double x1, double y0, double y1, uint32_t *out) {
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < runs; r += L) {
        double x[L], y[L];
        for (int q = 0; q < L; q++) { x[q] = .1 + .003 * (r + q); y[q] = .05 * sin(r + q); }
        for (long t = 0; t < turns; t++) {
            #pragma omp simd
            for (int q = 0; q < L; q++) {
                double a = k - p / (1 + x[q] * x[q] + y[q] * y[q]), c = B * cos(a), s = B * sin(a), u = A + c * x[q] - s * y[q];
                y[q] = s * x[q] + c * y[q]; x[q] = u;
            }
            if (t > 200) for (int q = 0; q < L; q++) {
                int i = floor((x[q] - x0) / (x1 - x0) * w), j = floor((y1 - y[q]) / (y1 - y0) * h);
                if (i >= 0 && i < w && j >= 0 && j < h) {
                    #pragma omp atomic
                    out[(long)j * w + i]++;
                }
            }
        }
    }
}
""")


def ikeda_density(w, h, box, points=300_000_000, runs=1024):
    out = np.zeros((h, w), np.uint32)
    call("ikeda", 1., .9, .4, 6., ("l", points // runs), runs, w, h, *map(float, box), out)
    return out


@picture("attracteur-d-ikeda")
def ikeda():
    """Density of the values of the field in the complex plane: copper on black."""
    box = (-.55, 1.92, -2.42, 1.10)                                            # drawn on its side: real part upwards
    n = ikeda_density(2 * 758, 2 * W, box).T[::-1, ::-1]
    t = np.log1p(n / 3.) / np.log1p(np.percentile(n[n > 0], 99.7) / 3.)
    return halve(style.shade(np.minimum(t, 1) ** 2, "cuivre"))


# ---------------------------------------------------------------- light in fibres and rings
kernel(r"""
/* In-place transform of n = 2^p complex numbers, w: the n/2 first roots of unity of the wanted sign. */
static void fft(int n, double *a, const double *w) {
    for (int i = 1, j = 0; i < n; i++) {
        int b = n >> 1;
        for (; j & b; b >>= 1) j ^= b;
        j ^= b;
        if (i < j) for (int c = 0; c < 2; c++) { double t = a[2 * i + c]; a[2 * i + c] = a[2 * j + c]; a[2 * j + c] = t; }
    }
    for (int m = 1; m < n; m <<= 1) for (int s = 0; s < n; s += 2 * m) {
        double *p = a + 2 * s, *q = p + 2 * m; int d = n / (2 * m);
        #pragma omp simd
        for (int k = 0; k < m; k++) {
            double c = w[2 * k * d], e = w[2 * k * d + 1], u = q[2 * k] * c - q[2 * k + 1] * e, v = q[2 * k] * e + q[2 * k + 1] * c;
            q[2 * k] = p[2 * k] - u; q[2 * k + 1] = p[2 * k + 1] - v; p[2 * k] += u; p[2 * k + 1] += v;
        }
    }
}
/* a_z = (loss + i b d2/dx2 + i |a|^2 - i D) a + source, D from d0 to d1 over the run: Strang splitting.
   k: wave numbers; out: |a|^2 in `frames` rows of n. */
void split_step(int n, double *a, const double *k, double b, double loss, double source, double d0, double d1, double h, long steps,
                int frames, float *out) {
    double *f = malloc(16 * n), *g = malloc(16 * n), *u = malloc(16 * n);
    for (int i = 0; i < n; i++) {
        f[2 * i] = cos(2 * PI * i / n); f[2 * i + 1] = -sin(2 * PI * i / n); g[2 * i] = f[2 * i]; g[2 * i + 1] = -f[2 * i + 1];
        double r = exp(loss * h) / n, p = -b * k[i] * k[i] * h; u[2 * i] = r * cos(p); u[2 * i + 1] = r * sin(p);
    }
    int done = 0;
    for (long s = 0; s < steps; s++) {
        if (done < frames && s * (double)frames >= done * (double)steps) {
            for (int i = 0; i < n; i++) out[(long)done * n + i] = a[2 * i] * a[2 * i] + a[2 * i + 1] * a[2 * i + 1];
            done++;
        }
        for (int part = 0; part < 2; part++) {                                 /* half of the local terms on each side */
            double D = d0 + (d1 - d0) * (s + part) / steps;
            for (int i = 0; i < n; i++) {
                double x = a[2 * i], y = a[2 * i + 1];
                if (part) x += .5 * h * source;
                double t = .5 * h * (x * x + y * y - D), c = cos(t), e = sin(t), v = x * c - y * e;
                a[2 * i + 1] = x * e + y * c; a[2 * i] = v + (part ? 0 : .5 * h * source);
            }
            if (part) break;
            fft(n, a, f);
            for (int i = 0; i < n; i++) { double x = a[2 * i], y = a[2 * i + 1]; a[2 * i] = x * u[2 * i] - y * u[2 * i + 1]; a[2 * i + 1] = x * u[2 * i + 1] + y * u[2 * i]; }
            fft(n, a, g);
        }
    }
    free(f); free(g); free(u);
}
""")


def split_step(a, width, dispersion, loss, source, detuning, step, length, frames):
    """Returns |a|^2, one row a frame, and the final field."""
    n = len(a)
    a = np.array(a, np.complex128).view(np.float64).copy()
    out = np.zeros((frames, n), np.float32)
    call("split_step", n, a, 2 * np.pi * np.fft.fftfreq(n, width / n), float(dispersion), float(loss), float(source),
         float(detuning[0]), float(detuning[1]), float(step), ("l", round(length / step)), frames, out)
    return out, a.view(np.complex128)


COMB = dict(drive=10., first=-3., last=13., time_=500., width=56.)


def comb_scan(n=512, dt=2e-3, frames=W, seed=3, start=None, **change):
    """Lugiato-Lefever: E' = -(1 + i D) E + i |E|^2 E + i d2E/dx2 + sqrt(drive), D swept from first to last.
    dt x (largest wave number)^2 must stay under pi: over it, a resonance of the splitting kills the solitons too early."""
    q = {**COMB, **change}
    rng = np.random.default_rng(seed)
    e = 1e-3 * (rng.normal(size=n) + 1j * rng.normal(size=n)) + .3 if start is None else start
    return split_step(e, q["width"], 1., -1., math.sqrt(q["drive"]), (q["first"], q["last"]), dt, q["time_"], frames)


@picture("peigne-de-kerr")
def comb():
    """Intensity round the ring, downwards, while the detuning grows to the right."""
    a = ndimage.gaussian_filter1d(comb_scan(frames=4 * W)[0], 3.6, axis=0).reshape(W, 4, -1).mean(1).T
    return style.shade(enlarge(np.clip((a - .1) / 20, 0, 1) ** .55, W, H), "aurore")


# ---------------------------------------------------------------- Wigner functions; vacuum: exp(-x^2 - p^2) / pi
@picture("chat-de-schrodinger")
def cat(alpha=3.2):
    """Wigner function of two opposite coherent states, seen in relief: a thread for each value of p, rose above zero, lilac below."""
    x0 = math.sqrt(2) * alpha
    x, p = np.meshgrid(np.linspace(-7.6, 7.6, 1400), np.arange(-3.7, 3.7, .045))
    g = np.exp(-(x - x0) ** 2 - p * p) + np.exp(-(x + x0) ** 2 - p * p) + 2 * np.exp(-x * x - p * p) * np.cos(2 * p * x0)
    g /= 2 * (1 + math.exp(-2 * alpha ** 2))
    c = style.Canvas(style.camera((-9, -14, 13), (-.1, 0, .12), 32.5, W, 660, shift=(.022, 0)))
    c.threads(np.stack([x, p, 3.4 * g], -1), style.linear(style.signed(np.sign(g) * np.minimum(1.15 * np.abs(g), 1) ** .8)), .85)
    return c.picture(1.5)


def kerr_state(alpha, fraction, size=90):
    """Coherent state after exp(-i pi fraction n^2), in the basis of photon numbers."""
    n = np.arange(size)
    c = np.exp(-alpha ** 2 / 2 + n * np.log(alpha) - .5 * special.gammaln(n + 1))
    return c * np.exp(-1j * np.pi * (fraction * n * n % 2))


def oscillator(c, x):
    """Wave function in x of a state given by its photon numbers."""
    h0, h1 = np.pi ** -.25 * np.exp(-x * x / 2), np.pi ** -.25 * np.exp(-x * x / 2) * math.sqrt(2) * x
    psi = c[0] * h0 + c[1] * h1
    for n in range(2, len(c)):
        h0, h1 = h1, math.sqrt(2 / n) * x * h1 - math.sqrt((n - 1) / n) * h0
        psi = psi + c[n] * h1
    return psi


def wigner(c, x, p, m=600, reach=9.):
    """W(x, p) = 1/pi int psi*(x + y) psi(x - y) exp(2 i p y) dy, trapezium rule: exact to rounding for these smooth functions."""
    y = np.linspace(-reach, reach, 2 * m + 1)
    a, b = np.meshgrid(x, y, indexing="ij")
    f = np.conj(oscillator(c, a + b)) * oscillator(c, a - b)
    return ((f @ np.exp(2j * np.outer(y, p))).real * (y[1] - y[0]) / np.pi).T


@picture("etoile-de-chats")
def star():
    """Wigner function of a coherent state cut into five by the Kerr effect: rose above zero, lilac below."""
    h, d = 980, 15. / W
    x, p = (np.arange(W) + .5 - W / 2) * d - .35, (h / 2 - np.arange(h) - .5) * d
    c = kerr_state(3.6, 2 / 5)
    g = wigner(c, x, p) * np.pi
    return style.signed(np.sign(g) * np.minimum(np.abs(g) / .5, 1) ** .7, "rose-lilas")


# ---------------------------------------------------------------- two levels, and electrons in a magnetic field
@picture("chevrons-de-rabi")
def rabi():
    """Chance to find the atom in its upper level: detuning across, time downwards."""
    d, t = np.meshgrid(np.linspace(-4.2, 4.2, W), np.linspace(0, 1, H) * 4.25 * 2 * np.pi)
    p = np.sin(np.sqrt(1 + d * d) * t / 2) ** 2 / (1 + d * d)
    return style.shade(p ** .65, "feu")


kernel(r"""
/* Two levels whose spacing is swept to and fro: i f' = -((e + a cos t) sz + d sx) / 2 f, frequency 1. Long-time mean of the chance
   to be in the other level, starting in the first: the Bloch vector is projected on the axis n of the rotation of one period,
   then n is followed over a period. A step: exact rotation about the mean field of the step. */
void swept_levels(int w, int h, double e0, double e1, double a0, double a1, double d, int steps, float *out) {
    double dt = 2 * PI / steps;
    #pragma omp parallel for schedule(dynamic, 4)
    for (int j = 0; j < h; j++) {
        double a = a1 + (a0 - a1) * (j + .5) / h;
        for (int b = 0; b < w; b += L) {
            double e[L], nx[L], ny[L], nz[L], p[L], q[L], r[L], s[L], z[L];
            for (int k = 0; k < L; k++) { e[k] = e0 + (e1 - e0) * (b + k + .5) / w; p[k] = 1; q[k] = r[k] = s[k] = z[k] = 0; }
            for (int pass = 0; pass < 2; pass++) {
                for (int t = 0; t < steps; t++) {
                    double m = a * (sin((t + 1) * dt) - sin(t * dt)) / dt;
                    #pragma omp simd
                    for (int k = 0; k < L; k++) {
                        double u = e[k] + m, g = sqrt(u * u + d * d), c = cos(.5 * g * dt), y = sin(.5 * g * dt) / g, U = y * u, V = y * d;
                        /* exp(i (u sz + d sx) dt / 2) on (p + i q, r + i s) */
                        double P = c * p[k] - U * q[k] - V * s[k], Q = c * q[k] + U * p[k] + V * r[k], R = c * r[k] + U * s[k] - V * q[k], S = c * s[k] - U * r[k] + V * p[k];
                        p[k] = P; q[k] = Q; r[k] = R; s[k] = S; z[k] += P * P + Q * Q - R * R - S * S;
                    }
                }
                if (pass) break;
                for (int k = 0; k < L; k++) {                /* first column of U = cos f - i sin f n.s: (cos f - i sin f nz, -i sin f (nx + i ny)) */
                    nz[k] = -q[k]; nx[k] = -s[k]; ny[k] = r[k];
                    double g = sqrt(nx[k] * nx[k] + ny[k] * ny[k] + nz[k] * nz[k]) + 1e-300, sign = nz[k] < 0 ? -1 : 1;
                    nx[k] *= sign / g; ny[k] *= sign / g; nz[k] *= sign / g;
                    g = sqrt(2 * (1 + nz[k])); p[k] = (1 + nz[k]) / g; q[k] = 0; r[k] = nx[k] / g; s[k] = ny[k] / g; z[k] = 0;
                }
            }
            for (int k = 0; k < L && b + k < w; k++) out[(long)j * w + b + k] = .5 * (1 - nz[k] * z[k] / steps);
        }
    }
}
""")


def swept_levels(w, h, box, d=.8, steps=256):
    out = np.zeros((h, w), np.float32)
    call("swept_levels", w, h, *map(float, box), float(d), steps, out)
    return out


@picture("eventail-de-landau-zener")
def interferometer():
    """Mean chance to be in the other level: mean spacing across, sweep upwards."""
    a = swept_levels(4 * W, H, (-13.5, 13.5, 0, 17.))                            # the blades end thinner than a pixel
    return style.shade((2 * a.reshape(H, W, 4).mean(2)) ** .8, "lagon")


kernel(r"""
/* Number of eigenvalues under each energy, for a chain of n sites: 2 cos(2 pi a j + f) on the diagonal, 1 beside it. */
void harper_count(int cols, const double *alpha, int rows, const double *e, int n, double f, int *out) {
    #pragma omp parallel for schedule(dynamic, 4)
    for (int c = 0; c < cols; c++) for (int r = 0; r < rows; r += L) {
        double q[L], E[L]; int k[L];
        for (int i = 0; i < L; i++) { q[i] = 1e300; k[i] = 0; E[i] = e[r + i < rows ? r + i : rows - 1]; }
        double u = cos(f), v = sin(f), cc = cos(2 * PI * alpha[c]), ss = sin(2 * PI * alpha[c]);
        for (int j = 0; j < n; j++) {
            double d = 2 * u, t = u * cc - v * ss; v = u * ss + v * cc; u = t;
            #pragma omp simd
            for (int i = 0; i < L; i++) { double x = d - E[i] - 1 / q[i]; x = fabs(x) < 1e-200 ? 1e-200 : x; k[i] += x < 0; q[i] = x; }
        }
        for (int i = 0; i < L && r + i < rows; i++) out[(long)c * rows + r + i] = k[i];
    }
}
""")


def gap_numbers(cols, rows, n=4000, most=9, phase=.3):
    """For the pixels of the left half: the integer t of the gap, N = s + t alpha, or 99 in a band; N is counted, not deduced."""
    alpha = (np.arange(cols // 2) + .5) / cols + 1.7e-5
    e = np.linspace(4.15, -4.15, rows + 1)
    k = np.zeros((cols // 2, rows + 1), np.int32)
    call("harper_count", cols // 2, alpha, rows + 1, e, n, phase, k)
    flat = (k[:, :-1] - k[:, 1:]) <= 1
    frac = (k[:, :-1] + k[:, 1:]) / (2 * n)
    label = np.full(frac.shape, 99)
    for t in sorted(range(-most, most + 1), key=abs)[::-1]:
        miss = frac - t * alpha[:, None]
        label[flat & (np.abs(miss - np.round(miss)) < 2.2 / n)] = t
    label[(k[:, :-1] <= 1) | (k[:, 1:] >= n - 1)] = 0
    # the same integer above and below: what is between is a state of the ends of the chain, not a band
    i, known = np.arange(rows), label != 99
    before = np.maximum.accumulate(np.where(known, i, 0), 1)
    after = np.minimum.accumulate(np.where(known, i, rows - 1)[:, ::-1], 1)[:, ::-1]
    a, b = np.take_along_axis(label, before, 1), np.take_along_axis(label, after, 1)
    return np.where(a == b, a, label).T


def to_edge(label):
    """Down each column, distance in pixels to the nearest edge of the gap."""
    n = len(label)
    i, new, last = np.arange(n)[:, None], np.ones(label.shape, bool), np.ones(label.shape, bool)
    new[1:] = last[:-1] = label[1:] != label[:-1]
    start = np.maximum.accumulate(np.where(new, i, 0), 0)
    end = np.minimum.accumulate(np.where(last, i, n)[::-1], 0)[::-1]
    return np.minimum(i - start, end - i) + .5


@picture("papillon-de-hofstadter")
def butterfly():
    """The gaps, rose for a positive integer, lilac for a negative one: brightest at their edges, darker far from every level."""
    rows = 2 * 800
    t = gap_numbers(2 * W, rows)
    t = np.concatenate([t, np.where(t[:, ::-1] == 99, 99, -t[:, ::-1])], 1)
    size = np.abs(t)
    light = (.94 - .05 * (size - 1.)) * (.24 + .76 * np.exp(-to_edge(t) * 8.3 / rows / .22))
    return halve(style.signed(np.where((size == 99) | (size == 0), 0, np.sign(t) * light)))


# ---------------------------------------------------------------- three bodies, and a star in a galaxy
kernel(r"""
static void pull(const double *s, double *d) {
    for (int i = 0; i < 6; i++) { d[i] = s[6 + i]; d[6 + i] = 0; }
    for (int i = 0; i < 3; i++) for (int j = i + 1; j < 3; j++) {
        double x = s[2 * j] - s[2 * i], y = s[2 * j + 1] - s[2 * i + 1], r2 = x * x + y * y, q = 1 / (r2 * sqrt(r2));
        d[6 + 2 * i] += q * x; d[7 + 2 * i] += q * y; d[6 + 2 * j] -= q * x; d[7 + 2 * j] -= q * y;
    }
}
/* Three equal masses, G = m = 1, Runge-Kutta 4; positions and velocities written every `every` steps. */
void three_bodies(double *s, double h, long steps, long every, double *out) {
    double a[12], b[12], c[12], d[12], t[12];
    for (long n = 0; n < steps; n++) {
        if (n % every == 0) { memcpy(out, s, 96); out += 12; }
        pull(s, a); for (int i = 0; i < 12; i++) t[i] = s[i] + .5 * h * a[i];
        pull(t, b); for (int i = 0; i < 12; i++) t[i] = s[i] + .5 * h * b[i];
        pull(t, c); for (int i = 0; i < 12; i++) t[i] = s[i] + h * c[i];
        pull(t, d); for (int i = 0; i < 12; i++) s[i] += h / 6 * (a[i] + 2 * b[i] + 2 * c[i] + d[i]);
    }
}
""")
EIGHT_T = 6.32591398


def three_bodies(steps_a_period, periods, every, push=0.):
    """The figure eight of Chenciner and Montgomery, initial values of Simo; push: added to the velocity of the first body."""
    x, y, u, v = .97000436, -.24308753, -.93240737, -.86473146
    s = np.array([x, y, -x, -y, 0, 0, -u / 2, -v / 2, -u / 2, -v / 2, u, v])
    s[6:8] += push; s[8:12] -= np.tile(push * np.ones(2), 2) / 2
    n = round(steps_a_period * periods)
    out = np.zeros(((n + every - 1) // every, 12))
    call("three_bodies", s, EIGHT_T / steps_a_period, ("l", n), ("l", every), out)
    return out, s


@picture("trois-corps-en-huit")
def eight():
    """Three bodies and their trails on the figure eight; behind, sixty periods of a neighbour of this motion, from violet to pink as time goes."""
    c = style.Canvas(style.camera((0, 0, 5), (0, 0, 0), 0, W, 1040, (0, 1, 0), 2.5))
    body = lambda o, i: np.stack([o[:, 2 * i], o[:, 2 * i + 1], 0 * o[:, 0]], -1)
    o, _ = three_bodies(2000, 60, 10, .002)
    for i in range(3):
        c.threads(body(o, i), style.glow(.16 + .40 * np.linspace(0, 1, len(o)), "aube") * .3, .55)
    o, _ = three_bodies(3000, 1, 1)
    o = np.roll(o, 700, 0)                                                   # any instant: the motion is periodic
    c.threads(body(o, 0), style.glow(.6, "aube") * .8, .9, True)
    h, w = c.light.shape[:2]
    y, x = np.mgrid[:h, :w] + .5
    for i in range(3):
        tail = body(o, i)[-900::6]
        a = np.linspace(0, 1, len(tail))
        c.threads(tail, style.glow(.35 + .65 * a, "aube") * a[:, None] ** 1.2 * 1.6, .8 + 3.4 * a ** 1.6)
        px, py = c.cam.see(tail[-1])[0] * c.k
        r2 = ((x - px) ** 2 + (y - py) ** 2)[..., None] / (c.k * style.SCALE) ** 2
        c.light += (6 * np.exp(-r2 / 81) * style.glow(1., "aube") + .5 * np.exp(-r2 / 676) * style.glow(.75, "aube")).astype(np.float32)
    return c.picture(1.5, .15)


kernel(r"""
/* Henon-Heiles: H = (px^2 + py^2 + x^2 + y^2) / 2 + x^2 y - y^3 / 3. Crossings of x = 0 with px > 0, by a fourth-order symplectic step;
   the crossing time is refined with Newton steps along the flow. out: (y, py) pairs; growth: log of the stretch of a neighbour. */
void henon_heiles(int n, const double *y0, const double *p0, double E, double h, int hits, double *out, double *growth, double *drift) {
    static const double c1 = .6756035959798289, d1 = 1.3512071919596578, c2 = -.17560359597982889, d2 = -1.7024143839193153;
    #define KICK(u) { double ax = -x - 2 * x * y, ay = -y - x * x + y * y, bx = -(1 + 2 * y) * U - 2 * x * V, by = -2 * x * U + (2 * y - 1) * V; \
        px += (u) * ax; py += (u) * ay; Pu += (u) * bx; Pv += (u) * by; }
    #define DRIFT(u) { x += (u) * px; y += (u) * py; U += (u) * Pu; V += (u) * Pv; }
    #pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < n; i++) {
        double y = y0[i], py = p0[i], x = 0, px = sqrt(fmax(0, 2 * E - py * py - y * y + 2 * y * y * y / 3)), U = .3, V = .5, Pu = .6, Pv = .55, sum = 0;
        for (int k = 0; k < hits;) {
            double ox = x, oy = y, opx = px, opy = py;
            DRIFT(c1 * h) KICK(d1 * h) DRIFT(c2 * h) KICK(d2 * h) DRIFT(c2 * h) KICK(d1 * h) DRIFT(c1 * h)
            double r = sqrt(U * U + V * V + Pu * Pu + Pv * Pv);
            if (r > 1e6) { sum += log(r); U /= r; V /= r; Pu /= r; Pv /= r; }
            if (ox < 0 && x >= 0) {                              /* cubic Hermite in time for the crossing */
                double s = ox / (ox - x);
                for (int j = 0; j < 6; j++) {
                    double s2 = s * s, s3 = s2 * s, g = (2 * s3 - 3 * s2 + 1) * ox + (s3 - 2 * s2 + s) * h * opx + (3 * s2 - 2 * s3) * x + (s3 - s2) * h * px;
                    double dg = (6 * s2 - 6 * s) * ox + (3 * s2 - 4 * s + 1) * h * opx + (6 * s - 6 * s2) * x + (3 * s2 - 2 * s) * h * px;
                    s -= g / dg;
                }
                double s2 = s * s, s3 = s2 * s, H0 = 2 * s3 - 3 * s2 + 1, H1 = (s3 - 2 * s2 + s) * h, H2 = 3 * s2 - 2 * s3, H3 = (s3 - s2) * h;
                out[2 * ((long)i * hits + k)] = H0 * oy + H1 * opy + H2 * y + H3 * py;
                out[2 * ((long)i * hits + k) + 1] = H0 * opy + H1 * (-oy - ox * ox + oy * oy) + H2 * py + H3 * (-y - x * x + y * y);
                k++;
            }
        }
        growth[i] = sum + .5 * log(U * U + V * V + Pu * Pu + Pv * Pv);
        drift[i] = .5 * (px * px + py * py + x * x + y * y) + x * x * y - y * y * y / 3 - E;
    }
}
""")


def henon_heiles(y, p, energy=.125, h=.05, hits=3000):
    y, p = np.asarray(y, float), np.asarray(p, float)
    out, growth, drift = np.zeros((len(y), hits, 2)), np.zeros(len(y)), np.zeros(len(y))
    call("henon_heiles", len(y), y, p, energy, h, hits, out, growth, drift)
    return out, growth, drift


@picture("section-de-henon-heiles")
def section():
    """The plane x = 0 crossed by 420 orbits: curves for the regular ones, a violet sea for the others; the lighter, the faster the crossing."""
    w, h, d = 2 * W, 2 * 900, 1.30 / (2 * W)
    rng = np.random.default_rng(4)
    y, p = rng.uniform(-.5, .72, 4000), rng.uniform(-.5, .5, 4000)
    ok = 2 * .125 - p * p - y * y + 2 * y ** 3 / 3 > 1e-4
    y, p = y[ok][:420], p[ok][:420]
    points, growth, _ = henon_heiles(y, p, hits=6000)
    out = np.zeros((2, h, w), np.float32)
    for q, g in zip(points, growth):
        i, j = np.floor(w / 2 + (q[:, 0] - .10) / d).astype(int), np.floor(h / 2 - q[:, 1] / d).astype(int)
        good = (i >= 0) & (i < w) & (j >= 0) & (j < h)
        np.add.at(out[int(g > 40)], (j[good], i[good]), 1)
    out += out[:, ::-1]                                                        # backwards in time, p_y changes sign: also an orbit
    Y, P = plane(w, h, 1.30, .10)
    speed = (np.maximum(.25 - P * P - Y * Y + 2 * Y ** 3 / 3, 0) / .25)[..., None] ** .75     # (p_x over its largest value) ^ 1.5
    curves = style.glow(.42 + .58 * speed[..., 0], "aube") * ndimage.grey_dilation(out[0] > 0, (2, 2))[..., None]
    sea = style.glow((1 - np.exp(-ndimage.gaussian_filter(out[1], 1.2) / 1.2)) * (.06 + .40 * speed[..., 0]), "aube")
    return style.srgb(shrink(np.maximum(sea, curves), 2))


# ---------------------------------------------------------------- synchronisation
def crowd(n=1440, frames=W, end=46., sub=16, start=3.3, strength=1.9, reach=2.5, wide=6.):
    """Kuramoto: theta' = w + K r sin(psi - theta), endless crowd of Gaussian natural frequencies w (a row each, from reach to -reach,
    weighted by the Gaussian; `wide` rows beyond are computed too), all in phase at first, coupling switched on at `start`."""
    w = np.linspace(wide, -wide, round(n * wide / reach))
    g = np.exp(-w * w / 2); g /= g.sum()
    f = lambda q, k: w + k * np.imag(np.exp(-1j * q) * (g @ np.exp(1j * q)))
    q, h = np.zeros(len(w)), end / (frames * sub)
    out, order = np.zeros((len(w), frames)), np.zeros(frames)
    for i in range(frames):
        out[:, i], order[i] = q, np.abs(g @ np.exp(1j * q))
        for j in range(sub):
            k = strength * ((i * sub + j + .5) * h > start)
            a = f(q, k); b = f(q + h / 2 * a, k); c = f(q + h / 2 * b, k); d = f(q + h * c, k)
            q = q + h / 6 * (a + 2 * b + 2 * c + d)
    return out[np.abs(w) <= reach], order


@picture("foule-qui-se-synchronise")
def kuramoto():
    """A row for each metronome, time to the right: white at phase 0, black half a turn away, rose when ahead, lilac when behind."""
    q = (crowd()[0] / np.pi + 1) % 2 - 1
    rgb = style.signed(np.where(q < 0, -1, 1) * (1 - np.abs(q)) ** 2.5)
    return style.srgb(style.linear(rgb).reshape(H, -1, W, 3).mean(1))


@picture("laser-et-son-echo")
def echo():
    """Where the laser passes most often: phase gained in one trip of the light across, inversion upwards."""
    shape = dict(P=.001, c=.006)
    _, tr = feedback(8, 8, (-1, 1, -1, 1), keep=1.5e6, every=10, rows=300_000, **shape)
    (g0, n0, _), (g1, n1, _) = tr.min(0), tr.max(0)
    mg, mn = .07 * (g1 - g0), .09 * (n1 - n0)
    a, _ = feedback(2 * W, 2 * H, (g0 - mg, g1 + mg, n0 - mn, n1 + mn), keep=1e8, **shape)
    return halve(style.shade(np.clip(a / np.percentile(a[a > 0], 99.6), 0, 1) ** .42, "feu"))


# ---------------------------------------------------------------- fluids
kernel(r"""
/* Right-hand sides of w_t = -u.grad w + nu lap w - rho_x and rho_t = -u.grad rho + nu lap rho; u = f_y, v = -f_x.
   Periodic in x, slip walls at j = 0 and ny - 1 (w and f odd, rho even). Fifth-order upwind-biased slopes. Returns the top speed. */
double buoyant(int nx, int ny, double hh, double nu, const double *f, const double *w, const double *r, double *dw, double *dr) {
    double top = 0;
    #pragma omp parallel for schedule(static) reduction(max:top)
    for (int j = 0; j < ny; j++) {
        long J[7]; double odd[7];
        for (int k = -3; k <= 3; k++) { int q = j + k; odd[k + 3] = 1; if (q < 0) { q = -q; odd[k + 3] = -1; } if (q >= ny) { q = 2 * ny - 2 - q; odd[k + 3] = -1; } J[k + 3] = (long)q * nx; }
        for (int i = 0; i < nx; i++) {
            #define X(k) ((i + (k) + nx) % nx)
            #define FY(k) (odd[(k) + 3] * f[J[(k) + 3] + i])
            double u = (8 * (FY(1) - FY(-1)) - FY(2) + FY(-2)) / (12 * hh), v = -(8 * (f[J[3] + X(1)] - f[J[3] + X(-1)]) - f[J[3] + X(2)] + f[J[3] + X(-2)]) / (12 * hh);
            if (fabs(u) + fabs(v) > top) top = fabs(u) + fabs(v);
            #define UP(a, s, q) ((s) > 0 ? (-2 * q(-3) + 15 * q(-2) - 60 * q(-1) + 20 * q(0) + 30 * q(1) - 3 * q(2)) : (2 * q(3) - 15 * q(2) + 60 * q(1) - 20 * q(0) - 30 * q(-1) + 3 * q(-2))) / (60 * hh)
            #define WX(k) w[J[3] + X(k)]
            #define RX(k) r[J[3] + X(k)]
            #define WY(k) (odd[(k) + 3] * w[J[(k) + 3] + i])
            #define RY(k) r[J[(k) + 3] + i]
            #define LAP(p, q) ((-p(2) + 16 * p(1) - 30 * p(0) + 16 * p(-1) - p(-2)) + (-q(2) + 16 * q(1) - 30 * q(0) + 16 * q(-1) - q(-2))) / (12 * hh * hh)
            dw[J[3] + i] = -u * UP(w, u, WX) - v * UP(w, v, WY) + nu * LAP(WX, WY) - (8 * (RX(1) - RX(-1)) - RX(2) + RX(-2)) / (12 * hh);
            dr[J[3] + i] = -u * UP(r, u, RX) - v * UP(r, v, RY) + nu * LAP(RX, RY);
        }
    }
    return top;
}
""")


def rayleigh_taylor(nx=720, end=3.6, nu=2.5e-5, seed=8, courant=.55):
    """Boussinesq fluid, height 1, width 1.5: density +1/2 over -1/2; time unit sqrt(height / reduced gravity)."""
    ny = nx * 2 // 3 + 1
    hh = 1.5 / nx
    x, y = np.arange(nx) * hh, np.arange(ny) * hh
    rng = np.random.default_rng(seed)
    k = np.arange(3, 17)
    bump = (np.cos(2 * np.pi * np.outer(x / 1.5, k) + rng.uniform(0, 2 * np.pi, len(k))) * rng.normal(size=len(k))).sum(1)
    r = .5 * np.tanh((y[:, None] - .5 - .0035 * bump / bump.std()) / .006)
    w = np.zeros((ny, nx))
    kx = 2 * np.pi * np.arange(nx // 2 + 1) / 1.5
    ky = np.pi * np.arange(1, ny - 1)
    inverse = 1 / (kx ** 2 + ky[:, None] ** 2)
    f, old, t, before = np.zeros((ny, nx)), None, 0., 0.
    dw, dr = np.zeros((ny, nx)), np.zeros((ny, nx))
    total = r.sum() - .5 * (r[0].sum() + r[-1].sum())
    while t < end:
        q = sfft.rfft(sfft.dst(w[1:-1], 1, axis=0, workers=CORES), axis=1, workers=CORES) * inverse
        f[1:-1] = sfft.idst(sfft.irfft(q, nx, axis=1, workers=CORES), 1, axis=0, workers=CORES)
        top = call("buoyant", nx, ny, hh, nu, f, w, r, dw, dr)
        dt = min(courant * hh / max(top, 1e-9), .012, .2 * hh * hh / nu)
        if old is None:
            w += dt * dw; r += dt * dr
        else:
            a = dt / before / 2
            w += dt * ((1 + a) * dw - a * old[0]); r += dt * ((1 + a) * dr - a * old[1])
        w[0] = w[-1] = 0
        old = dw.copy(), dr.copy()
        t, before = t + dt, dt
    return r, (r.sum() - .5 * (r[0].sum() + r[-1].sum()) - total) / r.size


@picture("champignons-de-rayleigh-taylor")
def mushrooms():
    """The skin between the two liquids: light grows with the gradient of the density, black wherever a liquid is still pure."""
    r, _ = rayleigh_taylor()
    y, x = np.gradient(np.clip(enlarge(r[::-1], W, H), -.5, .5) * H)                              # per height of the box
    return style.shade(.95 * (1 - np.exp(-np.hypot(x, y) / 40)) ** .9, "aube")


def wake(n=(1024, 8192), cell=1 / 48, length=.12, width=.05, damping=.002):
    """Linear steady waves of a pressure patch on deep water, in units of the transverse wavelength 2 pi U^2 / g.
    Fourier: height x (|k| - (kx - i damping)^2) = - pressure x |k|, with k in units of g / U^2; the damping grows with |k|, as in water,
    and is there to stop the waves before they come back round the box."""
    ky, kx = np.meshgrid(*(np.fft.fftfreq(m, cell) for m in n), indexing="ij")                    # 1 / wavelength
    k = np.hypot(kx, ky)
    p = np.exp(-2 * np.pi ** 2 * ((kx * length) ** 2 + (ky * width) ** 2))
    q = k - (kx - .5j * damping * (1 + k)) ** 2
    q[0, 0] = 1
    return np.fft.ifft2(-p * k / q).real


@picture("sillage-de-kelvin")
def kelvin():
    """Water above its level at rest, the crests, in light; black elsewhere."""
    z = wake()
    n = z.shape[0]
    z = enlarge(np.roll(z, (n // 2, 48), (0, 1))[n // 2 - 216:n // 2 + 216, :648], W, H)
    return style.shade(.9 * np.clip(z / np.percentile(np.abs(z), 98.5) - .015, 0, 1) ** .8, "glace")


# ---------------------------------------------------------------- a quantum fluid that turns
def lattice(omega=.95, strength=1000., n=256, box=27., dt=.036, steps=6000, seed=4, start=None):
    """Ground state of the Gross-Pitaevskii equation in the rotating frame, harmonic trap, units of the trap; imaginary time,
    long steps for the vortices to find their places, then 800 steps four times shorter to take the error of the splitting away.
    H = (px + omega y)^2 / 2 + (py - omega x)^2 / 2 + (1 - omega^2) r^2 / 2 + strength |f|^2, split in three.
    Seed 4: the lowest energy of the seeds 2 to 9, 4.8860 against 4.8874 to 4.8889."""
    x = (np.arange(n) - n / 2 + .5) * box / n
    k = 2 * np.pi * np.fft.fftfreq(n, box / n)
    X, Y = np.meshgrid(x, x)
    trap = (1 - omega ** 2) * (X ** 2 + Y ** 2) / 2
    rng = np.random.default_rng(seed)
    f = start if start is not None else (np.exp(-(X ** 2 + Y ** 2) / 60) * (rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))))
    d2 = (box / n) ** 2
    f, trap = f.astype(np.complex64), trap.astype(np.float32)
    unit = lambda f: f / np.float32(np.sqrt((np.abs(f) ** 2).sum(dtype=float) * d2))
    f = unit(f)
    for i in range(steps + 800):
        if i in (0, steps):
            dt = dt if i < steps else dt / 4
            ax = np.exp(-dt / 2 * (k[None, :] + omega * x[:, None]) ** 2).astype(np.float32)                    # (y, kx)
            ay = np.exp(-dt / 2 * (k[:, None] - omega * x[None, :]) ** 2).astype(np.float32)                    # (ky, x)
        f = f * np.exp(-dt / 2 * (trap + strength * np.abs(f) ** 2))
        for axis in ((1, 0) if i % 2 else (0, 1)):                              # the two parts do not commute: alternate order
            f = sfft.ifft(sfft.fft(f, axis=axis, workers=CORES) * (ax if axis else ay), axis=axis, workers=CORES)
        f = unit(f)                                                             # before the density is used again: else the interaction is 5 % weak
        f = unit(f * np.exp(-dt / 2 * (trap + strength * np.abs(f) ** 2)))
    return f, x


@picture("reseau-de-tourbillons")
def vortices():
    """Density of the cloud: each black hole is a vortex."""
    f, x = lattice()
    d = np.abs(f) ** 2
    X, Y = plane(W, 1040, 24.4)
    step = x[1] - x[0]
    a = ndimage.map_coordinates(d / d.max(), [(Y - x[0]) / step, (X - x[0]) / step], order=3, mode="nearest")
    return style.shade(np.clip(a, 0, 1) ** .8, "feu")


# ---------------------------------------------------------------- light and gravity
def deflection(x, y, b, q):
    """Singular isothermal ellipsoid, Einstein radius b, axis ratio q (Kormann, Schneider and Bartelmann, 1994)."""
    e = math.sqrt(1 - q * q)
    s = np.sqrt(q * q * x * x + y * y) + 1e-12
    return b * math.sqrt(q) / e * np.arctan(e * x / s), b * math.sqrt(q) / e * np.arctanh(e * y / s)


def spiral(x, y, size, tilt, axis, twist=2.6, arms=2):
    """Brightness of an invented galaxy: exponential disc, logarithmic arms, core."""
    c, s = math.cos(axis), math.sin(axis)
    u, v = (c * x + s * y) / size, (-s * x + c * y) / (size * tilt)
    r = np.hypot(u, v)
    arm = np.cos(arms * (np.arctan2(v, u) - twist * np.log(r + .06))) if arms else 0
    return np.exp(-r / .55) * (1 + .85 * arm * np.clip(r / .35, 0, 1)) + 1.6 * np.exp(-(r / .13) ** 2)


@picture("anneau-d-einstein")
def ring():
    """A massive galaxy, rose, and the image of a young one behind it, lilac, bent into a ring; small galaxies around."""
    w, h = 2 * W, 2 * H
    x, y = plane(w, h, 5.4)
    ax, ay = deflection(x, y, 1., .82)
    sx, sy = x - ax, y - ay                                                    # where each ray meets the plane of the source
    blue = 1.5 * spiral(sx - .06, sy + .05, .34, .75, .6)
    rng = np.random.default_rng(12)
    warm = np.zeros_like(blue)
    for i in range(90):
        r, a = 2.9 * math.sqrt(rng.uniform(.2, 1)), rng.uniform(0, 2 * np.pi)
        cx, cy = 1.15 * r * math.cos(a), .75 * r * math.sin(a)
        size = .05 * rng.lognormal(0, .35)
        near = (np.abs(sx - cx) < 9 * size) & (np.abs(sy - cy) < 9 * size)
        young = rng.random() < .5
        g = rng.uniform(.25, 1.) * spiral(sx[near] - cx, sy[near] - cy, size, rng.uniform(.3, 1), rng.uniform(0, np.pi),
                                          2.6 * rng.choice([-1, 1]), 2 if young else 0)
        (blue if young else warm)[near] += g
    r = np.sqrt(.82 * x * x + y * y / .82)
    warm += 34 * np.exp(-7.67 * ((r + .004) / .62) ** .25) * 6                 # the lens: law of de Vaucouleurs
    lilac, rose = style.SIGNED["rose-lilas"]
    light = style.glow(.97 * (1 - np.exp(-1.1 * blue)), lilac) + style.glow(1 - np.exp(-1.2 * warm), rose)
    return style.srgb(style.bloom(shrink(light, 2), .1))


kernel(r"""
/* Parallel rays traced back from a far observer to a thin disc around a Schwarzschild hole, M = 1: u'' = 3 u^2 - u, u = 1 / r.
   Output: radius of the hit between rin and rout, after `skip` others (0: none), ratio of the received frequency to the emitted one,
   order of the image: 0 or 1, the next ones are thinner than a pixel. */
void disc(int w, int h, double cell, double incl, double cx, double cy, double rin, double rout, int steps, int skip, float *rad, float *ratio, float *order) {
    #pragma omp parallel for schedule(dynamic, 8)
    for (int j = 0; j < h; j++) for (int i = 0; i < w; i++) {
        double X = (i + .5 - .5 * w) * cell + cx, Y = (.5 * h - j - .5) * cell + cy, b = hypot(X, Y), up = Y / b * sin(incl);
        double u = 0, v = 1 / b, at = 0, to = atan2(cos(incl), -up);          /* cos(phi) cos(i) + sin(phi) up = 0, 0 < phi < pi */
        long p = (long)j * w + i; rad[p] = 0; ratio[p] = 1; order[p] = 0;
        for (int k = 0, seen = 0; k < 2; k++) {
            int n = ceil(steps * (to - at) / PI) + 1, lost = 0; double e = (to - at) / n;
            for (int s = 0; s < n; s++) {
                double a1 = v, b1 = 3 * u * u - u, U = u + .5 * e * a1, a2 = v + .5 * e * b1, b2 = 3 * U * U - U;
                U = u + .5 * e * a2; double a3 = v + .5 * e * b2, b3 = 3 * U * U - U; U = u + e * a3; double a4 = v + e * b3, b4 = 3 * U * U - U;
                u += e / 6 * (a1 + 2 * a2 + 2 * a3 + a4); v += e / 6 * (b1 + 2 * b2 + 2 * b3 + b4);
                if (u > .5 || u <= 0) { lost = 1; break; }
            }
            if (lost) break;
            double r = 1 / u;
            if (r >= rin && r <= rout && seen++ == skip) {
                rad[p] = r; order[p] = k; ratio[p] = sqrt(1 - 3 / r) / (1 + pow(r, -1.5) * X * sin(incl));
                break;
            }
            at = to; to += PI;
        }
    }
}
""")


def disc(w, h, cell, incl, cx=0., cy=0., rin=6., rout=26., steps=160, skip=0):
    out = [np.zeros((h, w), np.float32) for _ in range(3)]
    call("disc", w, h, float(cell), float(incl), float(cx), float(cy), float(rin), float(rout), steps, skip, *out)
    return out


def disc_temperature(r):
    """Page and Thorne, 1974, for a hole that does not turn: temperature of the disc, 1 at its hottest radius."""
    def flux(r):
        a, s3, s6 = np.sqrt(np.maximum(r, 6.)), math.sqrt(3), math.sqrt(6)
        f = (a - s6 + s3 / 2 * np.log((a + s3) * (s6 - s3) / ((a - s3) * (s6 + s3)))) / ((r - 3) * r ** 2.5)
        return np.where(r >= 6, np.maximum(f, 0), 0)
    return (flux(r) / flux(np.linspace(6.01, 30, 5000)).max()) ** .25


def planck_colour(t):
    """Linear RGB and luminance of black bodies, any temperature in kelvin; CIE 1931 functions by the fits of Wyman, Sloan and Shirley, 2013."""
    nm = np.arange(385., 776., 5.)
    g = lambda m, a, b: np.exp(-.5 * ((nm - m) * np.where(nm < m, a, b)) ** 2)
    cmf = np.array([1.056 * g(599.8, .0264, .0323) + .362 * g(442., .0624, .0374) - .065 * g(501.1, .0490, .0382),
                    .821 * g(568.8, .0213, .0247) + .286 * g(530.9, .0613, .0322), 1.217 * g(437., .0845, .0278) + .681 * g(459., .0385, .0725)])
    table = np.linspace(400, 30000, 3000)
    x = 1.4387769e7 / (nm * table[:, None])
    xyz = (nm ** -5. / np.expm1(x)) @ cmf.T
    rgb = xyz @ np.array([[3.2406, -1.5372, -.4986], [-.9689, 1.8758, .0415], [.0557, -.2040, 1.0570]]).T
    rgb = np.maximum(rgb, 0) + 1e-300
    y = rgb @ np.array([.2126, .7152, .0722])
    return np.stack([np.interp(t, table, rgb[:, i] / y) for i in range(3)], -1), np.exp(np.interp(t, table, np.log(y)))


@picture("trou-noir")
def black_hole(hottest=2800., power=.5):
    """The disc grows transparent from 13 to 22: the light behind its edge shows through."""
    w, h = 2 * W, 2 * 640
    total, left = 0., 1.
    for skip in range(2):
        r, g, _ = disc(w, h, 49. / w, math.radians(80), cy=2.2, rout=22., skip=skip)
        hit = r > 0
        rgb, y = planck_colour(np.where(hit, hottest * g * disc_temperature(np.where(hit, r, 10.)), 500.))
        if skip == 0:
            top = np.percentile(y[hit], 99)
        cover = hit * np.clip((22 - r) / 9, 0, 1) ** 1.5
        total = total + rgb * (y / top * cover * left)[..., None]
        left = left * (1 - cover)
    y = total @ np.array([.2126, .7152, .0722]) + 1e-12
    rgb = total / y[..., None] * (np.minimum(y, 1.6) ** power * .8)[..., None]
    top = rgb.max(-1, keepdims=True); lum = rgb @ np.array([.2126, .7152, .0722])
    k = np.where(top > 1, np.clip((1 - lum[..., None]) / np.maximum(top - lum[..., None], 1e-9), 0, 1), 1.)
    rgb = np.clip(lum[..., None] + k * (rgb - lum[..., None]), 0, 1)
    return shrink(np.where(rgb < .0031308, 12.92 * rgb, 1.055 * np.maximum(rgb, 1e-9) ** (1 / 2.4) - .055), 2)


# ---------------------------------------------------------------- checks
def schrodinger(f, n, points, h=.02):
    """Largest residual of -lap(f) / 2 - f / r + f / (2 n^2) = 0 at some points, relative to |f| / (2 n^2)."""
    x = np.asarray(points, float).T
    o = [np.array(v)[:, None] * h for v in ((1, 0, 0), (0, 1, 0), (0, 0, 1))]
    lap = sum((-f(*(x + 2 * d)) + 16 * f(*(x + d)) - 30 * f(*x) + 16 * f(*(x - d)) - f(*(x - 2 * d))) / (12 * h * h) for d in o)
    r = np.sqrt((x ** 2).sum(0))
    v = f(*x)
    return np.max(np.abs(-lap / 2 - v / r + v / (2 * n * n)) / np.max(np.abs(v)) * 2 * n * n)


@check("ellipse-de-kepler-quantique")
def _():
    n, e = 34, .6
    f, m, val = kepler_wave(n, e)
    yield "eigenvalue - (n - 1)", val - (n - 1), 1e-9
    phi = np.radians([0, 40, 90, 140, 180])
    r = np.arange(f.shape[1]) * .25
    peak = [r[np.argmax(np.abs(np.exp(1j * m * a) @ f) ** 2)] for a in phi]
    yield "ridge of the density against the Kepler ellipse, largest relative gap", \
        np.max(np.abs(peak / (n * n * (1 - e * e) / (1 - e * np.cos(phi))) - 1)), .08
    yield "radial functions: norm - 1", max(abs((radial(n, l, r) ** 2 * r * r).sum() * .25 - 1) for l in (0, 7, 20, 33)), 1e-6


@check("rosace-de-l-hydrogene")
def _():
    rng = np.random.default_rng(1)
    pts = rng.normal(size=(40, 3)) * 80
    for n, l, m in ROSE:
        def f(x, y, z):
            r = np.sqrt(x * x + y * y + z * z)
            return radial(n, l, r) * special.lpmv(abs(m), l, z / r) * np.cos(m * np.arctan2(y, x))
        yield f"Schrodinger equation, state {n} {l} {m}", schrodinger(f, n, pts, .05), 1e-3


@check("etat-de-stark")
def _():
    pts = np.random.default_rng(2).normal(size=(40, 3)) * 150
    f = lambda x, y, z: (lambda r: parabolic(13, 4, 0, r + z, r - z))(np.sqrt(x * x + y * y + z * z))
    yield "Schrodinger equation", schrodinger(f, 18, pts, .05), 1e-3


@check("laser-injecte-regimes")
def _():
    k, o = np.meshgrid(np.linspace(.03, 1.36, 160), np.linspace(2.35, -2.05, 112))
    a, b = injection(k, o), injection(k, o, dt=.05)
    chaos = lambda r: r[0] > .008
    yield "step halved: share of pixels that change between order and chaos", np.mean(chaos(a) != chaos(b)), .03
    held = (a[2] - a[1] < 1e-3) & (a[0] < -.05)
    i = a[1][held].astype(float); n = -(i - 1) / (2 * INJ_G + 2 * INJ_B * (i - 1))
    yield "locked laser against the steady state solved by hand", \
        np.max(np.abs(np.sqrt(i * ((n / 2) ** 2 + (INJ_A * n / 2 - o[held]) ** 2)) / k[held] - 1)), 5e-3
    w = np.linspace(-.2, 0, 401)
    r = injection(np.full(401, .05), w, skip=3000.)
    edge = w[(r[2] - r[1] < 1e-3)].min()
    yield "edge of locking at K = 0.05, against -K sqrt(1 + a^2)", edge / (-.05 * math.sqrt(1 + INJ_A ** 2)) - 1, .05


@check("laser-injecte-bifurcations")
def _():
    k = np.array([.1, .25, 1.1, 1.25])
    a, b = (injection(k, 1.2, dt=d, skip=2000.) for d in (.05, .025))
    yield "step halved: highest intensity, periodic regimes", np.max(np.abs(a[2] - b[2])), 5e-3
    yield "number of maxima 1, 1, 2, 1 along the diagram", np.abs(np.round(a[4]) - [1, 1, 2, 1]).sum(), 0


@check("laser-et-son-echo")
def _():
    edge = []
    for dt in (.5, .25):
        _, t = feedback(8, 8, (-1, 1, -1, 1), dt=dt, keep=1.5e6, every=round(5 / dt), rows=300_000, P=.001, c=.006)
        edge.append([t.min(0), t.max(0)])
    edge = np.array(edge)
    yield "step halved: edges of the picture, relative", np.max(np.abs(edge[0] - edge[1]) / (edge[1, 1] - edge[1, 0])), .01


@check("attracteur-d-ikeda")
def _():
    box = (-.55, 1.92, -2.42, 1.10)
    a, b = (ikeda_density(124, 176, box, points=q, runs=r).ravel().astype(float) for q, r in ((40_000_000, 512), (60_000_000, 2048)))
    yield "other starts: correlation of the densities - 1", np.corrcoef(a, b)[0, 1] - 1, 1e-3


@check("peigne-de-kerr")
def _():
    n, width, drive = 128, 12., 10.
    x = (np.arange(n) - n // 2) * width / n
    k = 2 * np.pi * np.fft.fftfreq(n, width / n)
    D2 = np.fft.ifft(-(k ** 2)[:, None] * np.fft.fft(np.eye(n), axis=0), axis=0).real

    def newton(e, d):
        for _ in range(12):
            u, v = e.real, e.imag
            g = -(1 + 1j * d) * e + 1j * np.abs(e) ** 2 * e + 1j * (D2 @ e) + math.sqrt(drive)
            J = np.block([[np.diag(-1 - 2 * u * v), np.diag(d - u * u - 3 * v * v) - D2],
                          [np.diag(-d + 3 * u * u + v * v) + D2, np.diag(-1 + 2 * u * v)]])
            s = linalg.lstsq(J, -np.concatenate([g.real, g.imag]), cond=1e-8)[0]     # shifting the soliton changes nothing
            e = e + s[:n] + 1j * s[n:]
            if np.abs(s).max() < 1e-8:
                return e
    d, step = 8., .1
    e = math.sqrt(2 * d) / np.cosh(math.sqrt(d) * x) * np.exp(.6j) - 1j * math.sqrt(drive) / d
    e = newton(split_step(e, width, 1., -1., math.sqrt(drive), (d, d), 1e-3, 40., 1)[1], d)
    while step > 1e-3:
        f = newton(e, d + step)
        if f is not None and np.abs(f).max() > 2:
            e, d = f, d + step
        else:
            step /= 2
    found = []
    for dt in (2e-3, 1e-3):
        out, _ = comb_scan(dt=dt)
        alive = np.nonzero(out.max(1) > 8)[0].max()
        found.append(COMB["first"] + (COMB["last"] - COMB["first"]) * alive / W)
    yield f"detuning where the solitons die ({found[0]:.2f}) against the end of the steady solution ({d:.2f})", found[0] - d, .15
    yield "step halved: the same detuning", found[0] - found[1], .05


@check("etoile-de-chats")
def _():
    alpha = 3.2; n = np.arange(90)
    c = np.exp(-alpha ** 2 / 2 + n * np.log(alpha) - .5 * special.gammaln(n + 1)) * (1 + (-1.) ** n)
    c = c / np.sqrt((c ** 2).sum())
    x, p = np.linspace(-6, 6, 61), np.linspace(-3, 3, 41)
    X, P = np.meshgrid(x, p); x0 = math.sqrt(2) * alpha
    g = (np.exp(-(X - x0) ** 2 - P * P) + np.exp(-(X + x0) ** 2 - P * P) + 2 * np.exp(-X * X - P * P) * np.cos(2 * P * x0)) / (2 * (1 + math.exp(-2 * alpha ** 2)))
    yield "two-component cat: sum over photon numbers against the closed form", np.max(np.abs(wigner(c, x, p) * np.pi - g)), 1e-9
    c = kerr_state(3.6, 2 / 5)
    x = np.linspace(-9, 9, 361); w = wigner(c, x, x)
    yield "star: total probability - 1", w.sum() * (x[1] - x[0]) ** 2 - 1, 1e-6
    share = [abs((np.conj(np.exp(-3.6 ** 2 / 2 + np.arange(90) * np.log(3.6) - .5 * special.gammaln(np.arange(90) + 1))
                          * np.exp(2j * np.pi * j * np.arange(90) / 5)) @ c)) ** 2 for j in range(5)]
    yield "star: weights of the five coherent states, largest gap to 1/5", np.max(np.abs(np.array(share) - .2)), 5e-3


@check("chevrons-de-rabi")
def _():
    for d in (0., 1., 3.):
        c, h = np.array([1, 0], complex), 1e-3
        M = -.5j * np.array([[-d, 1], [1, d]])
        c = linalg.expm(M * 7.3) @ c
        q = np.sin(math.sqrt(1 + d * d) * 7.3 / 2) ** 2 / (1 + d * d)
        yield f"detuning {d:g}: formula against the exponential of the Hamiltonian", abs(c[1]) ** 2 - q, 1e-12


@check("eventail-de-landau-zener")
def _():
    a, b = swept_levels(270, 180, (-13.5, 13.5, 0, 17.)), swept_levels(270, 180, (-13.5, 13.5, 0, 17.), steps=1024)
    yield "step four times finer: largest change of the mean probability", np.abs(a - b).max(), .05
    yield "the same, on average", np.abs(a - b).mean(), 2e-3
    e = np.linspace(-13.5, 13.5, 271); e = (e[1:] + e[:-1]) / 2
    yield "no sweep: d^2 / (d^2 + e^2) / 2", np.abs(swept_levels(270, 1, (-13.5, 13.5, 0, 0))[0] - .32 / (.64 + e * e)).max(), 1e-6
    psi, total, h = np.array([1, 0], complex), 0., 2 * np.pi / 400                # one point followed for 3000 periods, by exponentials
    H = lambda t: -.5 * np.array([[3.3 + 7.1 * math.cos(t), .8], [.8, -3.3 - 7.1 * math.cos(t)]])
    U = [linalg.expm(-1j * h * H((k + .5) * h)) for k in range(400)]
    for n in range(3000):
        for u in U:
            psi = u @ psi; total += abs(psi[1]) ** 2
    yield "one point followed for 3000 periods", total / 1.2e6 - swept_levels(1, 1, (3.3, 3.3, 7.1, 7.1), steps=1024)[0, 0], 2e-3


@check("papillon-de-hofstadter")
def _():
    a, b = gap_numbers(360, 264, n=4000), gap_numbers(360, 264, n=8000)
    yield "chain twice as long: share of pixels whose gap number changes", np.mean((a != b) & (a != 99) & (b != 99)), 2e-3
    q, p = 7, 2                                                                 # bands of flux 2/7, by diagonalisation over the zone
    bands = np.array([np.linalg.eigvalsh(np.diag(2 * np.cos(2 * np.pi * p / q * np.arange(q) + s)) + np.diag(np.ones(q - 1), 1) + np.diag(np.ones(q - 1), -1)
                      + np.eye(q, k=q - 1) * np.exp(1j * t) + np.eye(q, k=1 - q) * np.exp(-1j * t)) for s in np.linspace(0, 2 * np.pi, 41) for t in np.linspace(0, 2 * np.pi, 41)])
    bad = 0
    lab = gap_numbers(1400, 1328, n=8000)[:, 399:401]                           # columns next to 2/7
    e = np.linspace(4.15, -4.15, 1329); e = (e[1:] + e[:-1]) / 2
    for r in range(1, q):
        lo, hi = bands[:, r - 1].max(), bands[:, r].min()
        t = min((t for t in range(-6, 7) if (r - t * p) % q == 0), key=abs)
        row = np.argmin(np.abs(e - (lo + hi) / 2))
        bad += hi - lo > .05 and not (lab[row] == t).all()
    yield "gaps of flux 2/7 with a wrong number", bad, 0


@check("trois-corps-en-huit")
def _():
    def energy(s):
        r = s[:6].reshape(3, 2)
        return .5 * (s[6:] ** 2).sum() - sum(1 / np.hypot(*(r[i] - r[j])) for i in range(3) for j in range(i))
    o, s = three_bodies(3000, 1, 1)
    yield "distance to the start after one period", np.abs(s - o[0]).max(), 2e-6
    o, s = three_bodies(2000, 60, 10, .002)
    yield "neighbour: relative drift of the energy over 60 periods", energy(s) / energy(o[0]) - 1, 1e-8


@check("section-de-henon-heiles")
def _():
    rng = np.random.default_rng(6)
    y, p = rng.uniform(-.3, .4, 60), rng.uniform(-.3, .3, 60)
    a, b = henon_heiles(y, p, hits=3000), henon_heiles(y, p, h=.025, hits=3000)
    yield "drift of the energy", np.max(np.abs(a[2])), 1e-6
    yield "step halved: share of orbits that change between order and chaos", np.mean((a[1] > 40) != (b[1] > 40)), .04


@check("foule-qui-se-synchronise")
def _():
    from scipy.optimize import brentq
    _, r = crowd(n=360, frames=400, end=120.)
    x = (np.arange(4000) + .5) / 4000 * np.pi - np.pi / 2
    f = lambda q: 1.9 * np.mean(np.cos(x) ** 2 * np.exp(-(1.9 * q * np.sin(x)) ** 2 / 2)) * np.pi / math.sqrt(2 * np.pi) - 1
    yield "order parameter in the long run against the self-consistent value", r[-60:].mean() - brentq(f, .05, 1), 5e-3
    a, b = crowd(n=360, frames=200, sub=40)[1], crowd(n=360, frames=200, sub=80)[1]
    yield "step halved: order parameter", np.max(np.abs(a - b)), 1e-4


@check("champignons-de-rayleigh-taylor")
def _():
    out = [rayleigh_taylor(nx=n, end=2.4) for n in (360, 540)]
    yield "mean density, change, for a step of 1", out[1][1], 1e-4
    prof = [np.interp(np.linspace(0, 1, 200), np.linspace(0, 1, len(r)), r.mean(1)) for r, _ in out]
    depth = [np.mean(.25 - q * q) for q in prof]
    yield "grid refined by 1.5: thickness of the mixed layer", depth[0] / depth[1] - 1, .03


@check("sillage-de-kelvin")
def _():
    z = wake()
    axis = z[0, 4 * 48:14 * 48]
    up = np.nonzero((axis[:-1] < 0) & (axis[1:] >= 0))[0]
    up = up + axis[up] / (axis[up] - axis[up + 1])
    yield "transverse wavelength against 2 pi U^2 / g", np.mean(np.diff(up)) / 48 - 1, .02
    coarse = wake((512, 4096), cell=1 / 24)[0, 12:240] / 4                    # the inverse transform carries the area of a cell
    yield "grid twice as coarse: height behind the ship", np.max(np.abs(z[0, 24:480:2] - coarse)) / np.abs(coarse).max(), .02
    y = np.arange(-512, 512) / 48
    cut = np.roll(z, 512, 0)[:, 12 * 48:13 * 48].std(1)
    yield "sine of the angle of the highest waves, 12 to 13 wavelengths behind: at most 1/3", max(0, math.sin(math.atan(abs(y[np.argmax(cut)]) / 12.5)) - 1 / 3), 0


@check("reseau-de-tourbillons")
def _():
    f, x = lattice()
    d, a = np.abs(f) ** 2, np.angle(f)
    wrap = lambda q: (q + np.pi) % (2 * np.pi) - np.pi
    turn = wrap(a[1:, :-1] - a[:-1, :-1]) + wrap(a[1:, 1:] - a[1:, :-1]) + wrap(a[:-1, 1:] - a[1:, 1:]) + wrap(a[:-1, :-1] - a[:-1, 1:])
    X, Y = np.meshgrid(x[:-1], x[:-1])
    n = np.abs(np.round(turn / (2 * np.pi)))[np.hypot(X, Y) < 7].sum()
    yield f"vortices within a radius of 7 ({n:.0f}) against omega r^2 (Feynman)", n / (.95 * 49) - 1, .12
    def energy(f):
        s = x[1] - x[0]; k = 2 * np.pi * np.fft.fftfreq(len(x), s); X, Y = np.meshgrid(x, x); r = np.abs(f) ** 2
        px = np.fft.ifft(k * np.fft.fft(f, axis=1), axis=1) + .95 * Y * f
        py = np.fft.ifft(k[:, None] * np.fft.fft(f, axis=0), axis=0) - .95 * X * f
        return ((np.abs(px) ** 2 + np.abs(py) ** 2 + (1 - .95 ** 2) * (X ** 2 + Y ** 2) * r) / 2 + 500. * r * r).sum() * s * s
    s = x[1] - x[0]; k = 2 * np.pi * np.fft.fftfreq(len(x), s); K2 = k ** 2 + k[:, None] ** 2; X, Y = np.meshgrid(x, x)
    kinetic = .5 * (K2 * np.abs(np.fft.fft2(f)) ** 2).sum() / (np.abs(np.fft.fft2(f)) ** 2).sum()
    yield "virial: (kinetic + interaction) / trap - 1", (kinetic + 500. * (d * d).sum() * s * s) / (.5 * ((X ** 2 + Y ** 2) * d).sum() * s * s) - 1, 1e-3
    yield "a quarter more steps: relative change of the energy", energy(lattice(steps=1500, start=f)[0]) / energy(f) - 1, 2e-4


@check("anneau-d-einstein")
def _():
    rng = np.random.default_rng(3); x, y = rng.uniform(-2, 2, (2, 200)); h = 1e-4
    dx = [(p - m) / (2 * h) for p, m in zip(deflection(x + h, y, 1., .82), deflection(x - h, y, 1., .82))]
    dy = [(p - m) / (2 * h) for p, m in zip(deflection(x, y + h, 1., .82), deflection(x, y - h, 1., .82))]
    kappa = math.sqrt(.82) / (2 * np.sqrt(.82 ** 2 * x * x + y * y))
    yield "divergence of the deflection against twice the surface density", np.max(np.abs((dx[0] + dy[1]) / (2 * kappa) - 1)), 1e-4
    yield "curl of the deflection", np.max(np.abs(dx[1] - dy[0]) / kappa), 1e-4


@check("trou-noir")
def _():
    a, b = disc(270, 160, 49 / 270, math.radians(80), cy=2.2, steps=160), disc(270, 160, 49 / 270, math.radians(80), cy=2.2, steps=640)
    same = (a[0] > 0) & (b[0] > 0) & (b[2] < 2)
    yield "steps four times finer: radius of the hit, relative", np.max(np.abs(a[0][same] / b[0][same] - 1)), 2e-3
    yield "share of pixels that hit or miss differently", np.mean((a[0] > 0) != (b[0] > 0)), 2e-3
    r, _, _ = disc(200, 1, .5, 1e-6, cx=1000., rin=6., rout=1e6)
    b = np.hypot(1000 + (np.arange(200) + .5 - 100) * .5, 0)
    yield "weak bending, seen from above: r = b - 1 + O(1 / b)", np.max(np.abs(r[0] - b + 1)), .02
    yield "hottest radius of the disc, against 9.55 M", (lambda q: q[np.argmax(disc_temperature(q))])(np.linspace(6, 20, 14001)) - 9.55, .02


# ---------------------------------------------------------------- run
def main():
    import resource
    args = sys.argv[1:]
    folder = OUT
    if "--list" in args:
        return print("\n".join(PICTURES))
    if "--large" in args:
        args.remove("--large")
        for name in args or LARGE:
            assert name in LARGE, f"{name}: no double size"
            print(f"grand/{name}: {style.large(name, PICTURES[name])}", flush=True)
        return
    if "--out" in args:
        i = args.index("--out")
        folder = Path(args[i + 1])
        del args[i:i + 2]
    if "--check" in args:
        args.remove("--check")
        bad = 0
        for name in args or CHECKS:
            t = time.time()
            for what, value, limit in CHECKS[name]():
                ok = abs(value) <= limit
                bad += not ok
                print(f"{'ok ' if ok else 'BAD'} {name}: {what} = {value:.3g} (limit {limit:g})", flush=True)
            print(f"    {time.time() - t:.0f} s", flush=True)
        sys.exit(bool(bad))
    for name in args or PICTURES:
        t = time.time()
        folder.mkdir(parents=True, exist_ok=True)
        print(f"{name}: {style.save(name, PICTURES[name](), 160_000, folder)}, {time.time() - t:.0f} s, "
              f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
