#!/usr/bin/env python3
"""Compute the mathematics pictures of the picture of the day: Images/<id>.webp.

Usage:  python3 -B outils/images/mathematiques.py [--out DIR] [id ...]     compute (every picture by default)
        python3 -B outils/images/mathematiques.py --check [id ...]         convergence checks, nothing written
        python3 -B outils/images/mathematiques.py --list

Needs numpy, scipy, Pillow, matplotlib (colour maps only) and a C compiler named cc: the loops that numpy
cannot vectorise (trajectories, escape times, triangles) are the C text KERNELS, compiled into a temporary folder.
Every picture is computed from its equation; the captions are in Images/mathematiques.json.
Colour: lightness carries the information, so every map is monotone in lightness, or cyclic for a phase."""
# SPDX-License-Identifier: Apache-2.0
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
import ctypes, io, math, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import fft as sfft, integrate, ndimage, special
import matplotlib

ROOT = Path(__file__).resolve().parent.parent.parent
OUT = ROOT / "Images"
PICTURES, CHECKS = {}, {}


def picture(name):
    return lambda f: PICTURES.setdefault(name, f)


def check(name):
    return lambda f: CHECKS.setdefault(name, f)


# ---------------------------------------------------------------- C kernels
KERNELS = r"""
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#define PI 3.14159265358979323846

static uint64_t s0 = 1, s1 = 2;
void seed(uint64_t s) { s0 = s * 0x9E3779B97F4A7C15ULL + 1; s1 = s0 * 0xBF58476D1CE4E5B9ULL + 7; }
static double rnd(void) {                       /* xoroshiro128+, 53 bits */
    uint64_t a = s0, b = s1, r = a + b;
    b ^= a; s0 = ((a << 24) | (a >> 40)) ^ b ^ (b << 16); s1 = (b << 37) | (b >> 27);
    return (r >> 11) * (1.0 / 9007199254740992.0);
}

/* Escape time. kind 0: z^2+c, c the pixel; 1: z^2+c, c fixed; 2: burning ship.
   mu: smooth count, -1 inside; de: distance to the set, in the units of the plane; low: smallest |z| on the way. */
void escape(int kind, int w, int h, double x0, double y0, double dx, double dy, double cr, double ci, int nmax,
            float *mu, float *de, float *low) {
    for (int j = 0; j < h; j++) for (int i = 0; i < w; i++) {
        double px = x0 + (i + .5) * dx, py = y0 + (j + .5) * dy;
        double ax = kind == 1 ? cr : px, ay = kind == 1 ? ci : py;
        double x = kind == 1 ? px : 0, y = kind == 1 ? py : 0, ux = kind == 1 ? 1 : 0, uy = 0;
        double ox = x, oy = y, r2 = 0, m = 1e9; int n = 0, lap = 8, k = 0, inside = 0;
        for (; n < nmax; n++) {
            double tx = 2 * (x * ux - y * uy) + (kind == 1 ? 0 : 1), ty = 2 * (x * uy + y * ux);
            ux = tx; uy = ty;
            if (kind == 2) { x = fabs(x); y = fabs(y); }
            double nx = x * x - y * y + ax; y = 2 * x * y + ay; x = nx;
            r2 = x * x + y * y;
            if (r2 < m) m = r2;
            if (r2 > 1e8) break;
            if (fabs(x - ox) + fabs(y - oy) < 1e-15) { inside = 1; break; }      /* periodic: inside */
            if (++k == lap) { k = 0; lap *= 2; ox = x; oy = y; }
        }
        long q = (long)j * w + i;
        low[q] = sqrt(m);
        if (inside || n == nmax) { mu[q] = -1; de[q] = 0; continue; }
        double r = sqrt(r2);
        mu[q] = n + 1 - log2(log(r) / log(1e4));
        de[q] = kind == 2 ? 0 : 2 * r * log(r) / hypot(ux, uy);
    }
}

/* Newton iteration on z^3 - 1: basin 0, 1, 2 and smooth number of steps. */
void newton(int w, int h, double x0, double y0, double dx, double dy, unsigned char *basin, float *steps) {
    for (int j = 0; j < h; j++) for (int i = 0; i < w; i++) {
        double x = x0 + (i + .5) * dx, y = y0 + (j + .5) * dy, last = 9;
        int n = 0, k = 0; long q = (long)j * w + i;
        for (; n < 200; n++) {
            double a = x * x - y * y, b = 2 * x * y, d = 3 * (a * a + b * b);
            if (d == 0) { x = 1e-9; continue; }
            double nx = 2 * x / 3 + a / d, ny = 2 * y / 3 - b / d;        /* z - (z^3-1)/(3z^2) = 2z/3 + conj(z^2)/(3|z^2|^2) */
            x = nx; y = ny;
            double best = 9;
            for (int m = 0; m < 3; m++) {
                double e = hypot(x - cos(2 * PI * m / 3), y - sin(2 * PI * m / 3));
                if (e < best) { best = e; k = m; }
            }
            if (best < 1e-3) { steps[q] = n + 1 + (log(1e-3) - log(last)) / (log(best + 1e-300) - log(last)); break; }
            last = best;
        }
        basin[q] = k;
    }
}

/* Buddhabrot: visits of the escaping orbits of z^2+c; real axis vertical. */
void buddha(int w, int h, double cx, double cy, double scale, long samples, int nmin, int nmax, unsigned *hist) {
    static double ox[100000], oy[100000];
    for (long s = 0; s < samples; s++) {
        double a = -2 + 2.6 * rnd(), b = 1.3 * rnd(), q = (a - .25) * (a - .25) + b * b;
        if (q * (q + a - .25) < .25 * b * b || (a + 1) * (a + 1) + b * b < .0625) continue;
        double x = 0, y = 0, px = 0, py = 0; int n = 0, lap = 32, k = 0, in = 1;
        for (; n < nmax; n++) {
            double t = x * x - y * y + a; y = 2 * x * y + b; x = t; ox[n] = x; oy[n] = y;
            if (x * x + y * y > 16) { in = 0; break; }
            if (x == px && y == py) break;
            if (++k == lap) { k = 0; lap *= 2; px = x; py = y; }
        }
        if (in || n < nmin) continue;
        for (int m = 0; m < n; m++) for (int g = -1; g < 2; g += 2) {
            int i = floor((g * oy[m] - cx) / scale + w / 2.), j = floor((ox[m] - cy) / scale + h / 2.);
            if (i >= 0 && j >= 0 && i < w && j < h) hist[(long)j * w + i]++;
        }
    }
}

/* Magnetic pendulum above three magnets, RK4. A run ends when the energy falls under the pass between two basins. */
static double KM, WM, GM, HM;
static const double MX[3] = {1, -.5, -.5}, MY[3] = {0, .86602540378443864676, -.86602540378443864676};
static double pot(double x, double y) {
    double e = .5 * WM * (x * x + y * y);
    for (int m = 0; m < 3; m++) { double u = MX[m] - x, v = MY[m] - y; e -= KM / sqrt(u * u + v * v + HM * HM); }
    return e;
}
static void force(double x, double y, double p, double q, double *fx, double *fy) {
    double a = -WM * x - GM * p, b = -WM * y - GM * q;
    for (int m = 0; m < 3; m++) {
        double u = MX[m] - x, v = MY[m] - y, r = u * u + v * v + HM * HM, k = KM / (r * sqrt(r));
        a += k * u; b += k * v;
    }
    *fx = a; *fy = b;
}
void magnets(double wm, double gm, double km, double hm, double dt, double tmax, double pass, int w, int h,
             double x0, double y0, double dx, double dy, unsigned char *basin, float *time) {
    WM = wm; GM = gm; KM = km; HM = hm;
    int steps = tmax / dt;
    for (int j = 0; j < h; j++) for (int i = 0; i < w; i++) {
        double x = x0 + (i + .5) * dx, y = y0 + (j + .5) * dy, p = 0, q = 0, a1, b1, a2, b2, a3, b3, a4, b4; int n = 0;
        for (; n < steps; n++) {
            if (!(n & 7) && .5 * (p * p + q * q) + pot(x, y) < pass) break;
            force(x, y, p, q, &a1, &b1);
            force(x + .5 * dt * p, y + .5 * dt * q, p + .5 * dt * a1, q + .5 * dt * b1, &a2, &b2);
            force(x + .5 * dt * (p + .5 * dt * a1), y + .5 * dt * (q + .5 * dt * b1), p + .5 * dt * a2, q + .5 * dt * b2, &a3, &b3);
            force(x + dt * (p + .5 * dt * a2), y + dt * (q + .5 * dt * b2), p + dt * a3, q + dt * b3, &a4, &b4);
            x += dt * (p + dt * (a1 + a2 + a3) / 6); y += dt * (q + dt * (b1 + b2 + b3) / 6);
            p += dt * (a1 + 2 * a2 + 2 * a3 + a4) / 6; q += dt * (b1 + 2 * b2 + 2 * b3 + b4) / 6;
        }
        int k = 0; double best = 1e9;
        for (int m = 0; m < 3; m++) { double e = hypot(x - MX[m], y - MY[m]); if (e < best) { best = e; k = m; } }
        basin[(long)j * w + i] = k; time[(long)j * w + i] = n < steps ? n * dt : -1;
    }
}

/* Double pendulum, equal rods and masses, g/l = 1, released from rest: time when a rod first passes over the top. */
static void dp(const double *s, double *f) {
    double a = s[0], b = s[1], p = s[2], q = s[3];
    double sa = sin(a), ca = cos(a), sb = sin(b), cb = cos(b), c = ca * cb + sa * sb, d = sa * cb - ca * sb, k = 1 / (2 - c * c);
    f[0] = p; f[1] = q;
    f[2] = k * (sb * c - d * (p * p * c + q * q) - 2 * sa);
    f[3] = k * (2 * sa * c - 2 * sb + d * (2 * p * p + q * q * c));
}
void flips(int w, int h, double dt, double tmax, float *time) {
    int steps = tmax / dt;
    for (int j = 0; j < h; j++) for (int i = 0; i < w; i++) {
        long o = (long)j * w + i;
        double s[4] = {-PI + 2 * PI * (i + .5) / w, PI - 2 * PI * (j + .5) / h, 0, 0}, k1[4], k2[4], k3[4], k4[4], t[4];
        if (j >= h / 2 && !(h & 1) && !(w & 1)) { time[o] = time[(long)(h - 1 - j) * w + w - 1 - i]; continue; }   /* mirror */
        if (2 * cos(s[0]) + cos(s[1]) > 1) { time[o] = -2; continue; }                      /* not enough energy */
        int n = 0;
        for (; n < steps; n++) {
            dp(s, k1); for (int m = 0; m < 4; m++) t[m] = s[m] + .5 * dt * k1[m];
            dp(t, k2); for (int m = 0; m < 4; m++) t[m] = s[m] + .5 * dt * k2[m];
            dp(t, k3); for (int m = 0; m < 4; m++) t[m] = s[m] + dt * k3[m];
            dp(t, k4); for (int m = 0; m < 4; m++) s[m] += dt * (k1[m] + 2 * k2[m] + 2 * k3[m] + k4[m]) / 6;
            if (fabs(s[0]) > PI || fabs(s[1]) > PI) break;
        }
        time[o] = n < steps ? (n + 1) * dt : -1;
    }
}

/* Gray-Scott, isotropic nine-point Laplacian, periodic edges, explicit Euler. du, dv in cells squared a step. */
void grayscott(int w, int h, float *u0, float *v0, float du, float dv, float f, float k, float dt, int steps) {
    int W = w + 2; long N = 4L * W * (h + 2);
    float *u = malloc(N), *v = malloc(N), *a = malloc(N), *b = malloc(N);
    for (int j = 0; j < h; j++) { memcpy(u + (j + 1L) * W + 1, u0 + (long)j * w, 4L * w); memcpy(v + (j + 1L) * W + 1, v0 + (long)j * w, 4L * w); }
    for (int s = 0; s < steps; s++) {
        for (int q = 0; q < 2; q++) {                           /* ghost cells */
            float *z = q ? v : u;
            for (int j = 1; j <= h; j++) { z[(long)j * W] = z[(long)j * W + w]; z[(long)j * W + w + 1] = z[(long)j * W + 1]; }
            memcpy(z, z + (long)h * W, 4L * W); memcpy(z + (h + 1L) * W, z + W, 4L * W);
        }
        for (int j = 1; j <= h; j++) {
            const float *restrict U = u + (long)j * W, *restrict V = v + (long)j * W; float *restrict A = a + (long)j * W, *restrict B = b + (long)j * W;
            const float *restrict Un = U - W, *restrict Us = U + W, *restrict Vn = V - W, *restrict Vs = V + W;
            for (int i = 1; i <= w; i++) {
                float q = U[i] * V[i] * V[i];
                float lu = (4 * (U[i - 1] + U[i + 1] + Un[i] + Us[i]) + Un[i - 1] + Un[i + 1] + Us[i - 1] + Us[i + 1] - 20 * U[i]) * (1 / 6.f);
                float lv = (4 * (V[i - 1] + V[i + 1] + Vn[i] + Vs[i]) + Vn[i - 1] + Vn[i + 1] + Vs[i - 1] + Vs[i + 1] - 20 * V[i]) * (1 / 6.f);
                A[i] = U[i] + du * lu + dt * (f * (1 - U[i]) - q);
                B[i] = V[i] + dv * lv + dt * (q - (f + k) * V[i]);
            }
        }
        float *t = u; u = a; a = t; t = v; v = b; b = t;
    }
    for (int j = 0; j < h; j++) { memcpy(u0 + (long)j * w, u + (j + 1L) * W + 1, 4L * w); memcpy(v0 + (long)j * w, v + (j + 1L) * W + 1, 4L * w); }
    free(u); free(v); free(a); free(b);
}

/* Chirikov standard map: mean of cos(2 pi x) along the orbit of each pixel, smooth weights (they converge fast on a torus),
   over a first run of n steps and over the next n: the two agree for a regular orbit, not for a chaotic one. */
void standard(int w, int h, double K, double p0, int n, float *first, float *second) {
    double *g = malloc(8L * n), sum = 0;
    for (int k = 0; k < n; k++) { double t = (k + .5) / n; sum += g[k] = exp(-1 / (t * (1 - t))); }
    for (int j = 0; j < h; j++) for (int i = 0; i < w; i++) {
        double x = (i + .5) / w, p = p0 - (j + .5) / h, m[2] = {0, 0}; long o = (long)j * w + i, q = (long)(h - 1 - j) * w + w - 1 - i;
        if (2 * j >= h) { first[o] = first[q]; second[o] = second[q]; continue; }              /* (x, p) -> (-x, -p), p0 = 3/2 */
        for (int r = 0; r < 2; r++) for (int k = 0; k < n; k++) {
            double a = 2 * PI * x; m[r] += g[k] * cos(a);
            p -= K / (2 * PI) * sin(a); x += p; x -= floor(x);
        }
        first[o] = m[0] / sum; second[o] = m[1] / sum;
    }
    free(g);
}

/* Lattice Boltzmann D2Q9, single relaxation time: flow past a disc, inlet left, outlet right, periodic top and bottom.
   probe: transverse velocity behind the disc, one value a step. */
void karman(int w, int h, double cx, double cy, double rad, double u0, double nu, int steps, float *ux, float *uy, float *probe) {
    static const int ex[9] = {0, 1, 0, -1, 0, 1, -1, -1, 1}, ey[9] = {0, 0, 1, 0, -1, 1, 1, -1, -1}, op[9] = {0, 3, 4, 1, 2, 7, 8, 5, 6};
    static const float wt[9] = {4 / 9.f, 1 / 9.f, 1 / 9.f, 1 / 9.f, 1 / 9.f, 1 / 36.f, 1 / 36.f, 1 / 36.f, 1 / 36.f};
    long N = (long)w * h; float *f = malloc(36 * N), *g = malloc(36 * N); unsigned char *solid = malloc(N);
    float om = 1 / (3 * nu + .5);
    for (int j = 0; j < h; j++) for (int i = 0; i < w; i++) {
        long c = (long)j * w + i;
        solid[c] = (i - cx) * (i - cx) + (j - cy) * (j - cy) < rad * rad;
        double v = .05 * u0 * sin(2 * PI * j / h) * exp(-pow((i - cx) / (4 * rad), 2)), u = u0;          /* small push: starts the shedding */
        for (int k = 0; k < 9; k++) { double e = 3 * (ex[k] * u + ey[k] * v); f[9 * c + k] = wt[k] * (1 + e + e * e / 2 - 1.5 * (u * u + v * v)); }
    }
    unsigned char *hard = calloc(N, 1);                         /* cells that touch the disc, an edge or the inlet */
    long to[9]; for (int k = 0; k < 9; k++) to[k] = -9 * ((long)ey[k] * w + ex[k]) + k;
    for (int j = 0; j < h; j++) for (int i = 0; i < w; i++) {
        if (!i || !j || i == w - 1 || j == h - 1) { hard[(long)j * w + i] = 1; continue; }
        for (int k = 1; k < 9; k++) hard[(long)j * w + i] |= solid[(long)(j - ey[k]) * w + i - ex[k]];
    }
    for (int s = 0; s < steps; s++) {
        for (int j = 0; j < h; j++) for (int i = 0; i < w; i++) {
            long c = (long)j * w + i; float q[9];
            if (solid[c]) continue;
            if (!hard[c]) for (int k = 0; k < 9; k++) q[k] = f[9 * c + to[k]];
            else for (int k = 0; k < 9; k++) {
                int a = i - ex[k], b = (j - ey[k] + h) % h;
                if (a < 0) { float e = 3 * ex[k] * u0; q[k] = wt[k] * (1 + e + e * e / 2 - 1.5f * u0 * u0); }
                else if (a >= w) q[k] = f[9 * ((long)b * w + w - 1) + k];
                else { long m = (long)b * w + a; q[k] = solid[m] ? f[9 * c + op[k]] : f[9 * m + k]; }
            }
            float r = q[0] + q[1] + q[2] + q[3] + q[4] + q[5] + q[6] + q[7] + q[8], d = 1 / r;
            float u = (q[1] - q[3] + q[5] - q[6] - q[7] + q[8]) * d, v = (q[2] - q[4] + q[5] + q[6] - q[7] - q[8]) * d;
            ux[c] = u; uy[c] = v;
            float n2 = 1 - 1.5f * (u * u + v * v), *o = g + 9 * c;
            float e[9] = {0, 3 * u, 3 * v, -3 * u, -3 * v, 3 * (u + v), 3 * (v - u), -3 * (u + v), 3 * (u - v)};
            for (int k = 0; k < 9; k++) o[k] = q[k] + om * (wt[k] * r * (n2 + e[k] + e[k] * e[k] / 2) - q[k]);
        }
        float *t = f; f = g; g = t;
        probe[s] = uy[(long)cy * w + (long)(cx + 8 * rad)];
    }
    free(f); free(g); free(solid); free(hard);
}

/* Segments of a given half width added to a picture, smooth edges; the ends are cut square, so a polyline has no knots. */
void segments(long n, const double *x0, const double *y0, const double *x1, const double *y1, const float *val, double hw,
              int mode, int w, int h, float *buf) {
    for (long s = 0; s < n; s++) {
        double ax = x0[s], ay = y0[s], ux = x1[s] - ax, uy = y1[s] - ay, l = hypot(ux, uy), e = hw + 1;
        if (l < 1e-9) continue;
        ux /= l; uy /= l;
        int steep = fabs(uy) > fabs(ux); double c = steep ? fabs(uy) : fabs(ux);
        double lo = (steep ? fmin(ay, y1[s]) : fmin(ax, x1[s])) - e, hi = (steep ? fmax(ay, y1[s]) : fmax(ax, x1[s])) + e;
        int m0 = fmax(0, floor(lo)), m1 = fmin((steep ? h : w) - 1, ceil(hi));
        for (int m = m0; m <= m1; m++) {
            double k = steep ? ax + (m + .5 - ay) * ux / uy : ay + (m + .5 - ax) * uy / ux, d = e / c;
            int a = fmax(0, floor(k - d)), b = fmin((steep ? w : h) - 1, ceil(k + d));
            for (int o = a; o <= b; o++) {
                double X = (steep ? o : m) + .5 - ax, Y = (steep ? m : o) + .5 - ay, t = X * ux + Y * uy, r = fabs(X * uy - Y * ux);
                double v = hw + .5 - r, z;
                if (v <= 0) continue;
                if (mode) { z = t < 0 ? -t : t > l ? t - l : 0; v = hw + .5 - hypot(r, z); if (v <= 0) continue; }   /* round ends */
                else { z = fmin(t + .5, 1) - fmax(t - l + .5, 0); if (z <= 0) continue; if (z < 1) v = fmin(v, 1) * z; }
                if (v > 1) v = 1;
                float *p = buf + (steep ? (long)m * w + o : (long)o * w + m), q = v * val[s];
                if (mode) { if (q > *p) *p = q; } else *p += q;
            }
        }
    }
}

/* Triangles with a depth buffer, orthographic. a: na attributes a vertex; a[lim] > 1 is cut away; near is large z. */
void raster(long nt, const int *t, const float *v, int na, const float *a, int lim, int w, int h, float *zb, float *out) {
    for (long s = 0; s < nt; s++) {
        const float *p = v + 3L * t[3 * s], *q = v + 3L * t[3 * s + 1], *r = v + 3L * t[3 * s + 2];
        float d = (q[0] - p[0]) * (r[1] - p[1]) - (r[0] - p[0]) * (q[1] - p[1]);
        if (!(fabsf(d) > 1e-12f)) continue;
        int i0 = fmaxf(0, floorf(fminf(p[0], fminf(q[0], r[0])) - .5f)), i1 = fminf(w - 1, ceilf(fmaxf(p[0], fmaxf(q[0], r[0])) - .5f));
        int j0 = fmaxf(0, floorf(fminf(p[1], fminf(q[1], r[1])) - .5f)), j1 = fminf(h - 1, ceilf(fmaxf(p[1], fmaxf(q[1], r[1])) - .5f));
        for (int j = j0; j <= j1; j++) for (int i = i0; i <= i1; i++) {
            float x = i + .5f, y = j + .5f;
            float b = ((x - p[0]) * (r[1] - p[1]) - (r[0] - p[0]) * (y - p[1])) / d, c = ((q[0] - p[0]) * (y - p[1]) - (x - p[0]) * (q[1] - p[1])) / d, e = 1 - b - c;
            if (b < -1e-4f || c < -1e-4f || e < -1e-4f) continue;
            float z = e * p[2] + b * q[2] + c * r[2]; long o = (long)j * w + i;
            if (z <= zb[o]) continue;
            const float *A = a + (long)na * t[3 * s], *B = a + (long)na * t[3 * s + 1], *C = a + (long)na * t[3 * s + 2];
            if (lim >= 0 && e * A[lim] + b * B[lim] + c * C[lim] > 1) continue;
            zb[o] = z;
            for (int k = 0; k < na; k++) out[na * o + k] = e * A[k] + b * B[k] + c * C[k];
        }
    }
}

/* Line integral convolution: the mean of a noise along the streamline through each pixel. */
void lic(int w, int h, const float *u, const float *v, const float *noise, int reach, float *out) {
    for (int j = 0; j < h; j++) for (int i = 0; i < w; i++) {
        double s = 0, g = 0;
        for (int d = -1; d < 2; d += 2) {
            double x = i + .5, y = j + .5;
            for (int k = 0; k < reach; k++) {
                int a = floor(x), b = floor(y); if (a < 0 || b < 0 || a >= w || b >= h) break;
                long c = (long)b * w + a; double e = .5 * (1 + cos(PI * k / reach)); s += e * noise[c]; g += e;
                double m = x + .5 * d * u[c], n = y + .5 * d * v[c]; int p = floor(m), q = floor(n);
                if (p < 0 || q < 0 || p >= w || q >= h) break;
                c = (long)q * w + p; x += d * u[c]; y += d * v[c];
            }
        }
        out[(long)j * w + i] = s / g;
    }
}

/* Limit set of a two-generator group a, b, A, B, by depth first search on the words (Mumford, Series and Wright, chap. 8).
   gen: the four matrices; fix: three fixed points of cyclic commutators for each last letter. Points in tree order. */
typedef struct { double r, i; } C;
static C cm(C a, C b) { C z = {a.r * b.r - a.i * b.i, a.r * b.i + a.i * b.r}; return z; }
static C ca(C a, C b) { C z = {a.r + b.r, a.i + b.i}; return z; }
static C cd(C a, C b) { double q = b.r * b.r + b.i * b.i; C z = {(a.r * b.r + a.i * b.i) / q, (a.i * b.r - a.r * b.i) / q}; return z; }
static C G[4][4], F[4][3]; static long made, room; static double eps, *P; static unsigned char *L; static int deep;
static C ap(const C *m, C z) { return cd(ca(cm(m[0], z), m[1]), ca(cm(m[2], z), m[3])); }
static void word(const C *m, int last, int level, int first) {
    if (made >= room) return;
    C z[3]; for (int k = 0; k < 3; k++) z[k] = ap(m, F[last][k]);
    if (level >= deep || (hypot(z[0].r - z[1].r, z[0].i - z[1].i) < eps && hypot(z[1].r - z[2].r, z[1].i - z[2].i) < eps)) {
        for (int k = 0; k < 3 && made < room; k++, made++) { P[2 * made] = z[k].r; P[2 * made + 1] = z[k].i; L[made] = first; }
        return;
    }
    for (int k = 1; k >= -1; k--) {
        int g = (last + k + 4) % 4; C n[4];
        for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++) n[2 * i + j] = ca(cm(m[2 * i], G[g][j]), cm(m[2 * i + 1], G[g][2 + j]));
        word(n, g, level + 1, first);
    }
}
long limitset(const double *gen, const double *fix, double e, int depth, long max, double *pts, unsigned char *letter) {
    memcpy(G, gen, sizeof G); memcpy(F, fix, sizeof F); made = 0; room = max; eps = e; P = pts; L = letter; deep = depth;
    for (int k = 3; k >= 0; k--) word(G[k], k, 1, k);
    return made;
}
"""
_LIB = None


def lib():
    """The compiled kernels, built once a run."""
    global _LIB
    if _LIB is None:
        d = Path(tempfile.mkdtemp(prefix="mordicus-images-"))
        (d / "k.c").write_text(KERNELS)
        subprocess.run(["cc", "-O3", "-shared", "-fPIC", "-o", str(d / "k.so"), str(d / "k.c"), "-lm"], check=True)
        _LIB = ctypes.CDLL(str(d / "k.so"))
        _LIB.limitset.restype = ctypes.c_long
        for f in (d / "k.c", d / "k.so"):
            f.unlink()
        d.rmdir()
    return _LIB


def call(name, *args):
    """Call a kernel: arrays by address, float as double, int as int; a tuple ('l', n) is a long, ('f', x) a float."""
    kinds = {"l": ctypes.c_long, "f": ctypes.c_float, "u": ctypes.c_uint64}
    conv = []
    for a in args:
        if isinstance(a, np.ndarray):
            assert a.flags.c_contiguous
            conv.append(a.ctypes.data_as(ctypes.c_void_p))
        elif isinstance(a, tuple):
            conv.append(kinds[a[0]](a[1]))
        elif isinstance(a, (float, np.floating)):
            conv.append(ctypes.c_double(a))
        else:
            conv.append(ctypes.c_int(int(a)))
    return getattr(lib(), name)(*conv)


# ---------------------------------------------------------------- colour and files
CUSTOM = {   # monotone in lightness
    "ocean": "#03060f #0a1f3d #12406b #1f6a94 #4c9bb8 #9cc9d6 #f2f7f5",
    "braise": "#050308 #2a0a1e #6a1423 #b23a1e #e8842a #f8c763 #fff6d8",
    "ambre": "#07070c #1d1a2b #4a3040 #8a4f3f #c98345 #ecc070 #fff3d0",
    "froid": "#0a0c12 #0b213b #123e6a #215f98 #4488c0 #86b9e2",
    "chaud": "#0a0c12 #391a10 #7d3510 #c86a1c #f2b055 #fff3da",
    "encre": "#04060c #131c33 #2b3a5c #56678a #8f9ab0 #c9c9cc #fbf6ea",
}


def colour(t, name):
    """Map t in [0, 1] to sRGB floats, with linear interpolation between the entries of the map."""
    if name in CUSTOM:
        stops = np.array([[int(c[i:i + 2], 16) / 255 for i in (1, 3, 5)] for c in CUSTOM[name].split()])
    else:
        stops = matplotlib.colormaps[name](np.linspace(0, 1, 256))[:, :3]
    x = np.clip(np.nan_to_num(np.asarray(t, dtype=np.float32)), 0, 1) * (len(stops) - 1)
    i = np.minimum(x.astype(np.int32), len(stops) - 2)
    f = (x - i)[..., None]
    s = stops.astype(np.float32)
    return s[i] * (1 - f) + s[i + 1] * f


def signed(t):
    """A signed quantity from -1 to 1: lightness gives its size, dark at zero; blue and dimmer under it, amber and brighter above it."""
    t = np.asarray(t, np.float32)
    return np.where(t[..., None] < 0, colour(-t, "froid"), colour(t, "chaud"))


def shrink(a, k):
    """Mean over k x k blocks."""
    h, w = a.shape[0] // k * k, a.shape[1] // k * k
    a = a[:h, :w]
    return a.reshape(h // k, k, w // k, k, *a.shape[2:]).mean(axis=(1, 3))


def equalise(v, mask=None, bins=4096):
    """Rank of each value among the pixels of the mask, from 0 to 1: every shade gets the same area."""
    w = v[mask] if mask is not None else v.ravel()
    hist, edges = np.histogram(w, bins)
    return np.interp(v, edges[1:], np.cumsum(hist) / w.size)


HEAVY = {"disque-de-poincare": 172_000, "racines-de-polynomes": 165_000,
         "pendule-magnetique": 160_000, "sommes-de-gauss": 150_000, "papillon-de-lorenz": 160_000}


def save(name, rgb, out=None):
    """Write the WebP at the best quality under the size limit; under quality 62 the picture is made smaller instead."""
    img = Image.fromarray((np.clip(rgb, 0, 1) * 255 + .5).astype(np.uint8))
    path, limit = (out or OUT) / f"{name}.webp", HEAVY.get(name, 130_000)
    for width in (img.width, 1080, 1000, 900, 800, 720):
        if width > img.width:
            continue
        im = img if width == img.width else img.resize((width, round(img.height * width / img.width)), Image.LANCZOS)
        lo, hi, best = 62, 92, None
        while lo <= hi:
            q = (lo + hi) // 2
            b = io.BytesIO()
            im.save(b, "WEBP", quality=q, method=6)
            if b.tell() <= limit:
                best, lo = (q, b.getvalue()), q + 1
            else:
                hi = q - 1
        if best:
            path.write_bytes(best[1])
            return f"{im.width} x {im.height}, quality {best[0]}, {len(best[1]) / 1000:.0f} kB"
    raise SystemExit(f"{name}: too heavy at every width")


def lines(x, y, w, h, half=.7, value=1.0, peak=False):
    """One polyline, NaN lifts the pen: brightness added, or the brightest kept with peak=True."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    val = np.broadcast_to(np.asarray(value, np.float32), x.shape)
    ok = np.isfinite(x[:-1] + x[1:] + y[:-1] + y[1:])
    buf = np.zeros((h, w), np.float32)
    call("segments", ("l", int(ok.sum())), *(np.ascontiguousarray(a[ok]) for a in (x[:-1], y[:-1], x[1:], y[1:])),
         np.ascontiguousarray(val[:-1][ok]), float(half), int(peak), w, h, buf)
    return buf


# ---------------------------------------------------------------- fractals
def escape(kind, w, h, cx, cy, width, nmax, c=0j):
    mu, de, low = (np.zeros((h, w), np.float32) for _ in range(3))
    d = width / w
    call("escape", kind, w, h, cx - width / 2, cy + d * h / 2, d, -d, float(c.real), float(c.imag), nmax, mu, de, low)
    return mu, de / d, low


@picture("ensemble-de-mandelbrot")
def mandelbrot():
    mu, de, low = escape(0, 2400, 1600, -.72, 0., 3.5, 3000)
    out = mu >= 0                                               # the scale is long enough to keep the outside violet: only the set is black
    t = np.where(out, 1 - np.clip(np.log1p(de) / np.log(6000), 0, 1), 0)
    rgb = colour(t ** 1.35, "inferno")
    rgb[~out] = colour(.08 * np.clip(low[~out], 0, 1), "inferno")
    return shrink(rgb, 2)


@picture("detail-de-mandelbrot")
def seahorses():
    mu, de, _ = escape(0, 2400, 1600, -.7436438, .1318259, .00012, 20_000)
    t = 1 - np.clip(np.log1p(de) / np.log(260), 0, 1)
    return shrink(colour(np.where(mu >= 0, t ** 1.2, 0), "braise"), 2)


@picture("ensemble-de-julia")
def julia():
    mu, de, low = escape(1, 2400, 1500, 0., 0., 3.24, 4000, -.7269 + .1889j)
    t = equalise(np.log(np.maximum(mu, 1)), mu >= 0)
    glow = 1 - np.clip(np.log1p(de) / np.log(500), 0, 1)
    return shrink(colour(np.where(mu >= 0, .25 * t + .75 * glow ** 1.2, 0), "ocean"), 2)


@picture("bassins-de-newton")
def newton():
    w, h, d = 2400, 1600, 4.2 / 2400
    basin, steps = np.zeros((h, w), np.uint8), np.zeros((h, w), np.float32)
    call("newton", w, h, -2.1, d * h / 2, d, -d, basin, steps)
    s = np.clip((steps - 1.5) / 11, 0, 1) ** .7
    # three bands of lightness that never meet: dark blue, orange, pale yellow
    a, b = np.array([[.02, .12, .33], [.93, .47, .13], [1, .95, .74]]), np.array([[.05, .30, .58], [.55, .22, .10], [.86, .74, .46]])
    rgb = a[basin] * (1 - s[..., None]) + b[basin] * s[..., None]
    return shrink(rgb, 2)


@picture("navire-en-feu")
def ship():
    w, h = 2400, 1840
    mu, _, _ = escape(2, w, h, -1.7615, -.0385, .118, 10_000)
    mu = mu[::-1]
    t = equalise(np.log(np.maximum(mu, 1)), mu >= 0)
    return shrink(colour(np.where(mu >= 0, .04 + .96 * t ** 1.5, 0), "inferno"), 2)


@picture("buddhabrot")
def buddhabrot():
    w = h = 1000
    call("seed", ("u", 11))
    total = np.zeros((h, w), np.float32)
    for nmin, nmax, samples, weight in ((20, 200, 20_000_000, .5), (200, 4000, 40_000_000, .5)):
        hist = np.zeros((h, w), np.uint32)
        call("buddha", w, h, 0., -.35, 2.75 / w, ("l", samples), nmin, nmax, hist)
        a = ndimage.gaussian_filter(hist.astype(np.float32), .6)
        total += weight * np.clip(a / np.percentile(a, 99.8), 0, 1) ** .62
    return colour(total, "encre")


@picture("suite-logistique")
def logistic():
    w, h, r0, r1 = 2400, 1600, 3.4, 4.
    hist = np.zeros((h, w), np.float32)
    rng = np.random.default_rng(3)
    r = r0 + (r1 - r0) * (np.arange(w) + .5) / w
    x = rng.random((60, w))
    col = np.broadcast_to(np.arange(w), x.shape)
    for n in range(3000):
        x = r * x * (1 - x)
        if n >= 1000:
            j = np.minimum(((1 - x) * h).astype(np.int64), h - 1)
            hist += np.bincount((j * w + col).ravel(), minlength=w * h).reshape(h, w)
    p = ndimage.gaussian_filter(shrink(hist, 2) / 480_000, (.9, .5))
    t = np.clip(np.log1p(p * 9000) / np.log1p(.03 * 9000), 0, 1) ** .8
    return colour(t, "inferno")


# ---------------------------------------------------------------- dynamical systems
def rk4(f, s, dt):
    a = f(s); b = f(s + .5 * dt * a); c = f(s + .5 * dt * b)
    return s + dt / 6 * (a + 2 * b + 2 * c + f(s + dt * c))


def lorenz_field(s):
    x, y, z = s
    return np.array([10 * (y - x), x * (28 - z) - y, x * y - 8 / 3 * z])


@picture("papillon-de-lorenz")
def lorenz():
    w, h, scale = 2200, 1320, 2200 / 60.5                      # both wings whole; heights drawn at three quarters
    rng = np.random.default_rng(5)
    s = rng.normal(0, 1, (3, 24)) + np.array([[0], [0], [25.]])
    dt, turn = .004, np.deg2rad(38)
    path = []
    for n in range(17_000):
        s = rk4(lorenz_field, s, dt)
        if n > 2000:
            path.append(s[[0, 1, 2]].copy())
    p = np.array(path)                                          # time, axis, run
    u = p[:, 0] * np.cos(turn) + p[:, 1] * np.sin(turn)         # turned about the vertical axis
    speed = np.linalg.norm(np.diff(p, axis=0, append=p[-1:]), axis=1) / dt
    buf = np.zeros((h, w), np.float32)
    for k in range(p.shape[2]):
        buf += lines(w / 2 + (u[:, k] + .35) * scale, h / 2 - (p[:, 2, k] - 24.73) * scale * .75, w, h, .55, 1 / (12 + speed[:, k]))
    b = shrink(buf, 2)
    return colour(np.clip(b / np.percentile(b, 99.7), 0, 1) ** .5, "ocean")


MAGNET = dict(wm=.5, gm=.2, km=1., hm=.25)


def magnet_pass(wm, gm, km, hm):
    """Energy of the lowest pass between two magnets: the saddle on the axis at 180 degrees from the first magnet."""
    x = np.linspace(-1, 0, 200_001)
    e = .5 * wm * x * x
    for mx, my in ((1, 0), (-.5, math.sqrt(.75)), (-.5, -math.sqrt(.75))):
        e = e - km / np.sqrt((mx - x) ** 2 + my ** 2 + hm ** 2)
    inner = e[1:-1]
    return min(inner[(inner >= e[:-2]) & (inner >= e[2:])].min(initial=1e9), inner[(inner <= e[:-2]) & (inner <= e[2:])].min(initial=1e9))


def magnets(w, h, width, dt, tmax=120., cy=0.):
    basin, t, d = np.zeros((h, w), np.uint8), np.zeros((h, w), np.float32), width / w
    call("magnets", MAGNET["wm"], MAGNET["gm"], MAGNET["km"], MAGNET["hm"], dt, tmax, magnet_pass(**MAGNET), w, h,
         -width / 2, cy - d * h / 2, d, d, basin, t)
    return basin, t


@picture("pendule-magnetique")
def magnetic():
    basin, t = magnets(1400, 1000, 7.0, .02)
    s = np.clip(t / 26, 0, 1)
    a, b = np.array([[.05, .13, .34], [.92, .50, .16], [1, .96, .80]]), np.array([[.01, .02, .06], [.42, .13, .06], [.72, .62, .42]])
    return a[basin] * (1 - s[..., None]) + b[basin] * s[..., None]


@picture("pendule-double")
def double_pendulum():
    n = 1000
    t = np.zeros((n, n), np.float32)
    call("flips", n, n, .02, 120., t)
    v = np.where(t > 0, 1 - np.clip(np.log(np.maximum(t, 1.5) / 1.5) / np.log(80), 0, 1), 0)
    return colour(.05 * (t == -1) + (t > 0) * (.08 + .92 * v ** 1.1), "inferno")


def pendulum_flow(q, p, t, n):
    """Störmer-Verlet for q'' = -sin q: order 2, and it preserves area exactly."""
    d = t / n if n else 0
    for _ in range(n):
        p = p - d / 2 * np.sin(q); q = q + d * p; p = p - d / 2 * np.sin(q)
    return q, p


@picture("liouville-pendule")
def liouville():
    from PIL import ImageDraw
    w, h, left, span = 2400, 1264, -3.55, 12.4
    s = span / w; top = h * s / 2                               # the same scale both ways: a disc is a disc
    X, Y = np.meshgrid(left + (np.arange(w) + .5) * s, top - (np.arange(h) + .5) * s)
    e = Y * Y / 2 - np.cos(X)
    grad = np.hypot(np.sin(X), Y) * s
    veil = np.zeros_like(e)
    for c in np.concatenate([np.linspace(-.8, .7, 5), np.arange(1.5, 8, .6)]):
        veil = np.maximum(veil, .30 * np.clip(1.9 - np.abs(e - c) / grad, 0, 1))
    veil = np.maximum(veil, .62 * np.clip(3.0 - np.abs(e - 1) / np.maximum(grad, 1e-9), 0, 1))
    rgb = colour(.10 + .22 * np.clip((e + 1) / 6, 0, 1) + .55 * veil, "ocean")
    # the edge of one disc of states, carried by the flow, then filled
    a = np.linspace(0, 2 * np.pi, 12_000, endpoint=False)
    q0, p0 = -2.3 + .52 * np.cos(a), .92 + .52 * np.sin(a)
    for k, t in enumerate((0., 1.35, 2.5, 3.6, 4.8, 6.)):
        q, p = pendulum_flow(q0, p0, t, int(round(t / .005)))
        im = Image.new("L", (w, h), 0)
        ImageDraw.Draw(im).polygon(list(zip((q - left) / s, (top - p) / s)), fill=255)
        m = np.asarray(im, np.float32)[..., None] / 255
        rgb = rgb * (1 - m) + colour(np.full((h, w), .98 - .10 * k), "braise") * m
    return shrink(rgb, 2)


@picture("van-der-pol")
def van_der_pol():
    w, h, mu = 1200, 760, 1.5
    s = 9.2 / w
    X, Y = np.meshgrid((np.arange(w) + .5 - w / 2) * s, (h / 2 - np.arange(h) - .5) * s * 1.35)
    U, V = Y / s, -(mu * (1 - X * X) * Y - X) / (s * 1.35)
    n = np.hypot(U, V)
    rng = np.random.default_rng(2)
    noise = ndimage.gaussian_filter(rng.random((h, w)), .8).astype(np.float32)
    noise = (noise - noise.mean()) / noise.std()
    out = np.zeros((h, w), np.float32)
    call("lic", w, h, (U / n).astype(np.float32), (V / n).astype(np.float32), noise, 34, out)
    out /= out.std()
    f = lambda q: np.array([q[1], mu * (1 - q[0] ** 2) * q[1] - q[0]])
    q = np.array([2., 0.])
    for _ in range(20_000):
        q = rk4(f, q, .005)
    loop = [q]
    for _ in range(1500):
        loop.append(rk4(f, loop[-1], .005))
    lx, ly = np.array(loop).T
    line = lines(w / 2 + lx / s, h / 2 - ly / (s * 1.35), w, h, 2.6, 1., True)
    halo = ndimage.gaussian_filter(line, 14)
    speed = np.clip(np.log1p(np.hypot(Y, mu * (1 - X * X) * Y - X)) / 4.2, 0, 1)
    rgb = colour(np.clip(.12 + .42 * speed + .085 * out, 0, .75) + .25 * np.clip(halo / halo.max(), 0, 1), "ocean")
    return rgb * (1 - line[..., None]) + np.array([1, .80, .36]) * line[..., None]


@picture("application-standard")
def standard_map():
    w, h = 1200, 800
    a, b = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
    call("standard", w, h, .971635, 1.5, 1200, a, b)
    calm = np.abs(a - b) < .001
    calm = ndimage.uniform_filter(calm.astype(np.float32), 3) > .5
    lab, _ = ndimage.label(~calm)
    calm |= np.bincount(lab.ravel())[lab] < 40                  # specks of a few pixels
    return colour(np.where(calm, .26 + .72 * equalise(b, calm), .03), "inferno")


# ---------------------------------------------------------------- partial differential equations
@picture("motifs-de-turing")
def gray_scott():
    w, h = 600, 400
    rng = np.random.default_rng(4)
    f, k = .055, .062
    u0 = (1 - math.sqrt(1 - 4 * (f + k) ** 2 / f)) / 2           # the uniform mixture: stable without diffusion, unstable with it
    u, v = (a * (1 + .01 * rng.normal(size=(h, w))).astype(np.float32) for a in (np.float32(u0), np.float32((f + k) / u0)))
    call("grayscott", w, h, u, v, ("f", .32), ("f", .16), ("f", f), ("f", k), ("f", 1.), 14_000)
    z = ndimage.zoom(v, 2, order=3, mode="grid-wrap", grid_mode=True)
    gy, gx = np.gradient(ndimage.gaussian_filter(z, 1.2))
    light = np.clip(1 + 7 * (-gx - gy), .55, 1.5)
    return colour(np.clip(z / .36, 0, 1), "ambre") * light[..., None]


def wavenumbers(h, w):
    ky = sfft.fftfreq(h, 1 / h)[:, None]
    kx = sfft.rfftfreq(w, 1 / w)[None, :]
    return kx, ky


def turbulence(h, w, nu, dt, t, keep=False, real=np.float32):
    """Two-dimensional Navier-Stokes in vorticity, box 3 pi x 2 pi, Fourier with the 2/3 rule, Runge-Kutta 4, exact viscosity."""
    kx, ky = wavenumbers(h, w)
    kx = kx / 1.5
    k2 = kx ** 2 + ky ** 2; k2[0, 0] = 1
    cut = (kx < w / 3 / 1.5) & (np.abs(ky) < h / 3)
    rng = np.random.default_rng(12)
    n = 40                                                      # the same random modes at every resolution
    big = np.zeros((h, w // 2 + 1), complex)
    ph = rng.normal(size=(2 * n + 1, n + 1)) + 1j * rng.normal(size=(2 * n + 1, n + 1))
    for j in range(-n, n + 1):
        big[j, :n + 1] = ph[j + n]
    k = np.sqrt(k2)
    wh = big * k ** 3 / (1 + (k / 5.) ** 6) * np.exp(-(k / 14) ** 4) * cut
    wh[0, 0] = 0; wh[:, 0] = 0
    weight = np.where(kx > 0, 2, 1)
    wh *= w * h / math.sqrt(np.sum(weight * np.abs(wh) ** 2 / k2))   # rms speed 1
    cplx = np.result_type(real, np.complex64)
    wh = wh.astype(cplx)
    e1 = np.exp(-nu * k2 * dt / 2).astype(real)
    dt = real(dt)
    iu, iv, ix, iy = ((1j * f).astype(cplx) for f in (ky / k2, -kx / k2, -kx * cut, -ky * cut))

    def rhs(q):
        u, v, z = (sfft.irfft2(f, s=(h, w)) for f in (iu * q, iv * q, q))
        return ix * sfft.rfft2(u * z) + iy * sfft.rfft2(v * z)
    log = []
    for n in range(int(round(t / float(dt)))):
        if keep:
            c = weight * np.abs(wh.astype(complex)) ** 2 / (w * h) ** 2
            log.append((np.sum(c / k2) / 2, np.sum(c) / 2))
        a = rhs(wh); q = e1 * wh
        b = rhs(q + dt / 2 * e1 * a); c_ = rhs(q + dt / 2 * b); d = rhs(e1 * q + dt * e1 * c_)
        wh = e1 * q + dt / 6 * (e1 * e1 * a + 2 * e1 * (b + c_) + d)
    return wh, np.array(log)


def refine(wh, h, w, k):
    """Exact interpolation of a band-limited field on a grid k times finer."""
    big = np.zeros((k * h, k * w // 2 + 1), complex)
    m = h // 2
    big[:m, :w // 2] = wh[:m, :w // 2]; big[-m + 1:, :w // 2] = wh[-m + 1:, :w // 2]
    return sfft.irfft2(big, s=(k * h, k * w)) * k * k


@picture("turbulence-a-deux-dimensions")
def turbulence_picture():
    h, w = 384, 576
    wh, _ = turbulence(h, w, 5e-4, .004, 7.)
    z = refine(wh, h, w, 2)
    return colour(.5 + .5 * np.tanh(z / (1.7 * z.std())), "cividis")


def street(d, u0=.12, time=59., ahead=8.):
    """Flow past a disc of d cells at Reynolds number 180, in a box 10.4 d high; time in units of d / u0.
    The inlet, where the speed is imposed, sheds a little vorticity of its own: 8 d ahead of the disc, it no longer shows."""
    w, h, n = int((ahead + 19.5) * d), int(10.4 * d), int(time * d / u0)
    u, v, probe = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32), np.zeros(n, np.float32)
    cx, cy = ahead * d, h / 2 - .4
    call("karman", w, h, cx, cy, d / 2, u0, u0 * d / 180, n, u, v, probe)
    return u, v, probe, cx, cy


@picture("allee-de-karman")
def karman_street():
    d, u0, out = 30., .12, 1200
    u, v, _, cx, cy = street(d, u0, 47.)
    h, w = u.shape
    z = (np.gradient(v, axis=1) - np.gradient(u, axis=0)) * d / u0
    J, I = np.mgrid[:h, :w]
    wall = np.hypot(I - cx, J - cy) < d / 2 + 1.6               # differences taken across the wall mean nothing: use the next cell
    j, i = ndimage.distance_transform_edt(wall, return_distances=False, return_indices=True)
    z = ndimage.gaussian_filter(z[j, i], .8)
    k = out / (15.8 * d)                                        # the part shown: 15.8 d x 8.5 d
    X, Y = np.meshgrid(cx - 1.15 * d + (np.arange(out) + .5) / k, cy + ((np.arange(int(8.5 * d * k)) + .5) / k - 4.25 * d))
    z = ndimage.map_coordinates(z, [Y, X], order=3, mode="nearest")
    t = np.tanh(z / 1.5)
    rgb = signed(np.sign(t) * np.abs(t) ** .8)
    disc = np.clip(.5 - (np.hypot(X - cx, Y - cy) - d / 2 - .5) * k, 0, 1)[..., None]
    return rgb * (1 - disc) + np.array([.93, .93, .95]) * disc


def ginzburg_field(steps, dt):
    """A_t = A + (1 + i c1) lap A - (1 + i c2) |A|^2 A, split step: both halves are solved exactly."""
    h, w, size, c1, c2 = 320, 480, 330., 0., 1.35
    rng = np.random.default_rng(21)
    kx, ky = sfft.fftfreq(w, size / w / 2 / np.pi)[None], sfft.fftfreq(h, size / w / 2 / np.pi)[:, None]
    k2 = kx ** 2 + ky ** 2
    a = sfft.ifft2((rng.normal(size=(h, w)) + 1j * rng.normal(size=(h, w))) * np.exp(-k2 * 40) * 60).astype(np.complex64)
    lin = np.exp((1 - (1 + 1j * c1) * k2) * dt).astype(np.complex64)

    def react(a, dt):                                           # A_t = -(1 + i c2) |A|^2 A
        q = 1 + 2 * dt * (a.real ** 2 + a.imag ** 2)
        return a * np.exp(-(.5 + .5j * c2) * np.log(q)).astype(np.complex64)
    a = react(a, np.float32(dt / 2))
    for n in range(steps):
        a = react(sfft.ifft2(lin * sfft.fft2(a)), np.float32(dt if n < steps - 1 else dt / 2))
    return a


@picture("spirales-de-ginzburg-landau")
def ginzburg_landau():
    a = ginzburg_field(8000, .025)
    h, w = a.shape
    big = np.zeros((3 * h, 3 * w), complex); f = sfft.fft2(a)
    for r in (slice(0, h // 2), slice(-h // 2 + 1, None)):
        for c in (slice(0, w // 2), slice(-w // 2 + 1, None)):
            big[r, c] = f[r, c]
    z = (sfft.ifft2(big) * 9)[80:880, 120:1320]
    return colour(.5 + .5 * z.real / 1.02, "inferno")


def kdv(n, dt, t, frames):
    """u_t + u u_x + d^2 u_xxx = 0, period 2, u(x, 0) = cos(pi x), d = 0.022: Fourier, exact dispersion, Runge-Kutta 4."""
    x = 2 * np.arange(n) / n
    k = np.pi * sfft.rfftfreq(n, 1 / n)
    cut = k < np.pi * n / 3
    v = sfft.rfft(np.cos(np.pi * x))
    steps = int(round(t / dt)); every = steps // frames
    e = np.exp(1j * k ** 3 * .022 ** 2 * dt / 2)
    g = -.5j * k * cut
    rhs = lambda q: g * sfft.rfft(sfft.irfft(q, n) ** 2)
    out = [sfft.irfft(v, n)]
    for s in range(steps):
        a = rhs(v); q = e * v
        b = rhs(q + dt / 2 * e * a); c = rhs(q + dt / 2 * b); d = rhs(e * q + dt * e * c)
        v = e * q + dt / 6 * (e * e * a + 2 * e * (b + c) + d)
        if (s + 1) % every == 0:
            out.append(sfft.irfft(v, n))
    return x, np.array(out)


@picture("solitons-de-korteweg")
def solitons():
    x, u = kdv(384, 1e-4, 3.2, 800)
    u = u[::-1]                                                 # time goes up
    f = sfft.rfft(u, axis=1)
    z = sfft.irfft(f, 1200, axis=1) * 1200 / 384
    z = np.roll(z[:800], 370, axis=1)                           # the right edge joins the left one: turned to show the first bump whole
    return colour(np.clip((z + 1.05) / 3.6, 0, 1), "magma")


def packet(n, dt, t, frames, k0=1.35, v0=1., width=2.2, sigma=9., half=130., start=-48.):
    """i psi_t = -psi_xx / 2 + V psi, split step in Fourier. Barrier of height v0 and given width, centred on 0."""
    x = 2 * half * (np.arange(n) - n / 2) / n
    k = 2 * np.pi * sfft.fftfreq(n, 2 * half / n)
    psi = (2 * np.pi * sigma ** 2) ** -.25 * np.exp(-((x - start) / 2 / sigma) ** 2 + 1j * k0 * x)
    step = 2 * half / n                                         # cells cut by an edge count for their share
    v = v0 * np.clip((width / 2 - np.abs(x)) / step + .5, 0, 1)
    pot, kin = np.exp(-1j * v * dt / 2), np.exp(-.5j * k ** 2 * dt)
    steps = int(round(t / dt)); every = steps // frames
    out = [psi]
    for s in range(steps):
        psi = pot * sfft.ifft(kin * sfft.fft(pot * psi))
        if (s + 1) % every == 0:
            out.append(psi)
    return x, np.array(out)


@picture("paquet-d-ondes-et-barriere")
def tunnel():
    x, psi = packet(4096, .02, 76., 760)
    keep = np.abs(x) < 62
    rho = np.abs(psi[:760, keep]) ** 2
    rho = ndimage.zoom(rho[::-1], (1, 1200 / keep.sum()), order=3)
    rgb = colour((np.clip(rho, 0, None) / rho.max() * 1.15) ** .55, "inferno")
    xs = np.linspace(-62, 62, rgb.shape[1])
    wall = np.clip((1.1 - np.abs(xs)) * 9 + .5, 0, 1)[None, :, None]
    return rgb * (1 - .30 * wall) + .30 * wall * np.array([.62, .74, .86])


# ---------------------------------------------------------------- vibrations and orbitals
def free_plate(nu, n):
    """Square plate with free edges, side 2: Ritz method on products of Legendre polynomials, degree < n.
    Returns the numbers omega a^2 sqrt(rho h / D), a the side, and the coefficients [i, j] of each mode."""
    L = np.polynomial.legendre
    x, g = L.leggauss(n + 4)
    norm = np.sqrt(np.arange(n) + .5)
    d = [np.array([L.legval(x, L.legder(np.eye(n)[i] * norm[i], m) if m else np.eye(n)[i] * norm[i]) for i in range(n)]) for m in range(3)]
    i = lambda a, b: (d[a] * g) @ d[b].T
    one, A, B, C = np.eye(n), i(2, 2), i(2, 0), i(1, 1)
    K = np.kron(A, one) + np.kron(one, A) + nu * (np.kron(B, B.T) + np.kron(B.T, B)) + 2 * (1 - nu) * np.kron(C, C)
    val, vec = np.linalg.eigh((K + K.T) / 2)
    return 4 * np.sqrt(np.clip(val, 0, None)), vec.T.reshape(-1, n, n) * norm[:, None] * norm[None, :]


def chladni_modes():
    """Six modes that a loudspeaker under the centre excites: even in x and y, unchanged when x and y are swapped."""
    val, modes = free_plate(.225, 26)
    ok = [(v, c) for v, c in zip(val, modes) if v > 1 and abs(c[1::2]).max() < 1e-6 and abs(c[:, 1::2]).max() < 1e-6 and abs(c - c.T).max() < 1e-6 * abs(c).max()]
    return zip(*[ok[k] for k in (4, 6, 8, 10, 12, 15)])


@picture("figures-de-chladni")
def chladni():
    _, modes = chladni_modes()
    P = np.polynomial.legendre.legvander((np.arange(720) + .5) / 360 - 1, 25)
    tile = 2 * 392
    rgb = np.zeros((2 * tile, 3 * tile, 3), np.float32) + np.array([.02, .02, .03], np.float32)
    for q, c in enumerate(modes):
        z = P @ c @ P.T
        z = z / np.sqrt(np.mean(z ** 2))
        gy, gx = np.gradient(z)
        sand = 1 / (1 + (z / .16) ** 4)
        plate = colour(.10 + .16 * np.clip(np.abs(z) / 2.5, 0, 1), "ocean")
        t = plate * (1 - sand[..., None]) + colour(np.full(z.shape, .93), "ambre") * sand[..., None]
        j, i = divmod(q, 3)
        rgb[j * tile + 32:j * tile + 752, i * tile + 32:i * tile + 752] = t
    return shrink(rgb, 2)


ORBITALS = (2, 1, 0, 11), (3, 2, 0, 21), (3, 1, 0, 21), (4, 2, 1, 36), (4, 3, 0, 34), (4, 1, 0, 38)       # n, l, m, half width in Bohr radii


@picture("orbitales-de-l-hydrogene")
def hydrogen():
    tile = 400
    rgb = np.zeros((2 * tile, 3 * tile, 3), np.float32)
    for q, (n, l, m, size) in enumerate(ORBITALS):
        u = ((np.arange(2 * tile) + .5) / tile - 1) * size
        X, Z = np.meshgrid(u, -u)
        rho = density(n, l, m, X, Z)
        t = shrink(np.sqrt(rho / rho.max()), 2)
        j, i = divmod(q, 3)
        rgb[j * tile:(j + 1) * tile, i * tile:(i + 1) * tile] = colour(np.clip(1.25 * t, 0, 1) ** .8, "inferno")
    return rgb


def density(n, l, m, x, z):
    """|psi_nlm|^2 in a plane through the axis z, lengths in Bohr radii."""
    r = np.hypot(x, z)
    s = 2 * r / n
    R = math.sqrt((2 / n) ** 3 * math.factorial(n - l - 1) / (2 * n * math.factorial(n + l))) * np.exp(-s / 2) * s ** l * special.eval_genlaguerre(n - l - 1, 2 * l + 1, s)
    Y = math.sqrt((2 * l + 1) / 4 / np.pi * math.factorial(l - m) / math.factorial(l + m)) * special.lpmv(m, l, z / np.maximum(r, 1e-12))
    return (R * Y) ** 2


# ---------------------------------------------------------------- eigenmodes of a stadium
def stadium_modes(k0, density=6.):
    """Dirichlet modes, odd in x and in y, of the stadium |x| < 1 closed by half discs of radius 1, near the wavenumber k0.
    Scaling method (Vergini and Saraceno, 1995) on a basis of real plane waves. Returns k, coefficients, directions."""
    n = int(1.35 * k0 * (1 + np.pi / 2) / np.pi) + 14
    ang = (np.arange(n) + .5) * np.pi / 2 / n
    m = int(density * k0 * (1 + np.pi / 2) / (2 * np.pi)) + 60
    a, ga = np.polynomial.legendre.leggauss(m // 2)
    x = np.concatenate([(a + 1) / 2, 1 + np.cos((a + 1) * np.pi / 4)])
    y = np.concatenate([np.ones(m // 2), np.sin((a + 1) * np.pi / 4)])
    g = np.concatenate([ga / 2, ga * np.pi / 4])
    rn = np.concatenate([np.ones(m // 2), 1 + np.cos((a + 1) * np.pi / 4)])                   # r.n on the edge
    c, s = np.cos(ang), np.sin(ang)
    A = lambda k: np.sin(k * np.outer(x, c)) * np.sin(k * np.outer(y, s))
    dA = lambda k: (np.outer(x, c) * np.cos(k * np.outer(x, c)) * np.sin(k * np.outer(y, s))
                    + np.outer(y, s) * np.sin(k * np.outer(x, c)) * np.cos(k * np.outer(y, s)))
    W = (g / rn)[:, None]
    B, D = A(k0), dA(k0)
    F = B.T @ (W * B); G = B.T @ (W * D); G = G + G.T
    val, vec = np.linalg.eigh(F)
    keep = val > val[-1] * 1e-14
    T = vec[:, keep] / np.sqrt(val[keep])
    mu, z = np.linalg.eigh(T.T @ G @ T)
    order = np.argsort(-np.abs(mu))
    return [(k0 - 2 / mu[i], T @ z[:, i]) for i in order[:14]], (c, s), (x, y, g, rn)


def stadium_field(k, coef, trig, w, h, view):
    c, s = trig
    x = (np.arange(w) + .5 - w / 2) * view / w; y = (h / 2 - np.arange(h) - .5) * view / w
    half = (np.sin(k * np.outer(y, s)) * coef) @ np.sin(k * np.outer(x, c)).T
    X, Y = np.meshgrid(np.abs(x), np.abs(y))
    edge = np.where(X < 1, 1 - Y, 1 - np.hypot(X - 1, Y))
    return half, edge * w / view


@picture("billard-en-stade")
def stadium():
    w, h, view = 2400, 1300, 4.16
    k = 46.80
    for _ in range(3):                                          # the mode along the closed orbit in the shape of a rhombus
        modes, trig, _ = stadium_modes(k)
        k, coef = modes[0]
    z, edge = stadium_field(k, coef, trig, w, h, view)
    inside = np.clip(edge + .5, 0, 1)
    z = z / np.sqrt(np.mean(z[edge > 0] ** 2))
    rgb = signed(np.clip(z / 2.7, -1, 1)) * inside[..., None]
    rim = np.clip(3.2 - np.abs(edge), 0, 1)[..., None]
    return shrink(rgb * (1 - rim) + np.array([.80, .80, .84]) * rim, 2)


# ---------------------------------------------------------------- complex functions
def portrait(f, step=1., turn=0., start=0.):
    """Phase as a cyclic map (twilight), modulus as steps of light: each step multiplies |f| by e^step."""
    phase = (np.angle(f) / (2 * np.pi) + turn) % 1.
    mod = np.log(np.maximum(np.abs(f), 1e-300)) / step + start
    saw = mod - np.floor(mod)
    return colour(phase, "twilight") * (.62 + .46 * saw)[..., None]


@picture("zeros-et-poles")
def zeros_and_poles():
    w, h, view = 3600, 2400, 6.6
    d = view / w
    z = (np.arange(w) + .5 - w / 2) * d + 1j * ((h / 2 - np.arange(h) - .5) * d)[:, None]
    f = (z - 1.55) * (z + .2 - .95j) ** 2 / ((z + 1.75 - .35j) * (z - .25 + 1.05j) ** 3)
    return shrink(portrait(f), 3)


def zeta(s, n=64, m=12):
    """Riemann zeta by Euler-Maclaurin, and by the functional equation on the left of 1/2."""
    s = np.asarray(s, complex)
    left = s.real < .5
    t = np.where(left, 1 - s, s)
    out = np.zeros_like(t)
    for k in range(1, n):
        out += np.exp(-t * math.log(k))
    p = np.exp(-t * math.log(n))
    out += p * n / (t - 1) + p / 2
    b = special.bernoulli(2 * m)
    term = t * p / n
    for k in range(1, m + 1):
        out += b[2 * k] / math.factorial(2 * k) * term
        term = term * (t + 2 * k - 1) * (t + 2 * k) / n ** 2
    chi = np.exp(s * math.log(2 * np.pi) - math.log(np.pi) + special.loggamma(1 - s))
    r = chi * np.sin(np.pi * s / 2)
    return np.where(left, r * out, out)


@picture("zeta-de-riemann")
def zeta_picture():
    w, h, t0, t1 = 2400, 1500, 11., 35.
    d = (t1 - t0) / w
    # the imaginary part runs to the right, the real part runs up: the critical line is horizontal, one third from the top
    s = ((h / 3 - np.arange(h) - .5) * d + .5)[:, None] + 1j * (t0 + (np.arange(w) + .5) * d)
    f = np.vstack([zeta(q) for q in np.array_split(s, 10)])
    rgb = portrait(f, 1., .5, .5)
    y = np.abs(np.arange(h) + .5 - h / 3)
    line = (.75 * np.clip(2.2 - y, 0, 1))[:, None, None] * ((np.arange(w) // 14) % 2)[None, :, None]
    return shrink(rgb * (1 - line) + line, 2)


@picture("inversion-d-un-damier")
def inversion():
    w, h, k = 1200, 800, 4
    d = 3.0 / w / k
    total = np.zeros((h, w), np.float32)
    x = (np.arange(w * k) + .5 - w * k / 2) * d
    for j in range(h):                                          # one row of pixels at a time, k lines each
        y = (h * k / 2 - np.arange(j * k, j * k + k) - .5)[:, None] * d
        q = x * x + y * y
        u, v = x / q, -y / q                                    # 1/z
        c = (np.floor(u * 2) + np.floor(v * 2)) % 2
        # where a square is smaller than a pixel, its mean grey
        c = np.where(d * k * 2 / q > .8, .5, c)
        total[j] = c.reshape(k, w, k).mean(axis=(0, 2))
    r = np.hypot((np.arange(w) + .5 - w / 2) * d * k, ((h / 2 - np.arange(h) - .5) * d * k)[:, None])
    light = .35 + .65 * np.clip(r / .75, 0, 1) ** .7
    a, b = colour(np.full((h, w), .22), "ocean"), colour(np.full((h, w), .84), "ambre")
    t = total[..., None]
    return (a * (1 - t) + b * t) * (.55 + .45 * light)[..., None]


def grandma(ta, tb, sign=-1):
    """Two matrices of traces ta and tb whose commutator has trace -2 (Mumford, Series and Wright, Indra's Pearls, box 21)."""
    p, q = -ta * tb, ta * ta + tb * tb
    tab = (-p + sign * np.sqrt(p * p - 4 * q + 0j)) / 2
    z0 = (tab - 2) * tb / (tb * tab - 2 * ta + 2j * tab)
    ab = np.array([[tab / 2, (tab - 2) / (2 * z0)], [(tab + 2) * z0 / 2, tab / 2]])
    b = np.array([[(tb - 2j) / 2, tb / 2], [tb / 2, (tb + 2j) / 2]])
    a = ab @ np.linalg.inv(b)
    return a, b


def limit_set(ta, tb, eps, depth, room=6_000_000, sign=-1):
    a, b = grandma(ta, tb, sign)
    g = [a, b, np.linalg.inv(a), np.linalg.inv(b)]

    def fixed(m):                                               # the attracting fixed point
        r = np.sqrt((m[0, 0] - m[1, 1]) ** 2 + 4 * m[0, 1] * m[1, 0] + 0j)
        z = [(m[0, 0] - m[1, 1] + e * r) / (2 * m[1, 0]) for e in (1, -1)]
        return z[0] if abs(m[1, 0] * z[0] + m[1, 1]) >= abs(m[1, 0] * z[1] + m[1, 1]) else z[1]

    def prod(w):
        m = np.eye(2, dtype=complex)
        for k in w:
            m = m @ g[k % 4]
        return m
    fix = np.zeros((4, 3), complex)
    for k in range(4):                                          # cyclic permutations of the commutator that may follow letter k
        fix[k] = fixed(prod((k + 1, k + 2, k + 3, k))), fixed(g[k]), fixed(prod((k + 3, k + 2, k + 1, k)))
    pts, first = np.zeros((room, 2)), np.zeros(room, np.uint8)
    n = call("limitset", np.array(g).astype(complex).copy(), fix.copy(), float(eps), depth, ("l", room), pts, first)
    return pts[:n, 0] + 1j * pts[:n, 1], first[:n], (a, b)


@picture("ensemble-limite-de-klein")
def klein():
    w, h = 2400, 1300
    z = limit_set(1.91 + .05j, 1.91 + .05j, .0015, 80, sign=1)[0]
    z = z[np.isfinite(z)] * 1j                                  # a quarter turn, to lie along the picture
    s = w / 4.42
    gap = np.abs(np.diff(z, prepend=z[0])) > .05                # the points come in the order of the curve: join them
    x, y = w / 2 + z.real * s, h / 2 - z.imag * s
    x[gap] = np.nan
    d = ndimage.distance_transform_edt(lines(x, y, w, h, .5, 1., True) < .5)
    return shrink(colour((1 - np.clip(np.log1p(d) / np.log(260), 0, 1)) ** 1.25, "inferno"), 2)


@picture("racines-de-polynomes")
def littlewood():
    deg, w, h, view, cx, cy = 18, 2400, 1500, 1.5, .78, .62
    hist = np.zeros(w * h, np.float32)
    n = 1 << (deg - 1)
    for start in range(0, n, 8192):                             # leading coefficients +1 and +1: the other sign mirrors the picture
        bits = (np.arange(start, min(n, start + 8192))[:, None] >> np.arange(deg - 1)) & 1
        c = np.hstack([np.ones((len(bits), 1)), 2. * bits - 1])
        m = np.zeros((len(bits), deg, deg)); m[:, np.arange(1, deg), np.arange(deg - 1)] = 1
        m[:, 0] = -c
        z = np.linalg.eigvals(m).ravel()
        for q in (z, -z):
            i = np.floor((q.real - cx) / view * w + w / 2).astype(np.int64); j = np.floor(h / 2 - (q.imag - cy) / view * w).astype(np.int64)
            ok = (i >= 0) & (i < w) & (j >= 0) & (j < h)
            hist += np.bincount(j[ok] * w + i[ok], minlength=w * h)
    a = ndimage.gaussian_filter(hist.reshape(h, w), 1.5)
    a = shrink(a, 2)
    return colour(np.clip(np.log1p(a * 6) / np.log1p(6 * np.percentile(a, 99.8)), 0, 1) ** 1.1, "inferno")


# ---------------------------------------------------------------- surfaces, light and shade
def mesh(P, tone, clip=None, cyclic=False):
    """A grid of points (nu, nv, 3) as vertices, unit normals, attributes and triangles; clip > 1 is cut away."""
    P = np.asarray(P, np.float64)
    g = lambda a, ax: (np.roll(a, -1, ax) - np.roll(a, 1, ax)) if cyclic else np.gradient(a, axis=ax)
    n = np.cross(g(P, 0), g(P, 1))
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-300)
    a, b = P.shape[:2]
    clip = np.zeros((a, b)) if clip is None else clip
    i = np.arange(a * b).reshape(a, b)
    if cyclic:
        i = np.pad(i, ((0, 1), (0, 1)), mode="wrap")
    q = np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 3)
    return P.reshape(-1, 3), n.reshape(-1, 3), np.broadcast_to(tone, (a, b)).reshape(-1), clip.reshape(-1), q


def join(parts):
    off, out = 0, [[], [], [], [], []]
    for p in parts:
        for k in range(4):
            out[k].append(p[k])
        out[4].append(p[4] + off); off += len(p[0])
    return [np.concatenate(o) for o in out]


def frame(direction, up=(0, 0, 1)):
    """Rows: right, up, towards the viewer."""
    z = np.asarray(direction, float); z /= np.linalg.norm(z)
    up = up if abs(np.dot(up, z)) < .999 else (0, 1, 0)
    x = np.cross(up, z); x /= np.linalg.norm(x)
    return np.array([x, np.cross(z, x), z])


def render(scene, w, h, view, width, centre=(0, 0, 0), sun=(-.5, .75, .9), cmap="ambre", ground=(.03, .035, .06), sky=150, seed=1, gloss=.35, paint=None):
    """Orthographic picture: one sun with its shadow, a uniform sky seen through many shadow maps, a small highlight."""
    P, N, tone, clip, tri = scene
    tri = tri[~(clip[tri] > 1).all(1)]
    R = frame(view)
    p = (P - np.asarray(centre)) @ R.T
    n = N @ R.T
    k = 2 * w / width
    W, H = 2 * w, 2 * h
    v = np.stack([W / 2 + p[:, 0] * k, H / 2 - p[:, 1] * k, p[:, 2] * k], 1).astype(np.float32)
    att = np.column_stack([n, p, tone, clip]).astype(np.float32)
    tri = np.ascontiguousarray(tri.astype(np.int32))
    zb, out = np.full((H, W), -1e30, np.float32), np.zeros((H, W, 8), np.float32)
    call("raster", ("l", len(tri)), tri, v, 8, att, 7, W, H, zb, out)
    seen = zb > -1e29
    nn, pp, tt = out[seen][:, :3], out[seen][:, 3:6], out[seen][:, 6]
    nn = nn / np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-9)
    nn = np.where(nn[:, 2:] < 0, -nn, nn)                       # both faces are lit
    size, reach = 700, 1.02 * np.linalg.norm(p[clip <= 1], axis=1).max()
    small = np.column_stack([clip]).astype(np.float32)

    def lit(d, pp, nn):
        L = frame(d, (0, 1, 0) if abs(d[1]) < .95 else (1, 0, 0)).astype(np.float32)
        q = p @ L.T; s = size / 2 / reach
        vs = np.stack([size / 2 + q[:, 0] * s, size / 2 - q[:, 1] * s, q[:, 2] * s], 1).astype(np.float32)
        z, o = np.full((size, size), -1e30, np.float32), np.zeros((size, size, 1), np.float32)
        call("raster", ("l", len(tri)), tri, vs, 1, small, 0, size, size, z, o)
        e = (pp + nn * np.float32(2.2 / s)) @ L.T               # start a little above the surface
        i = np.clip((size / 2 + e[:, 0] * s).astype(np.int32), 0, size - 1); j = np.clip((size / 2 - e[:, 1] * s).astype(np.int32), 0, size - 1)
        return (e[:, 2] * s + .8 >= z[j, i]).astype(np.float32)
    rng = np.random.default_rng(seed)
    sun = np.asarray(sun, float) / np.linalg.norm(sun)
    nn, pp = nn.astype(np.float32), pp.astype(np.float32)
    direct = np.zeros(len(nn), np.float32)
    for _ in range(48):                                         # a sun of finite size: soft edges
        d = sun + rng.normal(0, .035, 3); d /= np.linalg.norm(d)
        direct += lit(d, pp, nn) * np.clip(nn @ d.astype(np.float32), 0, None) / 48
    # the sky varies slowly: one point in four, then a light blur that ignores the background
    few = seen & (np.add.outer(np.arange(H) % 2, np.arange(W) % 2) == 0)
    pick = few[seen]
    pf, nf, dim = pp[pick], nn[pick], np.zeros(int(pick.sum()), np.float32)
    g = (1 + 5 ** .5) / 2
    for m in range(sky):                                        # even directions on the sphere
        z = 1 - (2 * m + 1) / sky; a = 2 * np.pi * m / g
        d = np.array([math.sqrt(1 - z * z) * math.cos(a), z, math.sqrt(1 - z * z) * math.sin(a)])
        c = np.clip(nf @ d.astype(np.float32), 0, None) * np.float32(.65 + .35 * z)
        if c.any():
            dim += c * lit(d, pf, nf)
    A, M = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
    half_seen = seen[::2, ::2]
    A[half_seen] = dim / (sky / 4 * .8); M[half_seen] = 1
    A = ndimage.gaussian_filter(A, 1.5) / np.maximum(ndimage.gaussian_filter(M, 1.5), 1e-3)
    ambient = np.repeat(np.repeat(A, 2, 0), 2, 1)[seen]
    half = sun + np.array([0, 0, 1.]); half /= np.linalg.norm(half)
    shine = np.clip(nn @ half, 0, None) ** 60 * (direct > .3)
    if paint:                                                   # lines drawn point by point, not carried by the mesh
        tt = paint((pp @ R) + np.asarray(centre), tt)
    c = colour(tt, cmap)
    lin = (c ** 2.2) * (.95 * direct + .55 * ambient)[:, None] + gloss * shine[:, None] * .35
    rgb = np.zeros((H, W, 3), np.float32) + np.asarray(ground, np.float32) ** 2.2
    rgb[seen] = lin
    return np.clip(shrink(rgb, 2), 0, 1) ** (1 / 2.2)


@picture("surface-de-costa")
def costa():
    return render(costa_mesh(560), 1200, 960, (.62, -.70, .42), 9.9, sun=(-.45, .62, 1.0))


def weierstrass(z, terms=9):
    """Weierstrass p and zeta for the square lattice 1, i, from their q-series (q = exp(-pi), q^2 a term)."""
    q2 = math.exp(-2 * np.pi)
    turns = np.round(z.imag); z = z - 1j * turns                # the series converge fast for |Im z| <= 1/2
    n = np.arange(1, terms)
    g = n * q2 ** n / (1 - q2 ** n)
    t = np.pi * z
    eta = np.pi ** 2 / 6 - 4 * np.pi ** 2 * np.sum(g)           # half of zeta(z + 1) - zeta(z)
    cot = 1 / np.tan(t)
    ze = 2 * eta * z + np.pi * cot
    p = -2 * eta + (np.pi / np.sin(t)) ** 2
    s1 = np.zeros_like(z); s2 = np.zeros_like(z)
    for k in range(1, terms):                                   # sum over k of the images of cot and of 1/sin^2
        c = q2 ** k / (1 - q2 ** k)
        s1 = s1 + 4 * np.pi * c * np.sin(2 * np.pi * k * z)
        s2 = s2 - 8 * np.pi ** 2 * k * c * np.cos(2 * np.pi * k * z)
    return p + s2, ze + s1 - 1j * np.pi * turns


def costa_point(z):
    e1 = 6.875185818020373
    p, z0 = weierstrass(z)
    _, z1 = weierstrass(z - .5)
    _, z2 = weierstrass(z - .5j)
    u, v = z.real, z.imag
    x = .5 * np.real(-z0 + np.pi * u + np.pi ** 2 / (4 * e1) + np.pi / (2 * e1) * (z1 - z2))
    y = .5 * np.real(-1j * z0 + np.pi * v + np.pi ** 2 / (4 * e1) - np.pi / (2 * e1) * (1j * z1 - 1j * z2))
    h = math.sqrt(2 * np.pi) / 4 * np.log(np.abs((p - e1) / (p + e1)))
    return np.stack([x, y, h], -1)


def costa_mesh(n, radius=3.1):
    # finer near the three holes of the torus, where the surface goes to infinity
    a = np.linspace(0, 1, n)
    f = a - np.sin(4 * np.pi * a) / (4 * np.pi) * .96
    U, V = np.meshgrid(f + 1e-4, f + 1.3e-4, indexing="ij")
    P = costa_point(U + 1j * V)
    r = np.hypot(P[..., 0], P[..., 1])
    P = np.nan_to_num(np.clip(P, -40, 40))
    return mesh(P, .80 + .14 * np.tanh(P[..., 2] / 1.1), np.minimum(r / radius, 9))


def tube(curve, radius, tone, sides=14):
    """A tube round a closed curve (n, 3)."""
    t = np.roll(curve, -1, 0) - np.roll(curve, 1, 0); t /= np.linalg.norm(t, axis=1, keepdims=True)
    c = curve - curve.mean(0)
    n = c - (c * t).sum(1, keepdims=True) * t
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    b = np.cross(t, n)
    a = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    P = curve[:, None] + radius * (np.cos(a)[None, :, None] * n[:, None] + np.sin(a)[None, :, None] * b[:, None])
    return mesh(P, tone, cyclic=True)


@picture("surface-de-riemann")
def square_root():
    r = np.linspace(.0, 1.05, 260) ** .8
    a = np.linspace(0, 2 * np.pi, 900)
    R, A = np.meshgrid(r, a)
    w = np.sqrt(R) * np.exp(1j * A)                             # w runs once round the disc, z = w^2 twice
    z = w * w
    P = np.stack([z.real, z.imag, .95 * w.real], -1)
    tone = .86 + .10 * w.imag

    def lines_of_z(q, tone):                                    # circles |z| = 0.2, 0.4... and rays every 30 degrees
        r, a = np.hypot(q[:, 0], q[:, 1]), np.arctan2(q[:, 1], q[:, 0]) / (np.pi / 6)
        d = np.minimum(np.abs((a + .5) % 1 - .5) * np.pi / 6 * r, np.abs((r * 5 + .5) % 1 - .5) / 5)
        return tone + (.36 - tone) * np.clip((.0052 - d) / .0012 + .5, 0, 1)
    return render(mesh(P, tone, R), 1200, 960, (-.70, -.60, .48), 2.95, centre=(0, 0, .13), sun=(-.6, .75, .8), paint=lines_of_z)


@picture("mode-d-un-tambour")
def drum():
    m, n = 3, 2
    j = special.jn_zeros(m, n)[-1]
    R, A = np.meshgrid(np.linspace(0, 1, 420), np.linspace(0, 2 * np.pi, 1000))
    z = special.jv(m, j * R) * np.cos(m * (A - .35))
    P = np.stack([R * np.cos(A), R * np.sin(A), .62 * z], -1)
    tone = .5 + .5 * z / np.abs(z).max()
    a = np.linspace(0, 2 * np.pi, 700, endpoint=False)
    hoop = tube(np.stack([1.012 * np.cos(a), 1.012 * np.sin(a), 0 * a], 1), .016, .97)
    return render(join([mesh(P, .10 + .85 * tone), hoop]), 1200, 760, (.35, -.80, .72), 2.30, sun=(-.75, .7, .6), cmap="ocean", gloss=.18)


# ---------------------------------------------------------------- plane geometry
@picture("disque-de-poincare")
def poincare():
    n, k = 1080, 3
    N = n * k
    x = (np.arange(N) + .5 - N / 2) / (N / 2 * .985)
    p, q = 3, 7                                                 # triangle of angles pi/2, pi/3, pi/7; the angle pi/7 at the centre
    a, b = np.pi / q, np.pi / p
    # third side: circle orthogonal to the unit circle, centre c on the real axis, radius r
    c = math.cos(b) / math.sqrt(math.cos(b) ** 2 - math.sin(a) ** 2); r = math.sqrt(c * c - 1)
    rgb = np.zeros((n, n, 3), np.float32)
    for band in range(0, N, 360):
        z = x[None, :] + 1j * x[::-1][band:band + 360][:, None]
        rad = np.abs(z)
        w = np.where(rad < 1, z, 0)
        flips = np.zeros(z.shape, np.int32)
        for _ in range(40):
            t = np.round(np.angle(w) / (2 * a))                 # rotations: even; then the mirror of the real axis
            w = w * np.exp(-2j * a * t)
            m = w.imag < 0; w = np.where(m, w.conj(), w); flips += m
            e = w - c
            m = np.abs(e) < r
            if not m.any():
                break
            w = np.where(m, c + r * r / np.where(m, e.conj(), 1), w); flips += m
        t = np.round(np.angle(w) / (2 * a)); w = w * np.exp(-2j * a * t)
        m = w.imag < 0; w = np.where(m, w.conj(), w); flips += m
        lit = 1 - np.abs(w) / .62
        tone = np.where(flips % 2 == 0, .80 + .20 * lit, .20 + .16 * lit)
        size = (1 - rad ** 2) * N / 2                           # pixels in one unit of hyperbolic length, halved
        tone = np.where(size < 6, .50 + (tone - .50) * np.clip(size / 6, 0, 1), tone)
        c3 = colour(tone, "ambre") * (rad < 1)[..., None] + np.array([.028, .03, .045]) * (rad >= 1)[..., None]
        rgb[band // k:band // k + 360 // k] = shrink(c3.astype(np.float32), k)
    return rgb


def apollonian(limit):
    """Discs (bend, centre) of the packing that starts with bends -1, 2, 2, 3, down to the bend given."""
    root = (-1., 0j), (2., -.5 + 0j), (2., .5 + 0j)
    discs = [*root, (3., 2j / 3), (3., -2j / 3)]
    todo = [(*root, (3., 2j / 3)), (*root, (3., -2j / 3))]
    while todo:
        quad = todo.pop()                                       # the last one is the newest: each of the others has a twin
        for i in range(3):
            keep = [q for j, q in enumerate(quad) if j != i]
            old = quad[i]
            bend = 2 * sum(q[0] for q in keep) - old[0]         # Descartes, and its complex form for the centres
            z = (2 * sum(q[0] * q[1] for q in keep) - old[0] * old[1]) / bend
            if bend < limit:
                discs.append((bend, z)); todo.append((*keep, (bend, z)))
    return discs


@picture("baderne-d-apollonius")
def apollonius():
    n, k = 1080, 3
    from PIL import ImageDraw
    N = n * k
    R = N / 2 * .985
    im = Image.new("RGB", (N, N), (7, 8, 12))
    dr = ImageDraw.Draw(im)
    discs = apollonian(R / 1.1)                                 # down to about one pixel of the drawing
    # every bend is an integer, and modulo 24 only eight remainders occur: one shade each
    shade = dict(zip((2, 3, 6, 11, 14, 15, 18, 23), (.34, .52, .70, .88, .43, .97, .61, .79)))
    for bend, z in discs:
        rr, x, y = R / abs(bend), N / 2 + z.real * R, N / 2 - z.imag * R
        t = .05 if bend < 0 else shade[round(bend) % 24]
        rings = 1 if rr < 15 or bend < 0 else min(60, int(rr / 6))
        for m in range(rings):                                  # lighter towards the top left, only to set the discs apart
            f, u = 1 - m / rings, m / rings
            c = colour(np.array([t]), "ambre")[0] * (.80 + .32 * u)
            a, b, q = x - .28 * rr * u, y - .28 * rr * u, rr * f
            dr.ellipse((a - q, b - q, a + q, b + q), fill=tuple(int(255 * min(v, 1)) for v in c))
    return shrink(np.asarray(im, np.float32) / 255, k)


# ---------------------------------------------------------------- numbers
def gauss_prime_grid(a, b):
    """True where x + iy is prime, |x| <= a, |y| <= b."""
    lim = a * a + b * b + 1
    sieve = np.ones(lim, bool); sieve[:2] = False
    for i in range(2, int(lim ** .5) + 1):
        if sieve[i]:
            sieve[i * i::i] = False
    X, Y = np.meshgrid(np.arange(-a, a + 1), np.arange(-b, b + 1))
    m = np.abs(X + Y)
    return np.where((X == 0) | (Y == 0), sieve[m] & (m % 4 == 3), sieve[X * X + Y * Y])


@picture("nombres-premiers-de-gauss")
def gaussian_primes():
    cell, a, b, k = 12, 50, 33, 3
    prime = gauss_prime_grid(a, b)
    N = np.arange(-a, a + 1) ** 2 + np.arange(-b, b + 1)[:, None] ** 2
    w, h = 1200, 792
    px = (np.arange(w * k) + .5) / k / cell - w / cell / 2; py = h / cell / 2 - (np.arange(h * k) + .5) / k / cell
    i, j = np.round(px).astype(int), np.round(py).astype(int)
    r = np.hypot((px - i)[None], (py - j)[:, None])
    on = prime[np.ix_(j + b, i + a)]
    norm = np.sqrt(N[np.ix_(j + b, i + a)])
    disc = np.clip((.47 - r) * cell * k + .5, 0, 1) * on
    rgb = colour(.98 - .55 * np.clip(norm / 60, 0, 1), "inferno") * disc[..., None] + colour(np.full(r.shape, .06), "ocean") * (1 - disc[..., None])
    return shrink(rgb, k)


@picture("sommes-de-gauss")
def curlicue():
    w, h, N = 2400, 1600, 10_000
    n = np.arange(N, dtype=np.longdouble)
    z = np.exp(1j * np.pi * ((np.sqrt(np.longdouble(2)) * n * n) % 2).astype(float))
    z = np.concatenate([[0], np.cumsum(z)])
    c = (z.real.max() + z.real.min()) / 2 + .5j * (z.imag.max() + z.imag.min())
    s = min(w * .96 / np.ptp(z.real), h * .96 / np.ptp(z.imag))
    b = shrink(lines(w / 2 + (z - c).real * s, h / 2 - (z - c).imag * s, w, h, 1.0, 1.), 2)
    glow = ndimage.gaussian_filter(b, 9)
    return colour(np.clip(b / 2.1, 0, 1) ** .6 + .30 * np.clip(glow / np.percentile(glow, 99.5), 0, 1), "inferno")


# ---------------------------------------------------------------- chance
@picture("mouvement-brownien")
def brownian():
    w, h, N = 2400, 1600, 3_000_000
    rng = np.random.default_rng(35)
    p = np.cumsum(rng.normal(size=(N, 2)), axis=0)
    p -= (p.max(0) + p.min(0)) / 2
    size = p.max(0) - p.min(0)
    if size[0] < size[1]:
        p = p[:, ::-1]; size = size[::-1]
    s = min(w * .97 / size[0], h * .97 / size[1])
    x, y = w / 2 + p[:, 0] * s, h / 2 - p[:, 1] * s
    i = np.floor(y).astype(np.int64) * w + np.floor(x).astype(np.int64)
    c = np.bincount(i, minlength=w * h).reshape(h, w).astype(np.float32)
    t = np.bincount(i, weights=np.arange(N) / N, minlength=w * h).reshape(h, w)
    c, t = shrink(c, 2), shrink(t, 2)
    a = ndimage.gaussian_filter(c, .5); b = ndimage.gaussian_filter(t, .5)
    age = np.where(a > 1e-4, b / np.maximum(a, 1e-4), 0)
    rgb = colour(.30 + .70 * age, "inferno") * np.clip(np.log1p(a * 3) / 2.2, 0, 1)[..., None]
    return rgb


@picture("fonctions-de-weierstrass")
def weierstrass_curves():
    from PIL import ImageDraw
    w, h, k = 1200, 780, 2
    im = Image.new("RGB", (w * k, h * k), (6, 7, 12)); dr = ImageDraw.Draw(im)
    x = np.linspace(-1, 1, 24_000)                              # four samples a period of the last term
    rows = 15
    for r in range(rows):
        a = .20 + .50 * r / (rows - 1)                          # smooth at the back, rough in front
        y = sum(a ** n * np.cos(3. ** n * np.pi * x) for n in range(0, 9)) * (1 - a)
        base = h * k * (.30 + .60 * r / (rows - 1))
        p = list(zip((x + 1) / 2 * w * k, base - 330 * y * (.60 + .40 * r / rows)))
        t = .46 + .52 * r / (rows - 1)
        c = colour(np.array([t, .10]), "ambre")
        dr.polygon(p + [(w * k, h * k), (0, h * k)], fill=tuple(int(255 * v) for v in c[1]))
        dr.line(p, fill=tuple(int(255 * v) for v in c[0]), width=5, joint="curve")
    return shrink(np.asarray(im, np.float32) / 255, k)


# ---------------------------------------------------------------- convergence and checks against known values
@check("ensemble-de-mandelbrot")
def _():
    a, b = (escape(0, 600, 400, -.72, 0., 3.3, n)[0] for n in (3000, 30_000))
    d = (3.3 / 600) ** 2
    print(f"  area {np.sum(b < 0) * d:.4f} (published 1.5066); points that change side from 3000 to 30000 steps: {np.mean((a < 0) != (b < 0)):.1e}")


@check("detail-de-mandelbrot")
def _():
    a, b = (escape(0, 600, 400, -.7436438, .1318259, .00012, n)[0] for n in (20_000, 200_000))
    print(f"  points that change side from 20000 to 200000 steps: {np.mean((a < 0) != (b < 0)):.1e}")


@check("suite-logistique")
def _():
    x = np.full(3, .5); r = 1 + math.sqrt(6) + np.array([-1e-3, 1e-3, 5e-3])
    for _ in range(200_000):
        x = r * x * (1 - x)
    y = x.copy()
    for _ in range(2):
        y = r * y * (1 - y)
    print(f"  second doubling at 1 + sqrt 6 = {1 + math.sqrt(6):.4f}: |x(n+2) - x(n)| just below, just above: {np.abs(y - x)}")


@check("papillon-de-lorenz")
def _():
    for dt in (.004, .002):
        s = np.random.default_rng(1).normal(0, 1, (3, 400)) + np.array([[0], [0], [25.]])
        z = []
        for n in range(int(60 / dt)):
            s = rk4(lorenz_field, s, dt)
            if n * dt > 10:
                z.append((s[2].mean(), (s[2] ** 2).mean()))
        m = np.mean(z, 0)
        print(f"  dt {dt}: mean z {m[0]:.3f}, standard deviation {math.sqrt(m[1] - m[0] ** 2):.3f} (statistics only: a chaotic path itself does not converge)")


@check("pendule-magnetique")
def _():
    b = [magnets(280, 200, 7., dt) for dt in (.02, .01, .005)]
    print(f"  points that change magnet: dt .02 to .01 {np.mean(b[0][0] != b[1][0]):.2%}, .01 to .005 {np.mean(b[1][0] != b[2][0]):.2%}; not settled {np.mean(b[0][1] < 0):.2%}")
    print(f"  pass between two magnets: energy {magnet_pass(**MAGNET):.4f}; at a magnet {.5 * MAGNET['wm'] - 1 / MAGNET['hm'] - 2 / math.sqrt(3 + MAGNET['hm'] ** 2):.4f}")


@check("pendule-double")
def _():
    t = [np.zeros((200, 200), np.float32) for _ in range(3)]
    for a, dt in zip(t, (.02, .01, .005)):
        call("flips", 200, 200, dt, 120., a)
    for a, b, n in ((t[0], t[1], ".02 to .01"), (t[1], t[2], ".01 to .005")):
        ok = (a > 0) & (b > 0)
        print(f"  dt {n}: flip times that differ by more than 2 %: {np.mean(np.abs(a - b)[ok] > .02 * b[ok] + .02):.2%} of all, {np.mean((np.abs(a - b) > .02 * b + .02)[ok & (b < 12)]):.2%} of those under 12")
    print(f"  not enough energy: {np.mean(t[0] == -2):.2%}; no flip before 120: {np.mean(t[0] == -1):.2%}")


@check("liouville-pendule")
def _():
    a = np.linspace(0, 2 * np.pi, 12_000, endpoint=False)
    q0, p0 = -2.3 + .52 * np.cos(a), .92 + .52 * np.sin(a)
    area = lambda q, p: abs(np.sum(q * np.roll(p, -1) - np.roll(q, -1) * p)) / 2
    for t in (2.5, 6.2):
        q, p = pendulum_flow(q0, p0, t, int(round(t / .005))); u, v = pendulum_flow(q0, p0, t, int(round(t / .0005)))
        r = integrate.solve_ivp(lambda _, y: [y[1], -math.sin(y[0])], (0, t), [q0[0], p0[0]], rtol=1e-11, atol=1e-12).y[:, -1]
        print(f"  t {t}: area {area(q, p):.5f} (disc {np.pi * .52 ** 2:.5f}); largest shift with a step ten times smaller {np.max(np.hypot(q - u, p - v)):.1e}; one point against an independent solver {math.hypot(q[0] - r[0], p[0] - r[1]):.1e}")


@check("van-der-pol")
def _():
    mu = 1.5
    f = lambda q: np.array([q[1], mu * (1 - q[0] ** 2) * q[1] - q[0]])
    for dt in (.01, .005):
        q, t, hits, top = np.array([2., 0.]), 0., [], 0
        while len(hits) < 12:
            n = rk4(f, q, dt)
            if q[1] > 0 >= n[1]:
                hits.append(t + dt * q[1] / (q[1] - n[1])); top = n[0]
            q, t = n, t + dt
        print(f"  dt {dt}: period {np.mean(np.diff(hits[4:])):.5f}, amplitude {top:.5f}")


@check("application-standard")
def _():
    m = [np.zeros((160, 240), np.float32) for _ in range(4)]
    call("standard", 240, 160, .971635, 1.5, 1200, m[0], m[1]); call("standard", 240, 160, .971635, 1.5, 6000, m[2], m[3])
    calm, longer = np.abs(m[0] - m[1]) < .001, np.abs(m[2] - m[3]) < .001
    print(f"  regular orbits: {np.mean(calm):.1%} of the points after 2 x 1200 steps, {np.mean(longer):.1%} after 2 x 6000; for the points regular in both, median change of the mean {np.median(np.abs(m[1] - m[3])[calm & longer]):.1e}")


@check("motifs-de-turing")
def _():
    f, k = .055, .062
    u = (1 - math.sqrt(1 - 4 * (f + k) ** 2 / f)) / 2; v = (f + k) / u
    J = np.array([[-v * v - f, -2 * u * v], [v * v, 2 * u * v - f - k]])
    q = np.linspace(0, 1, 2001); g = np.array([np.linalg.eigvals(J - np.diag([.32, .16]) * z * z).real.max() for z in q])
    print(f"  uniform mixture u = {u:.4f}, v = {v:.4f}: growth rate {g[0]:+.5f} without diffusion, up to {g.max():+.5f} with it, for a spacing of {2 * np.pi / q[g.argmax()]:.1f} cells")
    start = np.random.default_rng(1).normal(size=(2, 100, 100))
    for s, dt in ((1, 1.), (2, .25)):
        n = 200 * s                                             # the same smooth start on both grids
        y = [np.float32(m) * (1 + .1 * ndimage.zoom(z, 2 * s, order=3, mode="grid-wrap", grid_mode=True)).astype(np.float32) for m, z in zip((u, v), start * .2)]
        call("grayscott", n, n, *y, ("f", .32 * s * s * dt), ("f", .16 * s * s * dt), ("f", f), ("f", k), ("f", dt), int(9000 / dt))
        p = np.abs(sfft.fft2(y[1] - y[1].mean())) ** 2; r = np.hypot(*np.meshgrid(sfft.fftfreq(n, 1 / s), sfft.fftfreq(n, 1 / s)))
        print(f"  grid x {s}, dt {dt}: spacing {np.sum(p) / np.sum(p * r):.2f} cells of the first grid, mean of v {y[1].mean():.4f}")


@check("turbulence-a-deux-dimensions")
def _():
    nu, dt = 5e-4, .004
    wh, log = turbulence(384, 576, nu, dt, .8, keep=True)
    e, z = log.T
    print(f"  energy {e[0]:.4f}, enstrophy {z[0]:.1f}; lost energy {e[0] - e[-1]:.5e}, 2 nu x enstrophy summed {2 * nu * integrate.trapezoid(z, dx=dt):.5e}")
    a = sfft.irfft2(turbulence(384, 576, nu, .004, .8)[0], s=(384, 576)); b = sfft.irfft2(turbulence(384, 576, nu, .002, .8, real=np.float64)[0], s=(384, 576))
    c = sfft.irfft2(turbulence(576, 864, nu, .0025, .8)[0], s=(576, 864))[::3, ::3]
    d = sfft.irfft2(turbulence(256, 384, nu, .006, 7.)[0], s=(256, 384)); e = sfft.irfft2(turbulence(384, 576, nu, .004, 7.)[0], s=(384, 576))
    print(f"  t = 7, from a grid 1.5 times coarser to that of the picture: relative change {np.std(d[::2, ::2] - e[::3, ::3]) / np.std(e):.1e}, correlation {np.corrcoef(d[::2, ::2].ravel(), e[::3, ::3].ravel())[0, 1]:.4f}")
    print(f"  t = .8, relative change of the vorticity: half step and double precision {np.std(a - b) / np.std(b):.1e}; grid x 1.5 {np.std(a[::2, ::2] - c) / np.std(c):.1e}")


@check("allee-de-karman")
def _():
    for d, u0 in ((20., .12), (30., .12), (20., .08)):
        p = street(d, u0)[2]
        q = p[len(p) // 2:]; q = q - q.mean(); i = np.where((q[:-1] < 0) & (q[1:] >= 0))[0]
        print(f"  disc of {d:.0f} cells, speed {u0}: Strouhal number {d / u0 / np.mean(np.diff(i)):.3f} over {len(i) - 1} periods (measured at Re 180 in an open flow: .19; here the disc fills 9.6 % of the height)")


@check("spirales-de-ginzburg-landau")
def _():
    out = [ginzburg_field(steps, dt) for steps, dt in ((4000, .05), (8000, .025), (16_000, .0125))]
    r = [np.corrcoef(a.real.ravel(), out[2].real.ravel())[0, 1] for a in out[:2]]
    print(f"  t = 200, correlation with the finest step: dt .05 {r[0]:.4f}, dt .025 {r[1]:.4f}; share of the spectrum at the edge of the grid {np.sum(np.abs(sfft.fft2(out[1])[150:170]) ** 2) / np.sum(np.abs(sfft.fft2(out[1])) ** 2):.0e}")


@check("solitons-de-korteweg")
def _():
    a, b, c = kdv(384, 1e-4, 3.2, 4)[1], kdv(768, 1e-4 / 4, 3.2, 4)[1][:, ::2], kdv(384, 5e-5, 3.2, 4)[1]
    print(f"  largest change at t = 3.2: grid x 2 and step / 4 {np.abs(a - b)[-1].max():.1e}, step / 2 {np.abs(a - c)[-1].max():.1e}")
    print(f"  sum of u^2 at the start and at the end: {np.mean(a[0] ** 2):.6f} {np.mean(a[-1] ** 2):.6f}; highest crest {a.max():.3f}")


@check("paquet-d-ondes-et-barriere")
def _():
    k = np.linspace(.6, 2.1, 20_001); e = k * k / 2
    q = np.sqrt(2 * (1 - e) + 0j); T = np.real(1 / (1 + np.sinh(q * 2.2) ** 2 / (4 * e * (1 - e) + 0j)))
    g = np.exp(-2 * 81 * (k - 1.35) ** 2)
    print(f"  mean energy {1.35 ** 2 / 2:.3f} of the height; transmission from the plane waves {integrate.simpson(T * g, x=k) / integrate.simpson(g, x=k):.4f}")
    for n, dt in ((4096, .02), (8192, .01)):
        x, p = packet(n, dt, 76., 4)
        r = np.abs(p[-1]) ** 2 * (x[1] - x[0])
        print(f"  {n} points, dt {dt}: total probability {r.sum():.8f}, beyond the barrier {r[x > 1.1].sum():.4f}")


@check("figures-de-chladni")
def _():
    print("  free square plate, Poisson ratio .3, omega a^2 sqrt(rho h / D):", np.round(free_plate(.3, 22)[0][3:11], 3), "(published 13.468 19.596 24.270 34.801 34.801 61.093 61.093 63.687)")
    a, b = free_plate(.225, 26)[0], free_plate(.225, 32)[0]
    print(f"  largest relative change of the first 90 values from 26 to 32 polynomials a side: {np.max(np.abs(a[3:93] / b[3:93] - 1)):.1e}")
    print("  the six drawn:", [round(float(v), 1) for v in list(chladni_modes())[0]])


@check("orbitales-de-l-hydrogene")
def _():
    r = np.linspace(1e-6, 120, 6001); t = np.linspace(0, np.pi, 1201)
    R, A = np.meshgrid(r, t)
    for n, l, m, _ in ORBITALS:
        d = density(n, l, m, R * np.sin(A), R * np.cos(A)) * 2 * np.pi * R ** 2 * np.sin(A)
        print(f"  ({n}, {l}, {m}): total probability {integrate.simpson(integrate.simpson(d, x=r, axis=1), x=t):.6f}", end=";")
    print()


@check("billard-en-stade")
def _():
    a = 1 + np.pi / 4; k0 = 46.80
    for dens in (6., 9.):
        k = k0
        for _ in range(3):
            modes, trig, (x, y, g, rn) = stadium_modes(k, dens); k, c = modes[0]
        z, edge = stadium_field(k, c, trig, 800, 434, 4.16)
        b = (np.sin(k * np.outer(x, trig[0])) * np.sin(k * np.outer(y, trig[1]))) @ c
        print(f"  {dens:.0f} edge points a wavelength: k = {k:.6f}, field on the edge / field inside {math.sqrt(np.sum(g * b * b) / g.sum() / np.mean(z[edge > 0] ** 2)):.1e}, about number {a * k * k / 4 / np.pi - (4 + np.pi / 2) * k / 4 / np.pi:.0f} of its symmetry (Weyl)")


@check("mode-d-un-tambour")
def _():
    j = special.jn_zeros(3, 2)[-1]
    print(f"  zero {j:.5f} (tables 9.76102); frequency / lowest frequency {j / special.jn_zeros(0, 1)[0]:.3f}")


@check("zeta-de-riemann")
def _():
    print("  zeta(2), zeta(-1), zeta(0):", np.round(zeta(np.array([2, -1, 1e-9])).real, 9), "expected", round(np.pi ** 2 / 6, 9), round(-1 / 12, 9), -.5)
    print("  |zeta| at the published zeros:", ["%.0e" % v for v in np.abs(zeta(.5 + 1j * np.array([14.134725142, 21.022039639, 25.010857580, 30.424876126, 32.935061588])))])
    s = np.random.default_rng(1).uniform((-9, 11), (6, 35), (400, 2)) @ np.array([1, 1j])
    print(f"  largest relative change from 64 to 128 terms: {np.max(np.abs(zeta(s, 128, 14) / zeta(s) - 1)):.0e}")


@check("ensemble-limite-de-klein")
def _():
    from scipy.spatial import cKDTree
    a, _, (A, B) = limit_set(1.91 + .05j, 1.91 + .05j, .0015, 80, sign=1)
    b, _, _ = limit_set(1.91 + .05j, 1.91 + .05j, .00075, 160, sign=1)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    d = cKDTree(np.c_[a.real, a.imag]).query(np.c_[b.real, b.imag])[0]
    print(f"  trace of the commutator {np.trace(A @ B @ np.linalg.inv(A) @ np.linalg.inv(B)):.6f}; {len(a)} points, then {len(b)} with a threshold twice finer: none farther than {d.max():.4f} from the first set ({d.max() / 4.42 * 1200:.1f} pixel)")


@check("racines-de-polynomes")
def _():
    rng = np.random.default_rng(1); worst = 0
    for _ in range(300):
        c = np.concatenate([[1], rng.choice([-1., 1.], 18)]); z = np.roots(c)
        worst = max(worst, np.max(np.abs(np.polyval(c, z) / np.polyval(np.polyder(c), z))))
    print(f"  largest Newton correction left on a root: {worst:.0e}; all moduli lie strictly between 1/2 and 2")


@check("surface-de-costa")
def _():
    rng = np.random.default_rng(1); z = rng.uniform(.08, .42, 400) + 1j * rng.uniform(.08, .42, 400); h = 1e-3
    f = lambda a, b: costa_point(z + a * h + 1j * b * h)
    u, v = (f(1, 0) - f(-1, 0)) / 2 / h, (f(0, 1) - f(0, -1)) / 2 / h
    uu, vv, uv = (f(1, 0) - 2 * f(0, 0) + f(-1, 0)) / h ** 2, (f(0, 1) - 2 * f(0, 0) + f(0, -1)) / h ** 2, (f(1, 1) - f(1, -1) - f(-1, 1) + f(-1, -1)) / 4 / h ** 2
    n = np.cross(u, v); n /= np.linalg.norm(n, axis=1, keepdims=True)
    E, F, G = (u * u).sum(1), (u * v).sum(1), (v * v).sum(1); L, M, N = (uu * n).sum(1), (uv * n).sum(1), (vv * n).sum(1)
    H, K = (E * N - 2 * F * M + G * L) / 2 / (E * G - F * F), (L * N - M * M) / (E * G - F * F)
    print(f"  at 400 points: largest |mean curvature| / sqrt|Gauss curvature| {np.max(np.abs(H) / np.sqrt(np.abs(K))):.1e}; Gauss curvature from {K.min():.2f} to {K.max():.3f}")
    print(f"  p(1/2) = {weierstrass(np.array([.5 + 0j]))[0][0].real:.12f} (published e1 = 6.875185818020)")


@check("baderne-d-apollonius")
def _():
    d = apollonian(400.)
    b = np.array([q[0] for q in d[1:]])
    print(f"  {len(b)} discs: farthest from an integer {np.max(np.abs(b - np.round(b))):.0e}, remainders modulo 24 {sorted(set(np.round(b).astype(int) % 24))}, share of the big disc covered {np.sum(1 / b ** 2):.3f}")


@check("nombres-premiers-de-gauss")
def _():
    g = gauss_prime_grid(12, 12); bad = 0
    divides = lambda a, b: a and (b * a.conjugate()).real % abs2(a) == 0 and (b * a.conjugate()).imag % abs2(a) == 0
    abs2 = lambda z: int(z.real ** 2 + z.imag ** 2)
    for y in range(-12, 13):
        for x in range(-12, 13):
            z = complex(x, y); n = abs2(z)
            div = [complex(p, q) for p in range(-13, 14) for q in range(-13, 14) if 1 < p * p + q * q < n]
            bad += g[y + 12, x + 12] != (n > 1 and not any(divides(a, z) for a in div))
    print(f"  against trial division, 625 integers: {bad} differences")


@check("fonctions-de-weierstrass")
def _():
    print(f"  terms left out after the ninth: at most a^9 = {.70 ** 9:.3f} of the first at a = .70; their waves, 1/{3 ** 9} of the width, are under a tenth of a pixel")


def main(args):
    if "--list" in args:
        print("\n".join(PICTURES)); return
    out = OUT
    if "--out" in args:
        i = args.index("--out"); out = Path(args[i + 1]); del args[i:i + 2]
    checking = "--check" in args
    names = [a for a in args if a != "--check"] or list(CHECKS if checking else PICTURES)
    for name in names:
        t = time.time()
        if checking:
            print(name); CHECKS[name]()
        else:
            print(f"{name}: {save(name, PICTURES[name](), out)}", end="")
        print(f"  [{time.time() - t:.0f} s]", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
