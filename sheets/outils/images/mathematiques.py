#!/usr/bin/env python3
"""Compute the mathematics pictures of the picture of the day: Images/<id>.webp.

Usage:  python3 -B outils/images/mathematiques.py [--out DIR] [id ...]     compute (every picture by default)
        python3 -B outils/images/mathematiques.py --large [id ...]         twice the points each way, in Images/grand/, for the pictures in LARGE
        python3 -B outils/images/mathematiques.py --check [id ...]         convergence checks, nothing written
        python3 -B outils/images/mathematiques.py --list

Needs numpy, scipy, Pillow, matplotlib (one colour map, and contourpy for level lines) and a C compiler named cc: the loops that numpy
cannot vectorise (trajectories, escape times) are the C text KERNELS, compiled into a temporary folder.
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
import style                                                    # light on pure black: palettes, veils, threads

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
   mu: smooth count, -1 inside; de: distance to the set, in the units of the plane. */
void escape(int kind, int w, int h, double x0, double y0, double dx, double dy, double cr, double ci, int nmax,
            float *mu, float *de) {
    for (int j = 0; j < h; j++) for (int i = 0; i < w; i++) {
        double px = x0 + (i + .5) * dx, py = y0 + (j + .5) * dy;
        double ax = kind == 1 ? cr : px, ay = kind == 1 ? ci : py;
        double x = kind == 1 ? px : 0, y = kind == 1 ? py : 0, ux = kind == 1 ? 1 : 0, uy = 0;
        double ox = x, oy = y, r2 = 0; int n = 0, lap = 8, k = 0, inside = 0;
        for (; n < nmax; n++) {
            double tx = 2 * (x * ux - y * uy) + (kind == 1 ? 0 : 1), ty = 2 * (x * uy + y * ux);
            ux = tx; uy = ty;
            if (kind == 2) { x = fabs(x); y = fabs(y); }
            double nx = x * x - y * y + ax; y = 2 * x * y + ay; x = nx;
            r2 = x * x + y * y;
            if (r2 > 1e8) break;
            if (fabs(x - ox) + fabs(y - oy) < 1e-15) { inside = 1; break; }      /* periodic: inside */
            if (++k == lap) { k = 0; lap *= 2; ox = x; oy = y; }
        }
        long q = (long)j * w + i;
        if (inside || n == nmax) { mu[q] = -1; de[q] = 0; continue; }
        double r = sqrt(r2);
        mu[q] = n + 1 - log2(log(r) / log(1e4));
        de[q] = kind == 2 ? 0 : 2 * r * log(r) / hypot(ux, uy);
    }
}

/* Inside the Mandelbrot set: the period of the cycle that attracts 0, and its multiplier (the derivative along the cycle; 0 at the
   centre of a component, modulus 1 on its edge). Each time |z| is smaller than ever, the cycle of that length is sought by Newton. */
void interior(int w, int h, double x0, double y0, double dx, double dy, int nmax, const float *mu, int *period, double *lam) {
    for (int j = 0; j < h; j++) for (int i = 0; i < w; i++) {
        long o = (long)j * w + i; period[o] = 0; if (mu[o] >= 0) continue;
        double a = x0 + (i + .5) * dx, b = y0 + (j + .5) * dy, x = 0, y = 0, low = 1e9;
        for (int n = 1; n <= nmax && !period[o]; n++) {
            double t = x * x - y * y + a; y = 2 * x * y + b; x = t;
            if (x * x + y * y >= low) continue;
            low = x * x + y * y; double p = x, q = y;
            for (int m = 0; m < 60; m++) {
                double u = p, v = q, du = 1, dv = 0;
                for (int k = 0; k < n; k++) { t = 2 * (u * du - v * dv); dv = 2 * (u * dv + v * du); du = t; t = u * u - v * v + a; v = 2 * u * v + b; u = t; }
                double r = du - 1, d = r * r + dv * dv, g = u - p, k = v - q, ex = (g * r + k * dv) / d, ey = (k * r - g * dv) / d;
                p -= ex; q -= ey; if (!(ex * ex + ey * ey < 1e4)) break;
                if (ex * ex + ey * ey < 1e-24) { if (du * du + dv * dv <= 1) { period[o] = n; lam[2 * o] = du; lam[2 * o + 1] = dv; } break; }
            }
        }
    }
}

/* Newton iteration on z^3 - 1: basin 0, 1, 2 and number of steps. Near a root the error squares itself, e -> e^2 (1 + O(e)), so
   n - log2(ln(1 / e)) no longer depends on the step where one stops: a number of steps without steps. */
void newton(int w, int h, double x0, double y0, double dx, double dy, unsigned char *basin, float *steps) {
    for (int j = 0; j < h; j++) for (int i = 0; i < w; i++) {
        double x = x0 + (i + .5) * dx, y = y0 + (j + .5) * dy; int k = 0; long q = (long)j * w + i;
        for (int n = 0; n < 200; n++) {
            double best = 9;
            for (int m = 0; m < 3; m++) {
                double e = hypot(x - cos(2 * PI * m / 3), y - sin(2 * PI * m / 3));
                if (e < best) { best = e; k = m; }
            }
            if (best < 1e-5) { steps[q] = n - log2(-log(best + 1e-300)); break; }
            double a = x * x - y * y, b = 2 * x * y, d = 3 * (a * a + b * b);
            if (d == 0) { x = 1e-9; continue; }
            x = 2 * x / 3 + a / d; y = 2 * y / 3 - b / d;                 /* z - (z^3-1)/(3z^2) = 2z/3 + conj(z^2)/(3|z^2|^2) */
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

/* Magnetic pendulum above three magnets, RK4, until the energy falls under `rest`. path: the length travelled, -1 if time runs out.
   The picture is its own mirror image in the axis of the first magnet: only half of the rows are computed. */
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
void magnets(double wm, double gm, double km, double hm, double dt, double tmax, double rest, int w, int h, double d,
             unsigned char *basin, float *path) {
    WM = wm; GM = gm; KM = km; HM = hm;
    int steps = tmax / dt;
#pragma omp parallel for schedule(dynamic, 4) num_threads(2)
    for (int j = 0; j < (h + 1) / 2; j++) for (int i = 0; i < w; i++) {
        double x = (i + .5 - .5 * w) * d, y = (j + .5 - .5 * h) * d, p = 0, q = 0, l = 0, a1, b1, a2, b2, a3, b3, a4, b4; int n = 0;
        for (; n < steps; n++) {
            if (!(n & 7) && .5 * (p * p + q * q) + pot(x, y) < rest) break;
            force(x, y, p, q, &a1, &b1);
            force(x + .5 * dt * p, y + .5 * dt * q, p + .5 * dt * a1, q + .5 * dt * b1, &a2, &b2);
            force(x + .5 * dt * (p + .5 * dt * a1), y + .5 * dt * (q + .5 * dt * b1), p + .5 * dt * a2, q + .5 * dt * b2, &a3, &b3);
            force(x + dt * (p + .5 * dt * a2), y + dt * (q + .5 * dt * b2), p + dt * a3, q + dt * b3, &a4, &b4);
            l += dt * sqrt(p * p + q * q);
            x += dt * (p + dt * (a1 + a2 + a3) / 6); y += dt * (q + dt * (b1 + b2 + b3) / 6);
            p += dt * (a1 + 2 * a2 + 2 * a3 + a4) / 6; q += dt * (b1 + 2 * b2 + 2 * b3 + b4) / 6;
        }
        int k = 0; double best = 1e9; long o = (long)j * w + i, r = (long)(h - 1 - j) * w + i;
        for (int m = 0; m < 3; m++) { double e = hypot(x - MX[m], y - MY[m]); if (e < best) { best = e; k = m; } }
        basin[r] = k ? 3 - k : 0; basin[o] = k; path[o] = path[r] = n < steps ? l : -1;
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
#pragma omp parallel for schedule(dynamic, 4) num_threads(2)
    for (int j = 0; j < (h + 1) / 2; j++) for (int i = 0; i < w; i++) {
        long o = (long)j * w + i;
        double s[4] = {-PI + 2 * PI * (i + .5) / w, PI - 2 * PI * (j + .5) / h, 0, 0}, k1[4], k2[4], k3[4], k4[4], t[4];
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
    for (long o = 0, n = (long)w * h; o < n / 2; o++) time[n - 1 - o] = time[o];            /* both angles reversed: the mirror image */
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
#pragma omp parallel for schedule(static, 8) num_threads(2)
    for (int j = 0; j < (h + 1) / 2; j++) for (int i = 0; i < w; i++) {
        double x = (i + .5) / w, p = p0 - (j + .5) / h, m[2] = {0, 0}; long o = (long)j * w + i;
        for (int r = 0; r < 2; r++) for (int k = 0; k < n; k++) {
            double a = 2 * PI * x; m[r] += g[k] * cos(a);
            p -= K / (2 * PI) * sin(a); x += p; x -= floor(x);
        }
        first[o] = m[0] / sum; second[o] = m[1] / sum;
    }
    for (long o = 0, n = (long)w * h; o < n / 2; o++) { first[n - 1 - o] = first[o]; second[n - 1 - o] = second[o]; }      /* (x, p) -> (-x, -p), p0 = 3/2 */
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
        subprocess.run(["cc", "-O3", "-fopenmp", "-shared", "-fPIC", "-o", str(d / "k.so"), str(d / "k.c"), "-lm"], check=True)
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
def colour(t, name):
    """Map t in [0, 1] to sRGB floats, with linear interpolation between the entries of the map."""
    stops = matplotlib.colormaps[name](np.linspace(0, 1, 256))[:, :3]
    x = np.clip(np.nan_to_num(np.asarray(t, dtype=np.float32)), 0, 1) * (len(stops) - 1)
    i = np.minimum(x.astype(np.int32), len(stops) - 2)
    f = (x - i)[..., None]
    s = stops.astype(np.float32)
    return s[i] * (1 - f) + s[i + 1] * f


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


HEAVY = {"disque-de-poincare": 172_000, "detail-de-mandelbrot": 174_000, "racines-de-polynomes": 165_000,
         "pendule-magnetique": 160_000, "sommes-de-gauss": 150_000, "papillon-de-lorenz": 160_000, "fonctions-de-weierstrass": 176_000}


def save(name, rgb, out=None):
    """Write the WebP at the best quality under the size limit; under quality 62 the picture is made smaller instead."""
    img = Image.fromarray((style.finish(rgb) * 255 + .5).astype(np.uint8))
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
    mu, de = (np.zeros((h, w), np.float32) for _ in range(2))
    d = width / w
    call("escape", kind, w, h, cx - width / 2, cy + d * h / 2, d, -d, float(c.real), float(c.imag), nmax, mu, de)
    return mu, de / d


@picture("ensemble-de-mandelbrot")
def mandelbrot():
    """Mandelbrot's set lit from within, black outside: in each component, the multiplier of the cycle, its circles and its rays."""
    w, h, d = 2400, 1600, 3.5 / 2400
    mu, de = escape(0, w, h, -.72, 0., 3.5, 3000)
    period, lam = np.zeros((h, w), np.int32), np.zeros((h, w, 2))
    call("interior", w, h, -.72 - 1.75, d * h / 2, d, -d, 3000, mu, period, lam)
    inside, size, turn = mu < 0, np.hypot(lam[..., 0], lam[..., 1]), np.arctan2(lam[..., 1], lam[..., 0]) / 2 / np.pi
    size[inside & (period == 0)] = 1                            # too close to the edge for its cycle to be found
    slope = np.hypot(*np.gradient(size)) + 1e-9                 # the multiplier is conformal: this turns lengths in it into pixels
    net = np.zeros((h, w))
    for c in np.arange(1, 10) / 10:
        net = np.maximum(net, .5 * np.exp(-((size - c) / slope / 1.7) ** 2))
    for q in range(1, 8):                                       # the ray p/q ends where the component of q times the period is attached
        for p in range(q):
            if math.gcd(p, q) == 1:
                away = np.abs((turn - p / q + .5) % 1 - .5) * 2 * np.pi * size / slope
                net = np.maximum(net, np.exp(-(away / 2) ** 2) * (1 if q < 4 else .7) * np.clip((size - (0 if q < 4 else .3)) * 12, 0, 1))
    net *= np.clip(.03 / slope - .8, 0, 1)                      # not in the components too small for it
    light = np.where(inside, .05 + .85 * size ** 4 + 1.4 * net, 1.2 * np.exp(-(de / 1.1) ** 2))
    rgb = style.glow(np.where(inside, .38 + .56 * (1 - 1 / np.maximum(period, 1)), .93), "aube") * light[..., None]
    return style.film_response(style.bloom(shrink(rgb.astype(np.float32), 2), .12, 9), 2.4)


@picture("detail-de-mandelbrot")
def seahorses():
    """One seahorse whole, from the tail to the disc that carries it, in the valley between the two great bodies of Mandelbrot's set:
    light near the set, from violet to yellow where the escape is slow."""
    mu, de = escape(0, 2400, 1776, -.7432, .12723, .0142, 10_000)
    near = np.clip(np.log(90 / np.maximum(de, .1)) / np.log(600), 0, 1)
    slow = np.clip((np.log(np.maximum(mu, 1) / mu[mu > 0].min()) - 1) / 4, 0, 1)
    rgb = style.glow(np.where(mu >= 0, near ** 1.9 * (.40 + .66 * slow), 0), "feu")
    return style.srgb(style.bloom(shrink(rgb, 2), .06, 6))


@picture("ensemble-de-julia")
def julia():
    """A Julia set as ice blue light: brighter near the set, and brighter still where the points take longer to escape."""
    mu, de = escape(1, 2400, 1500, 0., 0., 3.24, 4000, -.7269 + .1889j)
    rank = equalise(np.log(np.maximum(mu, 1)), mu >= 0)
    near = 1 - np.clip(np.log1p(de) / np.log(500), 0, 1)
    rgb = style.glow(np.where(mu >= 0, near ** 1.6 * np.minimum(.12 + .92 * rank ** 1.3, 1), 0), "glace")
    return style.srgb(style.bloom(shrink(rgb, 2), .08, 8))


BASINS = (("#000000 #1d0a20 #3c1240 #611c5f #8a2f7c #b35397 #d387b3 #ecbdd2 #fff3f7", 1.2),       # plum, ultramarine, green, and a power for the lightness:
          ("#000000 #060d2e #0f1f5c #1c3a92 #3560c0 #6390dc #9dbdee #d2e2f9 #f8fbff", .85),      # to a colour-blind eye a slate, a blue and a grey
          (style.PALETTES["lagon"], .9))                                                         # that never meet, whatever the lightness


@picture("bassins-de-newton")
def newton():
    """The three basins of Newton's method for z^3 = 1: light on their common edge, black far from it and around each solution."""
    w, h, d = 2400, 1600, 4.2 / 2400
    basin, steps = np.zeros((h, w), np.uint8), np.zeros((h, w), np.float32)
    call("newton", w, h, -2.1, d * h / 2, d, -d, basin, steps)
    edge = (basin != np.roll(basin, 1, 0)) | (basin != np.roll(basin, 1, 1)); edge[0] = edge[:, 0] = False
    far = ndimage.distance_transform_edt(~edge) * d
    u = np.clip(1 - np.log1p(far / .05) / np.log1p(1.05 / .05), 0, 1)
    t = (u * u / (u + .08)) ** .55 / (1 + (2. ** -steps / .30) ** .7)
    rgb = np.zeros((h, w, 3), np.float32)
    for k, (gradient, power) in enumerate(BASINS):
        rgb[basin == k] = style.glow(t[basin == k] ** power, gradient)
    return style.srgb(style.bloom(shrink(rgb, 2), .06, 5))


@picture("navire-en-feu")
def ship():
    w, h = 2400, 1840
    mu, _ = escape(2, w, h, -1.7615, -.0385, .118, 10_000)
    mu = mu[::-1]
    t = equalise(np.log(np.maximum(mu, 1)), mu >= 0)
    return shrink(style.shade(np.where(mu >= 0, t ** 2.4, 0), "feu"), 2)


@picture("buddhabrot")
def buddhabrot():
    """The visits of the escaping orbits of z^2 + c, as a violet mist: the more visits, the lighter."""
    w = h = 1080
    call("seed", ("u", 11))
    total = np.zeros((h, w), np.float32)
    for nmin, nmax, samples in ((20, 200, 120_000_000), (200, 4000, 240_000_000)):
        hist = np.zeros((h, w), np.uint32)
        call("buddha", w, h, 0., -.35, 2.75 / w, ("l", samples), nmin, nmax, hist)
        a = ndimage.gaussian_filter(hist.astype(np.float32), .5)
        total += .5 * np.clip(a / np.percentile(a, 99.85), 0, 1) ** .7
    return style.shade(np.clip((total - .045) / .955, 0, 1) ** .85, "orchidee")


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
    return np.pad(style.shade(t, "feu"), ((30, 30), (0, 0), (0, 0)))      # a little black above x = 1 and under x = 0


# ---------------------------------------------------------------- dynamical systems
def rk4(f, s, dt):
    a = f(s); b = f(s + .5 * dt * a); c = f(s + .5 * dt * b)
    return s + dt / 6 * (a + 2 * b + 2 * c + f(s + dt * c))


def lorenz_field(s):
    x, y, z = s
    return np.array([10 * (y - x), x * (28 - z) - y, x * y - 8 / 3 * z])


@picture("papillon-de-lorenz")
def lorenz():
    """Sixteen paths of the Lorenz system as threads of ice blue light: white where the motion is slow, dark blue where it is fast."""
    s = np.random.default_rng(5).normal(0, 1, (3, 16)) + np.array([[0], [0], [25.]])
    dt, path = .004, []
    for n in range(12_000):
        s = rk4(lorenz_field, s, dt)
        if n >= 2000:
            path.append(s)
    p = np.array(path).transpose(2, 0, 1)                       # run, time, axis
    speed = np.linalg.norm(lorenz_field(np.moveaxis(p, -1, 0)), axis=0)
    a, centre = np.deg2rad(38), np.array([-.25, 0, 25.6])
    c = style.Canvas(style.camera(centre + 95 * np.array([math.sin(a), -math.cos(a), .10]), centre, 38.2, 1200, 850, shift=(.034, -.010)))
    z = c.cam.see(p)[1]
    c.threads(p, style.glow(.95 - .68 * np.clip(speed / 230, 0, 1), "glace") * .5, .55, near=z.min(), far=z.max(), least=.35)
    return c.picture(.95)


MAGNET = dict(wm=.5, gm=.2, km=1., hm=.25)


def magnet_pass(wm, gm, km, hm):
    """Energy of the lowest pass between two magnets: the saddle on the axis at 180 degrees from the first magnet."""
    x = np.linspace(-1, 0, 200_001)
    e = .5 * wm * x * x
    for mx, my in ((1, 0), (-.5, math.sqrt(.75)), (-.5, -math.sqrt(.75))):
        e = e - km / np.sqrt((mx - x) ** 2 + my ** 2 + hm ** 2)
    inner = e[1:-1]
    return min(inner[(inner >= e[:-2]) & (inner >= e[2:])].min(initial=1e9), inner[(inner <= e[:-2]) & (inner <= e[2:])].min(initial=1e9))


def magnets(w, h, width, dt, tmax=120.):
    """The magnet reached from each point, and the length of the path until 94 % of the energy between a pass and the bottom of a well is lost."""
    basin, path = np.zeros((h, w), np.uint8), np.zeros((h, w), np.float32)
    top, low = magnet_pass(**MAGNET), .5 * MAGNET["wm"] - MAGNET["km"] * (1 / MAGNET["hm"] + 2 / math.sqrt(3 + MAGNET["hm"] ** 2))
    call("magnets", MAGNET["wm"], MAGNET["gm"], MAGNET["km"], MAGNET["hm"], dt, tmax, low + .06 * (top - low), w, h, width / w, basin, path)
    return basin, path


THREE = ("#000000 #160b34 #35186a #5e2d9c #9060c4 #cdaeea", "#000000 #300a2a #7e1a50 #cf3f6e #f3838f #fdcfca", "#000000 #2b1820 #6c4350 #b98088 #eebdbb #fff1ee")   # violet, rose, blush: each lighter than the one before


@picture("pendule-magnetique")
def magnetic():
    """Which of three magnets catches the ball: one gradient for each, black where the way was long."""
    basin, path = magnets(2160, 1520, 7.0, .02)
    v = .84 * np.clip(1 - (np.hypot(path, 20) - 20) / (math.hypot(26.5, 20) - 20), 0, 1) ** .95       # flat above each magnet, 0 for a path of 26.5
    return shrink(np.select([(basin == m)[..., None] for m in range(3)], [style.shade(v, g) for g in THREE]), 2)


@picture("pendule-double")
def double_pendulum():
    """Time before a rod of the double pendulum passes over the top: black if at once or never, light if late."""
    n = 2000
    t = np.zeros((n, n), np.float32)
    call("flips", n, n, .02, 120., t)
    v = np.where(t > 0, np.log(np.maximum(t, 1.5) / 1.5) / np.log(80), 0)
    return style.srgb(shrink(style.glow(v, "aube"), 2))


def pendulum_flow(q, p, t, n):
    """Störmer-Verlet for q'' = -sin q: order 2, and it preserves area exactly."""
    d = t / n if n else 0
    for _ in range(n):
        p = p - d / 2 * np.sin(q); q = q + d * p; p = p - d / 2 * np.sin(q)
    return q, p


@picture("liouville-pendule")
def liouville():
    """A crowd of pendulums in the plane of angle and speed, at six instants, cream to violet, among the lines of constant energy."""
    left, span, w, h = -3.55, 12.4, 1200, 632                   # the same scale both ways: a disc is a disc
    centre = left + span / 2
    c = style.Canvas(style.camera((centre, 0, 9), (centre, 0, 0), 0, w, h, up=(0, 1, 0), wide=span))
    flat = lambda q, p: np.stack([q, p, 0 * q], -1)
    faint, a, q = style.glow(.40, "aube") * .8, np.arange(720) * 2 * np.pi / 720, np.linspace(left, left + span, 1500)
    for e in np.linspace(-.8, .7, 5):                           # to and fro: closed lines, twice across the picture
        k = math.sqrt((e + 1) / 2)
        for turn in (0, 2 * np.pi):
            c.threads(flat(turn + 2 * np.arcsin(k * np.sin(a)), 2 * k * np.cos(a)), faint, .7, True)
    for e in np.arange(1.5, 8, .6):                             # over the top
        p = np.sqrt(2 * (e + np.cos(q))); c.threads(np.stack([flat(q, p), flat(q, -p)]), faint, .7)
    p = 2 * np.cos(q / 2); c.threads(np.stack([flat(q, p), flat(q, -p)]), style.glow(.5, "aube") * .9, 1.)      # between the two, energy 1
    # one disc of states and its polar net, carried by the flow: the same light on the same area at every instant
    r, f = np.meshgrid(np.linspace(0, .52, 160), a, indexing="ij")
    for k, t in enumerate((0., 1.35, 2.5, 3.6, 4.8, 6.)):
        g, col = flat(*pendulum_flow(-2.3 + r * np.cos(f), .92 + r * np.sin(f), t, int(round(t / .005)))), style.glow(.95 - .095 * k, "aube")
        c.veil(g, col, .45, 1.01, (False, True))
        c.threads(g[[-1]], col, 1., True).threads(g[[40, 80, 120]], col * .5, .6, True).threads(np.moveaxis(g[:, ::60], 0, 1), col * .5, .6)
    return c.picture(1.7)


def sheet(w, h, wide, centre=(0, 0)):
    """A camera that looks straight down on the plane z = 0: flat curves."""
    return style.camera((*centre, 1), (*centre, 0), w=w, h=h, up=(0, 1, 0), wide=wide)


@picture("van-der-pol")
def van_der_pol():
    """Paths of the van der Pol oscillator, brighter as they come near the limit cycle; speeds drawn 1.35 times smaller."""
    mu, dt, T, wide, flat = 1.5, .01, 16., 9.2, 1.35
    f = lambda q: np.array([q[1], mu * (1 - q[0] ** 2) * q[1] - q[0]])
    high, a, b = wide / 2 * 760 / 1200 * flat, np.linspace(-wide / 2, wide / 2, 64), 2 * np.pi * np.arange(10) / 10
    q = np.hstack([np.stack([a, 0 * a + 1.02 * high]), np.stack([a, 0 * a - 1.02 * high]), .06 * np.stack([np.cos(b), np.sin(b)])])      # from above, from below, from the middle
    path = [q]
    for _ in range(int(T / dt)):
        q = rk4(f, q, dt); path.append(q)
    q = np.array([2., 0.])
    for _ in range(20_000):
        q = rk4(f, q, .005)
    loop = [q]
    for _ in range(1500):
        loop.append(rk4(f, loop[-1], .005))
    from scipy.spatial import cKDTree
    plane = lambda p: np.stack([p[..., 0], p[..., 1] / flat, 0 * p[..., 0]], -1)
    p, loop = plane(np.array(path).transpose(2, 0, 1)), plane(np.array(loop))
    near = np.exp(-cKDTree(loop).query(p)[0] / .8)
    c = style.Canvas(sheet(1200, 760, wide))
    c.threads(p, style.glow(.32 + .48 * near, "feu") * ((.20 + .45 * near) * np.exp(-np.arange(p.shape[1]) * dt / 5))[..., None], .85)
    c.threads(loop, style.glow(.93, "feu") * 1.2, 2.2)
    return c.picture(1.6, .04, 12)                               # a faint halo: black between the curves


@picture("application-standard")
def standard_map():
    """The regular orbits of the standard map as light, the chaotic ones black; the corners, one same point, are in the chaos."""
    w, h, x0, p0 = 2400, 1600, .5221, 1.3894
    a, b = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
    call("standard", w, h, .971635, 1.5, 1200, a, b)
    calm = ndimage.uniform_filter((np.abs(a - b) < .001).astype(np.float32), 5, mode="wrap") > .5
    lab, _ = ndimage.label(~calm)
    calm |= np.bincount(lab.ravel())[lab] < 160                 # specks of a few pixels
    rgb = style.glow(np.where(calm, .22 + .74 * equalise(b, calm), 0), "feu")
    return style.srgb(shrink(np.roll(rgb, (-round((1.5 - p0) * h), -round(x0 * w)), (0, 1)), 2))      # both directions are periodic


# ---------------------------------------------------------------- partial differential equations
@picture("motifs-de-turing")
def gray_scott():
    """The substance u of the Gray-Scott model as light on black, spots violet and pink, long ribbons cream."""
    w, h = 600, 400
    rng = np.random.default_rng(4)
    f, k = .055, .062
    u0 = (1 - math.sqrt(1 - 4 * (f + k) ** 2 / f)) / 2           # the uniform mixture: stable without diffusion, unstable with it
    u, v = (a * (1 + .01 * rng.normal(size=(h, w))).astype(np.float32) for a in (np.float32(u0), np.float32((f + k) / u0)))
    call("grayscott", w, h, u, v, ("f", .32), ("f", .16), ("f", f), ("f", k), ("f", 1.), 14_000)
    on = np.tile(u > .54, (3, 3))                                # the edges are periodic: three times the picture each way, and the middle kept
    lab, _ = ndimage.label(on)
    j, i = ndimage.distance_transform_edt(~on, return_distances=False, return_indices=True)
    area = np.bincount(lab.ravel())[lab[j, i]][h:2 * h, w:2 * w]
    z = ndimage.zoom(np.pad(u, 8, mode="wrap"), 2, order=3)[16:-16, 16:-16]
    y, x = np.unravel_index(ndimage.uniform_filter(z, 9, mode="wrap").argmin(), z.shape)
    tone = np.repeat(np.repeat(.40 + .52 * np.clip(np.log10(area / 60), 0, 1), 2, 0), 2, 1)
    rgb = style.glow(tone, "aube") * (np.clip((z - .43) / .40, 0, 1.1) ** 2.6)[..., None]
    return style.srgb(1.25 * np.roll(rgb, (-y, -x), (0, 1)))     # the darkest point to the four corners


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
    z = refine(wh, h, w, 4)
    t = np.tanh(z / (1.7 * z.std()))
    return shrink(style.signed(np.sign(t) * np.abs(t) ** 1.1), 2)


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
    """The vorticity behind a cylinder as light: rose one way round, lilac the other, black where nothing turns."""
    d, u0, out = 30., .12, 1200
    u, v, _, cx, cy = street(d, u0, 47.)
    h, w = u.shape
    z = (np.gradient(v, axis=1) - np.gradient(u, axis=0)) * d / u0
    J, I = np.mgrid[:h, :w]
    wall = np.hypot(I - cx, J - cy) < d / 2 + 1.6               # differences taken across the wall mean nothing: use the next cell
    j, i = ndimage.distance_transform_edt(wall, return_distances=False, return_indices=True)
    z = ndimage.gaussian_filter(z[j, i], .8)
    k = out / (14 * d)                                          # the part shown: 14 d x 7.5 d
    X, Y = np.meshgrid(cx - 1.05 * d + (np.arange(out) + .5) / k, cy + ((np.arange(int(7.5 * d * k)) + .5) / k - 3.75 * d))
    z = ndimage.map_coordinates(z, [Y, X], order=3, mode="nearest")
    t = .95 * z / (np.abs(z) + .6)                              # 20 at the edge of the cylinder, 1.6 in the far wake: both to be seen
    gap = (np.hypot(X - cx, Y - cy) - d / 2) * k                # pixels to the cylinder: black inside, a thin bright edge
    rgb = style.linear(style.signed(t)) * np.clip(gap, 0, 1)[..., None]
    rgb += style.glow(.8, "perle") * np.exp(-(gap / 2.2) ** 2)[..., None]
    return style.srgb(style.bloom(rgb, .12, 10) * np.where(gap < 0, np.exp(-(gap / 3) ** 2), 1)[..., None])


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
    return style.shade(.97 * np.clip(.5 + .5 * z.real / 1.02, 0, 1) ** 2.6, "lagon")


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
    return style.shade(np.clip((z + .85) / 3.4, 0, 1), "aube")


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
    keep = np.abs(x) < 90
    rho = np.abs(psi[:760, keep]) ** 2
    rho = ndimage.zoom(rho[::-1], (1, 1200 / keep.sum()), order=3)
    rgb = style.shade((np.clip(rho, 0, None) / rho.max() * 1.15) ** .55, "feu")
    xs = np.linspace(-90, 90, rgb.shape[1])
    wall = np.clip((1.1 - np.abs(xs)) * 6.7 + .5, 0, 1)[None, :, None]
    return rgb * (1 - .25 * wall) + .25 * wall * style.shade(.8, "perle")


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
    """The sand of six vibrating plates as lines of light on black, cream at the middle of a plate, copper at its corners."""
    _, modes = chladni_modes()
    x = (np.arange(720) + .5) / 360 - 1
    P = np.polynomial.legendre.legvander(x, 25)
    tile, tone = 2 * 392, style.glow(1 - .52 * np.hypot(x, x[:, None]) / math.sqrt(2), "cuivre")
    rgb = np.zeros((2 * tile, 3 * tile, 3), np.float32)
    for q, c in enumerate(modes):
        z = P @ c @ P.T
        sand = 1 / (1 + (z / np.sqrt(np.mean(z ** 2)) / .15) ** 4)
        j, i = divmod(q, 3)
        rgb[j * tile + 32:j * tile + 752, i * tile + 32:i * tile + 752] = tone * np.clip(sand - .02, 0, 1)[..., None]
    return style.srgb(1.15 * shrink(rgb, 2))


ORBITALS = (2, 1, 0, 14), (3, 2, 0, 26), (3, 1, 0, 26), (4, 2, 1, 42), (4, 3, 0, 42), (4, 1, 0, 42)       # n, l, m, half width in Bohr radii: one for each n, wide enough for black at the edges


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
        rgb[j * tile:(j + 1) * tile, i * tile:(i + 1) * tile] = style.shade(np.clip((t - .03) / .97, 0, 1) ** .8, "feu")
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
    """The size of a wave shut in a stadium, as light: black where it is zero, yellow along the closed path of a ball."""
    w, h, view = 2400, 1300, 4.16
    k = 46.80
    for _ in range(3):                                          # the mode along the closed orbit in the shape of a rhombus
        modes, trig, _ = stadium_modes(k)
        k, coef = modes[0]
    z, edge = stadium_field(k, coef, trig, w, h, view)
    z = np.abs(z) / np.sqrt(np.mean(z[edge > 0] ** 2))
    rgb = style.glow(np.clip(z / 3.3, 0, 1), "feu") * np.clip(edge + .5, 0, 1)[..., None]
    rgb += style.glow(.6, "aube") * .8 * np.exp(-(edge / 2) ** 2)[..., None]
    return style.srgb(1.15 * style.bloom(shrink(rgb.astype(np.float32), 2), .10, 8))


# ---------------------------------------------------------------- complex functions
@picture("zeros-et-poles")
def zeros_and_poles():
    """Lines of equal argument of a rational function: twelve leave each zero and end on a pole, two and three times more when the order is 2 and 3."""
    w, h, view, k, n = 1200 * style.SCALE, 800 * style.SCALE, 6.6, 2, 12
    roots = (1.55, 1), (-.2 + .95j, 2), (-1.75 + .35j, -1), (.25 - 1.05j, -3)                  # place, order; negative: a pole
    d = view / w / k
    z = (np.arange(w * k) + .5 - w * k / 2) * d + 1j * ((h * k / 2 - np.arange(h * k) - .5) * d)[:, None]
    f, slope = 1, 0
    for a, m in roots:
        f = f * (z - a) ** float(m); slope = slope + m / (z - a)                                # slope: f' / f
    turn = np.angle(f) * n / (2 * np.pi)
    far = np.abs(turn - np.round(turn)) * 2 * np.pi / n / np.abs(slope) / d / (k * style.SCALE)    # pixels of the picture from the nearest line
    c = style.glow(.40 + .52 / (1 + np.abs(f) ** (-1 / 1.6)), "aurore") * np.exp(-(far / .95) ** 2)[..., None]
    return style.film_response(style.bloom(shrink(c, k), .1, 9 * style.SCALE), 1.6)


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
    mod = np.log(np.abs(f)) + .5
    rgb = style.signed(np.angle(f) / np.pi) * (.55 + .45 * (mod - np.floor(mod)))[..., None]     # argument 0: black; a half turn: white
    y = np.abs(np.arange(h) + .5 - h / 3)
    line = (.6 * np.clip(2.2 - y, 0, 1))[:, None, None] * ((np.arange(w) // 14) % 2)[None, :, None]
    return shrink(rgb * (1 - line) + line * style.shade(.85, "perle"), 2)


@picture("inversion-d-un-damier")
def inversion():
    """A chessboard seen through 1/z: every other square is light, lighter as it lies farther on the board, hence nearer the middle here."""
    w, h, k = 1200, 800, 4
    d = 3.0 / w / k
    total = np.zeros((h, w), np.float32)
    x = (np.arange(w * k) + .5 - w * k / 2) * d
    for j in range(h):                                          # one row of pixels at a time, k lines each
        y = (h * k / 2 - np.arange(j * k, j * k + k) - .5)[:, None] * d
        q = x * x + y * y
        c = (np.floor(2 * x / q) + np.floor(-2 * y / q)) % 2    # 1/z = (x - iy) / q
        size = q / 2 / d / k                                    # the side of a square, in pixels: under three, slowly to the mean light
        total[j] = (.5 + (c - .5) * np.clip((size - 1) / 2, 0, 1)).reshape(k, w, k).mean(axis=(0, 2))
    r = np.hypot((np.arange(w) + .5 - w / 2) * d * k, ((h / 2 - np.arange(h) - .5) * d * k)[:, None])
    t = np.clip(np.log(1.75 / r) / np.log(1.75 / .02), 0, 1)    # 0 in the corners
    rgb = style.glow(t ** .72, "aube") * (total * (1 + 1.2 * t ** 2))[..., None]
    return style.film_response(style.bloom(rgb, .07, 9), 1.7)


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
    """The limit line of a group of two generators as a thread of light, from violet to cream and back in the order of its points."""
    w, h = 2400, 1300
    z = limit_set(1.91 + .05j, 1.91 + .05j, .0015, 80, sign=1)[0]
    z = z[np.isfinite(z)] * 1j                                  # a quarter turn, to lie along the picture
    s, order = w / 4.42, np.zeros((h, w))
    x, y = w / 2 + z.real * s, h / 2 - z.imag * s
    order[y.astype(int), x.astype(int)] = np.arange(1, len(z) + 1) / len(z)
    j, i = ndimage.distance_transform_edt(order == 0, return_distances=False, return_indices=True)     # the order of the nearest point
    x[np.abs(np.diff(z, prepend=z[0])) > .05] = np.nan          # the points come in the order of the line: join them
    tone = .69 - .25 * np.cos(2 * np.pi * (order[j, i] + .12))
    rgb = style.glow(tone, "aube") * lines(x, y, w, h, .75, 1., True)[..., None]
    return style.film_response(style.bloom(shrink(rgb.astype(np.float32), 2), .55, 7), 2.2)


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
    return style.shade(np.clip(np.log1p(a * 6) / np.log1p(6 * np.percentile(a, 99.8)), 0, 1) ** 1.1, "feu")


# ---------------------------------------------------------------- surfaces, as films of light
def trim(q, n, c, tri, v):
    """The part of a triangulated film where v < 1, cut along v = 1; and that edge, as pairs of points with their colours."""
    inn = v[tri] < 1; k = inn.sum(1); Q, N, C, T, off, edge = [q], [n], [c], [tri[k == 3]], len(q), []
    for one in (1, 2):                                          # vertices inside
        t, i = tri[k == one], inn[k == one]
        first = np.argmax(i if one == 1 else ~i, 1)             # the vertex alone on its side
        t = np.stack([np.take_along_axis(t, ((first + j) % 3)[:, None], 1)[:, 0] for j in range(3)], 1)
        s = [((1 - v[t[:, 0]]) / (v[t[:, j]] - v[t[:, 0]]))[:, None] for j in (1, 2)]
        for X, x in ((Q, q), (N, n), (C, c)):
            X += [x[t[:, 0]] + s[j] * (x[t[:, j + 1]] - x[t[:, 0]]) for j in (0, 1)]
        a = off + np.arange(len(t)); b = a + len(t); off += 2 * len(t)
        T += [np.stack([t[:, 0], a, b], 1)] if one == 1 else [np.stack([a, t[:, 1], t[:, 2]], 1), np.stack([a, t[:, 2], b], 1)]
        edge.append((np.stack(Q[-2:], 1), np.stack(C[-2:], 1)))
    return [np.concatenate(x) for x in (Q, N, C, T)], [np.concatenate(x) for x in zip(*edge)]


@picture("surface-de-costa")
def costa():
    """The Costa surface as a film of light, violet below, light orange above, with its level lines."""
    import contourpy
    n, radius = 900, 3.1
    a = np.arange(n) / n
    f = a - np.sin(4 * np.pi * a) / (4 * np.pi) * .96           # finer near the three holes of the torus, where the surface goes to infinity
    U, V = np.meshgrid(f + 1e-4, f + 1.3e-4, indexing="ij")
    P = np.clip(np.nan_to_num(costa_point(U + 1j * V)), -40, 40)
    hue = lambda z: style.glow(.58 + .28 * np.tanh(z / 1.1), "aube")
    g = lambda ax: np.roll(P, -1, ax) - np.roll(P, 1, ax)
    N = np.cross(g(0), g(1)); N /= np.linalg.norm(N, axis=-1, keepdims=True) + 1e-300
    i = np.pad(np.arange(n * n).reshape(n, n), ((0, 1), (0, 1)), mode="wrap")
    tri = np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 3)
    film, (rim, tone) = trim(*(x.reshape(-1, 3) for x in (P, N, hue(P[..., 2]))), tri, np.hypot(P[..., 0], P[..., 1]).ravel() / radius)
    eye = np.array([.62, -.70, .42]); eye /= np.linalg.norm(eye)
    c = style.Canvas(style.camera(16 * eye - [0, 0, .44], (0, 0, -.44), 28.7, 1080, 1080))
    c.film(*film, .16, 7.); c.threads(rim, tone, 1.)
    level = contourpy.contour_generator(f + 1.3e-4, f + 1e-4, P[..., 2])
    for z in np.arange(-15, 16) * .16:
        for l in level.lines(z):
            q = costa_point(l[:, 1] + 1j * l[:, 0]); q[np.hypot(q[:, 0], q[:, 1]) > radius] = np.nan
            c.threads(q, hue(z) * .28, .55)
    return c.picture(1.6)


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


@picture("surface-de-riemann")
def square_root():
    """The two sheets of the square root as one film of light, violet below, pale pink above; circles and rays of the plane drawn on it."""
    at = lambda r, a: np.stack([r * np.cos(2 * a), r * np.sin(2 * a), .95 * np.sqrt(r) * np.cos(a)], -1)    # w = sqrt(r) e^(ia), z = w^2
    hue = lambda q: style.glow(.65 + .29 * q[..., 2] / .95, "orchidee")
    eye = np.array([-.70, -.60, .48]); eye /= np.linalg.norm(eye)
    c = style.Canvas(style.camera(7 * eye, (0, 0, 0), 21.8, 1080, 940, shift=(.012, .031)))
    q = at(*np.meshgrid(np.linspace(0, 1, 260) ** 1.6, 2 * np.pi * np.arange(1200) / 1200, indexing="ij"))
    c.veil(q, hue(q), .2, 7, (False, True))
    for k in range(1, 6):
        q = at(.2 * k, np.linspace(0, 2 * np.pi, 1601)); c.threads(q, hue(q) * (.9 if k == 5 else .4), 1.1 if k == 5 else .7)
    for k in range(24):
        q = at(np.linspace(0, 1, 300) ** 2, k * np.pi / 12); c.threads(q, hue(q) * .4, .7)
    return c.picture(1.6)


@picture("mode-d-un-tambour")
def drum():
    """Sixty circles of a vibrating skin as threads of light: rose above the plane of rest, lilac under it, dim near it."""
    m, n = 3, 2
    r, a = np.meshgrid(np.arange(1, 61) / 60, np.arange(900) * 2 * np.pi / 900, indexing="ij")
    z = special.jv(m, special.jn_zeros(m, n)[-1] * r) * np.cos(m * (a - .35)); z /= np.abs(z).max()
    p = np.stack([r * np.cos(a), r * np.sin(a), .30 * z], -1)
    c = style.Canvas(style.camera((0, -3.6, 3.2), (0, 0, -.03), 28.5, 1080, 760))
    colour = style.linear(style.signed(.9 * z + .1 * np.sign(z))) * .9 + style.linear("#1a1626")
    for k in range(60):
        c.threads(p[k], colour[k], .8 if k < 59 else 1.1, True, 3.7, 5.8, .4)
    return c.picture(1.7)


# ---------------------------------------------------------------- plane geometry
@picture("disque-de-poincare")
def poincare():
    """The hyperbolic plane tiled with equal triangles, one in two lit; the farther from the middle, the lighter: the rim is at infinity."""
    n, k = 1080, 2
    N = n * k
    x = (np.arange(N) + .5 - N / 2) / (N / 2 * .985)
    p, q = 3, 7                                                 # triangle of angles pi/2, pi/3, pi/7; the angle pi/7 at the centre
    a, b = np.pi / q, np.pi / p
    # third side: circle orthogonal to the unit circle, centre c on the real axis, radius r
    c = math.cos(b) / math.sqrt(math.cos(b) ** 2 - math.sin(a) ** 2); r = math.sqrt(c * c - 1)
    rgb = np.zeros((n, n, 3), np.float32)
    for band in range(0, N, 240):
        z = x[None, :] + 1j * x[::-1][band:band + 240][:, None]
        rad = np.minimum(np.abs(z), 1 - 1e-9)
        w = np.where(np.abs(z) < 1, z, 0)
        flips = np.zeros(z.shape, np.int32)
        for _ in range(40):
            w = w * np.exp(-2j * a * np.round(np.angle(w) / (2 * a)))      # rotations: even; then the mirror of the real axis
            m = w.imag < 0; w = np.where(m, w.conj(), w); flips += m
            e = w - c
            m = np.abs(e) < r
            if not m.any():
                break
            w = np.where(m, c + r * r / np.where(m, e.conj(), 1), w); flips += m
        # distance to the nearest side, in points of the grid: the folding keeps hyperbolic lengths
        side = np.minimum(np.minimum(np.abs(w.imag), np.abs(np.abs(w - c) - r)), np.abs((w * np.exp(-1j * a)).imag))
        side *= (1 - rad ** 2) / (1 - np.abs(w) ** 2) * N / 2
        sharp = np.clip((1 - rad ** 2) * N / 10, 0, 1)          # to the mean light where a triangle is under a few points wide
        lit = .5 + (np.where(flips % 2, 0., 1.) - .5) * sharp
        light = lit * (.20 + .5 * (1 - np.abs(w) / .62)) + .7 * (np.exp(-(side / 1.6) ** 2) * sharp + .2 * (1 - sharp))
        far = 2 * np.arctanh(rad)
        row = style.glow(.30 + .62 * (1 - np.exp(-far / 2.4)), "lagon") * (light * (np.abs(z) < 1))[..., None]
        rgb[band // k:band // k + 240 // k] = shrink(row.astype(np.float32), k)
    return style.film_response(style.bloom(rgb, .08, 8), 2.)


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
    """Apollonius' packing as bubbles of light: brighter where the wall of a bubble is seen edge on; the smaller, the lighter."""
    n, k = 1080, 3
    N = n * k
    R = N / 2 * .985
    light = np.zeros((N, N, 3), np.float32)
    for bend, z in apollonian(R / 1.1)[1:]:                     # down to about one point of the drawing
        rr, x, y = R / bend, N / 2 + z.real * R, N / 2 - z.imag * R
        i, j = int(x - rr) - 2, int(y - rr) - 2; e = int(2 * rr) + 6
        J, I = np.ogrid[j:j + e, i:i + e]
        q = np.hypot(I + .5 - x, J + .5 - y)
        wall = np.minimum(1 / np.sqrt(np.maximum(1 - (q / rr) ** 2, 1e-4)), 9)      # thickness crossed by the line of sight
        tone = min(1, .42 + .54 * (math.log(bend / 2) / math.log(200)) ** .7)
        light[j:j + e, i:i + e] += style.glow(tone, "aurore").astype(np.float32) * ((.02 + .24 * (wall - 1)) * np.clip(rr - q + .5, 0, 1))[..., None].astype(np.float32)
    return style.film_response(style.bloom(shrink(light, k), .16, 10), 3.)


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
    """The Gaussian primes nearer than 46 to 0, as points of light: cream near 0, violet far away."""
    a, k, w = 46, 3, 1080 * style.SCALE
    x = ((np.arange(w * k) + .5) / k / w - .5) * (2 * a + 2); i = np.clip(np.round(x).astype(int), -a, a)
    far = np.hypot(i[None], i[:, None])
    on = gauss_prime_grid(a, a)[np.ix_(i + a, i + a)] & (far <= a)
    spot = np.exp(-(((x - i) ** 2)[None] + ((x - i) ** 2)[:, None]) / .3 ** 2) * on
    c = shrink(style.glow(1 - .72 * far / a, "aurore").astype(np.float32) * spot[..., None].astype(np.float32) * 1.6, k)
    return style.film_response(style.bloom(c, .05, 7 * style.SCALE), 1.5)      # a faint halo: black between the points


@picture("sommes-de-gauss")
def curlicue():
    """Ten thousand steps joined by a thread of light: violet at the start, cream at the end."""
    N = 10_000
    n = np.arange(N, dtype=np.longdouble)
    z = np.exp(1j * np.pi * ((np.sqrt(np.longdouble(2)) * n * n) % 2).astype(float))
    z = np.concatenate([[0], np.cumsum(z)])
    z = z - (z.real.max() + z.real.min()) / 2 - .5j * (z.imag.max() + z.imag.min())
    c = style.Canvas(sheet(1200, 800, max(np.ptp(z.real), np.ptp(z.imag) * 1.5) / .95))
    c.threads(np.stack([z.real, z.imag, 0 * z.real], -1), style.glow(.3 + .62 * np.arange(N + 1) / N, "aube") * .55, .75)
    return c.picture(1.5, .06, 7)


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
    """Seventeen Weierstrass sums as lines of light, violet and smooth at the back, cream and rough in front; each hides those behind it."""
    from PIL import ImageDraw
    w, h, k, rows = 1200, 780, 2, 17
    im = Image.new("RGB", (w * k, h * k)); dr = ImageDraw.Draw(im)
    x = np.linspace(-1, 1, 24_000)                              # four samples a period of the last term
    for r in range(rows):
        s = r / (rows - 1); a = .20 + .50 * s
        y = sum(a ** n * np.cos(3. ** n * np.pi * x) for n in range(0, 9)) * (1 - a)
        p = list(zip((x + 1) / 2 * w * k, h * k * (.17 + .67 * s) - 238 * y))
        dr.polygon(p + [(w * k, h * k), (0, h * k)], fill=(0, 0, 0))
        dr.line(p, fill=tuple(int(255 * v) for v in style.shade(.40 + .54 * s, "aurore")), width=5, joint="curve")
    return style.srgb(1.25 * shrink(style.linear(np.asarray(im, np.float32) / 255), k))


# ---------------------------------------------------------------- convergence and checks against known values
@check("ensemble-de-mandelbrot")
def _():
    a, b = (escape(0, 600, 400, -.72, 0., 3.3, n)[0] for n in (3000, 30_000))
    d = (3.3 / 600) ** 2
    print(f"  area {np.sum(b < 0) * d:.4f} (published 1.5066); points that change side from 3000 to 30000 steps: {np.mean((a < 0) != (b < 0)):.1e}")
    X, Y = np.meshgrid(-.72 + (np.arange(600) + .5 - 300) * 3.3 / 600, (200 - np.arange(400) - .5) * 3.3 / 600)
    c, n, lam = X + 1j * Y, np.zeros((400, 600), np.int32), np.zeros((400, 600, 2))
    call("interior", 600, 400, -.72 - 1.65, 1.1, 3.3 / 600, -3.3 / 600, 3000, a, n, lam)
    z = lam[..., 0] + 1j * lam[..., 1]; heart, disc = (n == 1), (n == 2) & (np.abs(c + 1) < .25)
    print(f"  multipliers against 1 - sqrt(1 - 4c) in the heart and 4(c + 1) in the disc: largest gap {max(np.abs(z - 1 + np.sqrt(1 - 4 * c))[heart].max(), np.abs(z - 4 * (c + 1))[disc].max()):.0e}; no cycle found: {np.mean(n[a < 0] == 0):.1%} of the points inside")


@check("detail-de-mandelbrot")
def _():
    a, b = (escape(0, 600, 444, -.7432, .12723, .0142, n)[0] for n in (10_000, 100_000))
    print(f"  points that change side from 10000 to 100000 steps: {np.mean((a < 0) != (b < 0)):.1e}")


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
    print(f"  length of the path, median change from .02 to .01 {np.median(np.abs(b[0][1] - b[1][1])):.1e}; pass between two magnets: energy {magnet_pass(**MAGNET):.4f}; at a magnet {.5 * MAGNET['wm'] - 1 / MAGNET['hm'] - 2 / math.sqrt(3 + MAGNET['hm'] ** 2):.4f}")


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


LARGE = ["liouville-pendule", "mode-d-un-tambour", "papillon-de-lorenz", "van-der-pol", "surface-de-costa", "surface-de-riemann", "nombres-premiers-de-gauss", "sommes-de-gauss", "zeros-et-poles"]


def main(args):
    if "--list" in args:
        print("\n".join(PICTURES)); return
    out = OUT
    if "--out" in args:
        i = args.index("--out"); out = Path(args[i + 1]); del args[i:i + 2]
    checking, large = "--check" in args, "--large" in args
    names = [a for a in args if a not in ("--check", "--large")] or list(CHECKS if checking else LARGE if large else PICTURES)
    for name in names:
        t = time.time()
        if checking:
            print(name); CHECKS[name]()
        else:
            print(f"{name}: {style.large(name, PICTURES[name]) if large else save(name, PICTURES[name](), out)}", end="")
        print(f"  [{time.time() - t:.0f} s]", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
