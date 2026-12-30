#!/usr/bin/env python3
"""Compute the geometry pictures of the picture of the day: Images/<id>.webp.

Usage:  python3 -B outils/images/geometrie.py [--out DIR] [--fast] [id ...]   compute (every picture by default)
        python3 -B outils/images/geometrie.py --large [id ...]                twice the points each way, in Images/grand/
        python3 -B outils/images/geometrie.py --check [id ...]                checks of the mathematics, nothing written
        python3 -B outils/images/geometrie.py --list

Needs numpy, scipy, Pillow and a C compiler named cc with OpenMP.
Thin surfaces and curves are drawn as light by style.py; solids are path traced by the C text KERNELS, compiled into a temporary
folder: triangles in a bounding volume hierarchy, polynomial surfaces by the sign changes along the ray, fractals by an estimate of
the distance. The captions are in Images/geometrie.json. Pure black ground; one gradient a picture, lightness carries the information."""
# SPDX-License-Identifier: Apache-2.0
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
import ctypes, io, itertools, math, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.optimize import brentq
import style

ROOT = Path(__file__).resolve().parent.parent.parent
OUT = ROOT / "Images"
PICTURES, CHECKS = {}, {}
FAST = False                    # --fast: small and noisy, to choose a view


def picture(name):
    return lambda f: PICTURES.setdefault(name, f)


def check(name):
    return lambda f: CHECKS.setdefault(name, f)


# ---------------------------------------------------------------- C kernels
KERNELS = r"""
#define _GNU_SOURCE
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#define PI 3.14159265358979323846f
typedef struct { float x, y, z; } V;
static inline V v3(float x, float y, float z) { V r = {x, y, z}; return r; }
static inline V add(V a, V b) { return v3(a.x + b.x, a.y + b.y, a.z + b.z); }
static inline V sub(V a, V b) { return v3(a.x - b.x, a.y - b.y, a.z - b.z); }
static inline V mul(V a, float s) { return v3(a.x * s, a.y * s, a.z * s); }
static inline V had(V a, V b) { return v3(a.x * b.x, a.y * b.y, a.z * b.z); }
static inline float dot(V a, V b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline V cross(V a, V b) { return v3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x); }
static inline V unit(V a) { return mul(a, 1 / sqrtf(dot(a, a) + 1e-30f)); }
static inline float clampf(float x, float a, float b) { return x < a ? a : x > b ? b : x; }
static V L3(const float *p) { return v3(p[0], p[1], p[2]); }

/* ---- samples: Sobol points in two dimensions, scrambled after Owen by hashing (Laine and Karras, Burley) */
static inline uint32_t rev(uint32_t x) {
    x = __builtin_bswap32(x);
    x = ((x & 0x0f0f0f0fu) << 4) | ((x >> 4) & 0x0f0f0f0fu);
    x = ((x & 0x33333333u) << 2) | ((x >> 2) & 0x33333333u);
    return ((x & 0x55555555u) << 1) | ((x >> 1) & 0x55555555u);
}
static inline uint32_t mix32(uint32_t x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; return x ^ (x >> 16); }
static inline uint32_t lk(uint32_t x, uint32_t s) {
    x += s; x ^= x * 0x6c50b47cu; x ^= x * 0xb82f1e52u; x ^= x * 0xc7afe638u; x ^= x * 0x8d22f6e6u; return x;
}
static inline uint32_t owen(uint32_t x, uint32_t s) { return rev(lk(rev(x), s)); }
typedef struct { uint32_t seed, i, dim; } Q;
static void draw2(Q *q, float *a, float *b) {
    uint32_t s = mix32(q->seed + 0x9e3779b9u * ++q->dim), i = owen(q->i, s), r = 0, v = 1u << 31, k;
    for (k = i; k; k >>= 1, v ^= v >> 1) if (k & 1) r ^= v;
    *a = (owen(rev(i), mix32(s ^ 0xa511e9b3u)) >> 8) * (1.f / 16777216.f);
    *b = (owen(r, mix32(s ^ 0x63d83595u)) >> 8) * (1.f / 16777216.f);
}

/* ---- the scene: one mesh, one implicit surface, lights */
static long NT; static const int *T; static const float *P, *N, *C0, *C1;
typedef struct { float lo[3], hi[3]; int a, n; } Node;               /* n > 0: leaf of n triangles from a; else children a, a+1 */
static Node *B; static int NB, *ID;
static float *CEN, *TB, *TRI;                                        /* TRI: corner and two edges of each triangle, in the order of the leaves */
#define LOW(a, b) ((a) < (b) ? (a) : (b))
#define TOP(a, b) ((a) > (b) ? (a) : (b))

static void bounds(int a, int n, Node *o) {
    for (int k = 0; k < 3; k++) { o->lo[k] = 1e30f; o->hi[k] = -1e30f; }
    for (int i = a; i < a + n; i++) for (int k = 0; k < 3; k++) {
        o->lo[k] = fminf(o->lo[k], TB[6 * ID[i] + k]); o->hi[k] = fmaxf(o->hi[k], TB[6 * ID[i] + 3 + k]);
    }
}
static float area(const float *lo, const float *hi) {
    float a = hi[0] - lo[0], b = hi[1] - lo[1], c = hi[2] - lo[2]; return a < 0 ? 0 : a * b + b * c + c * a;
}
static void build(int node, int depth) {
    int a = B[node].a, n = B[node].n;
    bounds(a, n, &B[node]);
    if (n <= 3 || depth > 60) return;
    float cl[3] = {1e30f, 1e30f, 1e30f}, ch[3] = {-1e30f, -1e30f, -1e30f};
    for (int i = a; i < a + n; i++) for (int k = 0; k < 3; k++) { float c = CEN[3 * ID[i] + k]; cl[k] = fminf(cl[k], c); ch[k] = fmaxf(ch[k], c); }
    float best = area(B[node].lo, B[node].hi) * n; int bk = -1, bs = 0;
    enum { NBIN = 16 };
    for (int k = 0; k < 3; k++) {
        if (ch[k] - cl[k] < 1e-12f) continue;
        float lo[NBIN][3], hi[NBIN][3], s = NBIN / (ch[k] - cl[k]); int cnt[NBIN] = {0};
        for (int b = 0; b < NBIN; b++) for (int q = 0; q < 3; q++) { lo[b][q] = 1e30f; hi[b][q] = -1e30f; }
        for (int i = a; i < a + n; i++) {
            int t = ID[i], b = (int)((CEN[3 * t + k] - cl[k]) * s); if (b > NBIN - 1) b = NBIN - 1;
            cnt[b]++;
            for (int q = 0; q < 3; q++) { lo[b][q] = fminf(lo[b][q], TB[6 * t + q]); hi[b][q] = fmaxf(hi[b][q], TB[6 * t + 3 + q]); }
        }
        float right[NBIN], l[3] = {1e30f, 1e30f, 1e30f}, h[3] = {-1e30f, -1e30f, -1e30f}; int c = 0;
        for (int b = NBIN - 1; b > 0; b--) {
            c += cnt[b]; for (int q = 0; q < 3; q++) { l[q] = fminf(l[q], lo[b][q]); h[q] = fmaxf(h[q], hi[b][q]); }
            right[b] = c ? area(l, h) * c : 0;
        }
        for (int q = 0; q < 3; q++) { l[q] = 1e30f; h[q] = -1e30f; } c = 0;
        for (int b = 0; b < NBIN - 1; b++) {
            c += cnt[b]; for (int q = 0; q < 3; q++) { l[q] = fminf(l[q], lo[b][q]); h[q] = fmaxf(h[q], hi[b][q]); }
            float cost = (c ? area(l, h) * c : 0) + right[b + 1] + .3f * area(B[node].lo, B[node].hi);
            if (c && c < n && cost < best) { best = cost; bk = k; bs = b; }
        }
    }
    if (bk < 0) { if (n <= 8) return; bk = 0; for (int k = 1; k < 3; k++) if (ch[k] - cl[k] > ch[bk] - cl[bk]) bk = k; bs = NBIN / 2 - 1; }
    float s = NBIN / (ch[bk] - cl[bk] + 1e-30f); int i = a, j = a + n - 1;
    while (i <= j) {
        int b = (int)((CEN[3 * ID[i] + bk] - cl[bk]) * s); if (b > NBIN - 1) b = NBIN - 1;
        if (b <= bs) i++; else { int t = ID[i]; ID[i] = ID[j]; ID[j--] = t; }
    }
    int m = i - a; if (m == 0 || m == n) m = n / 2;
    int l = NB; NB += 2;
    B[l].a = a; B[l].n = m; B[l + 1].a = a + m; B[l + 1].n = n - m;
    B[node].a = l; B[node].n = 0;
    build(l, depth + 1); build(l + 1, depth + 1);
}
void mesh(long nt, const int *t, const float *p, const float *nn, const float *c0, const float *c1) {
    if (B) { free(B); free(ID); free(TRI); B = 0; ID = 0; TRI = 0; }
    NT = nt; T = t; P = p; N = nn; C0 = c0; C1 = c1;
    if (!nt) return;
    B = malloc(sizeof(Node) * 2 * nt); ID = malloc(4 * nt); CEN = malloc(12 * nt); TB = malloc(24 * nt);
    for (long i = 0; i < nt; i++) {
        ID[i] = i;
        for (int k = 0; k < 3; k++) {
            float a = p[3 * t[3 * i] + k], b = p[3 * t[3 * i + 1] + k], c = p[3 * t[3 * i + 2] + k];
            TB[6 * i + k] = fminf(a, fminf(b, c)); TB[6 * i + 3 + k] = fmaxf(a, fmaxf(b, c));
            CEN[3 * i + k] = .5f * (TB[6 * i + k] + TB[6 * i + 3 + k]);
        }
    }
    NB = 1; B[0].a = 0; B[0].n = nt; build(0, 0);
    free(CEN); free(TB); TRI = malloc(36 * nt);
    for (long i = 0; i < nt; i++) for (int k = 0; k < 3; k++) {
        const int *q = t + 3 * ID[i]; float a = p[3 * q[0] + k];
        TRI[9 * i + k] = a; TRI[9 * i + 3 + k] = p[3 * q[1] + k] - a; TRI[9 * i + 6 + k] = p[3 * q[2] + k] - a;
    }
}

typedef struct { float t; V n, s, c; } Hit;                   /* n: geometric normal, s: shading normal, both facing the ray */

/* ---- implicit surfaces. FK: 0 none, 1 gyroid, 2 Barth sextic, 3 cubic of the P^4 forms;
   from 10 on, distance estimates: 10 quaternion Julia set, 11 Mandelbulb, 12 Menger sponge. */
static int FK, FN; static double FP[32]; static float FR, FEPS; static const float *LUT0, *LUT1;
void implicit(int kind, int steps, float radius, float eps, const double *p, const float *lut0, const float *lut1) {
    FK = kind; FN = steps; FR = radius; FEPS = eps; memcpy(FP, p, sizeof FP); LUT0 = lut0; LUT1 = lut1;
}
static double field(const double *q) {
    double x = q[0], y = q[1], z = q[2];
    if (FK == 1) { double a, b, c, d, e, f; sincos(x, &a, &b); sincos(y, &c, &d); sincos(z, &e, &f); return a * d + c * f + e * b - FP[0]; }
    if (FK == 2) {
        double g = 2.6180339887498948, X = x * x, Y = y * y, Z = z * z, s = X + Y + Z - 1;
        return 4 * (g * X - Y) * (g * Y - Z) * (g * Z - X) - (1 + 2 * 1.6180339887498948) * s * s;
    }
    if (FK == 3) { double s = 0; for (int k = 0; k < 5; k++) { double f = FP[4 * k] * x + FP[4 * k + 1] * y + FP[4 * k + 2] * z + FP[4 * k + 3]; s += f * f * f; } return s; }
    return 1;
}
static float TRAP;
#pragma omp threadprivate(TRAP)
static double distance(const double *q) {
    if (FK == 10) {                                                     /* q -> q^2 + c in the slice of fourth coordinate FP[4] */
        double a = q[0], b = q[1], c = q[2], d = FP[4], dr2 = 1, r2 = a * a + b * b + c * c + d * d, trap = 1e9;
        for (int k = 0; k < 300 && r2 < 1e6; k++) {                      /* 40 steps are too few: slow starts would pass for the set */
            dr2 *= 4 * r2;
            double n = a * a - b * b - c * c - d * d + FP[0];
            b = 2 * a * b + FP[1]; c = 2 * a * c + FP[2]; d = 2 * a * d + FP[3]; a = n;
            r2 = a * a + b * b + c * c + d * d; if (r2 < trap) trap = r2;
        }
        TRAP = clampf((float)(sqrt(trap) * FP[5] + FP[6]), 0, 1);
        return r2 < 4 ? 0 : .25 * log(r2) * sqrt(r2 / dr2);
    }
    if (FK == 11) {                                                     /* White and Nylander, power 8 */
        double x = q[0], y = q[1], z = q[2], r = 0, dr = 1, trap = 1e9;
        for (int k = 0; k < (int)FP[0]; k++) {
            r = sqrt(x * x + y * y + z * z); if (r > 2) break;
            double r7 = r * r * r; r7 = r7 * r7 * r; dr = 8 * r7 * dr + 1;
            double h2 = x * x + y * y, a = z, b = sqrt(h2), c = x, d = y, t;                     /* (z + i h)^8 and (x + i y)^8: angles times 8 */
            for (int m = 0; m < 3; m++) { t = a * a - b * b; b = 2 * a * b; a = t; t = c * c - d * d; d = 2 * c * d; c = t; }
            double k8 = b / (h2 * h2 * h2 * h2 + 1e-300); x = k8 * c + q[0]; y = k8 * d + q[1]; z = a + q[2];
            double r2 = x * x + y * y + z * z; if (r2 < trap) trap = r2;
        }
        TRAP = clampf((float)(sqrt(trap) * FP[5] + FP[6]), 0, 1);
        return .5 * log(r) * r / dr * .9;
    }
    if (FK == 12) {                                                     /* cube of side 2, cut by the plane n.x < FP[4] */
        double x = q[0], y = q[1], z = q[2], ax = fabs(x) - 1, ay = fabs(y) - 1, az = fabs(z) - 1;
        double d = fmin(fmax(ax, fmax(ay, az)), 0) + sqrt(pow(fmax(ax, 0), 2) + pow(fmax(ay, 0), 2) + pow(fmax(az, 0), 2)), s = 1;
        float level = 0;
        for (int k = 0; k < (int)FP[0]; k++) {
            double u = x * s, v = y * s, w = z * s;
            u -= 2 * floor(u / 2) + 1; v -= 2 * floor(v / 2) + 1; w -= 2 * floor(w / 2) + 1;
            s *= 3;
            u = fabs(1 - 3 * fabs(u)); v = fabs(1 - 3 * fabs(v)); w = fabs(1 - 3 * fabs(w));
            double c = (fmin(fmax(u, v), fmin(fmax(v, w), fmax(w, u))) - 1) / s;
            if (c > d) { d = c; level = (k + 1) / (float)FP[0]; }
        }
        double p = FP[1] * x + FP[2] * y + FP[3] * z - FP[4];
        if (p > d) { d = p; level = 2; }
        TRAP = level;
        return d;
    }
    return 1e9;
}
static int span(V o, V d, float *a, float *b) {                         /* entry and exit of the ball of radius FR */
    float h = dot(o, d), c = dot(o, o) - FR * FR, q = h * h - c; if (q <= 0) return 0;
    q = sqrtf(q); *a = -h - q; *b = -h + q; return *b > 0;
}
static V lut(const float *l, float t) {
    float x = clampf(t, 0, 1) * 255; int i = x < 254 ? (int)x : 254; float f = x - i;
    return add(mul(L3(l + 3 * i), 1 - f), mul(L3(l + 3 * i + 3), f));
}
static double INV[7][7];                                                /* values at the 7 Chebyshev nodes to coefficients */
void nodes(const double *m) { memcpy(INV, m, sizeof INV); }
static double wave(const double *o, const double *d, double t) { double q[3] = {o[0] + t * d[0], o[1] + t * d[1], o[2] + t * d[2]}; return field(q); }
static int hit_implicit(V o, V d, float tmax, Hit *h, int shadow) {
    float a, b; if (!FK || !span(o, d, &a, &b)) return 0;
    if (a < 0) a = 0; if (b > tmax) b = tmax; if (b <= a) return 0;
    double O[3] = {o.x, o.y, o.z}, D[3] = {d.x, d.y, d.z}, q[3], g[3]; double t;
#define AT(s) for (int k = 0; k < 3; k++) q[k] = O[k] + (s) * D[k]
    if (FK >= 10) {
        t = a; int n = 0;
        int most = shadow ? FN / 3 : FN;
        for (; n < most; n++) { AT(t); double e = distance(q), eps = FEPS * (shadow ? 2 : 1); if (e < eps) break; t += e; if (t > b) return 0; }
        if (shadow) return 1;
        AT(t); (void)distance(q); float trap = TRAP;
        double e = FEPS * .7, m[3];
        for (int r = 0; r < 6; r++, e *= 2) {                             /* wider steps where the bound is flat: no normal there */
            for (int k = 0; k < 3; k++) { memcpy(m, q, sizeof m); m[k] += e; g[k] = distance(m); m[k] -= 2 * e; g[k] -= distance(m); }
            if (g[0] || g[1] || g[2]) break;
        }
        h->t = t; V nn = unit(v3(g[0], g[1], g[2])); if (dot(nn, d) > 0) nn = mul(nn, -1);
        h->n = h->s = nn; h->c = trap > 1.5f ? lut(LUT1, 0) : lut(LUT0, trap); return 1;
    }
    double f0, f1, half = .5 * (b - a), mid = .5 * (a + b), k7[7]; int poly = FK >= 2;
    if (poly) {                                                         /* on the ray, a polynomial of degree 6 at most: found from 7 values */
        double y[7];
        for (int i = 0; i < 7; i++) { double s = -cos((i + .5) * 3.14159265358979324 / 7); AT(mid + half * s); y[i] = field(q); }
        for (int i = 0; i < 7; i++) { k7[i] = 0; for (int j = 0; j < 7; j++) k7[i] += INV[i][j] * y[j]; }
    }
#define ON(s) (poly ? ((((((k7[6] * (s) + k7[5]) * (s) + k7[4]) * (s) + k7[3]) * (s) + k7[2]) * (s) + k7[1]) * (s) + k7[0]) : wave(O, D, mid + half * (s)))
    double u0 = -1, u1, du = 2. / FN; f0 = ON(u0);
    for (int i = 0; i < 4000 && u0 < 1; i++) {
        u1 = u0 + (poly ? du : fmax(du, fabs(f0) / 1.7320508 / half));  /* the gyroid field varies by sqrt(3) a unit length at most */
        f1 = ON(u1);
        if ((f0 < 0) != (f1 < 0)) {
            double lo = u0, hi = u1, fl = f0, fh = f1;
            for (int k = 0; k < 40 && (hi - lo) * half > 1e-7; k++) {
                double m = k % 3 == 2 ? .5 * (lo + hi) : lo + (hi - lo) * fl / (fl - fh), fm = ON(m);
                if ((fm < 0) == (fl < 0)) { lo = m; fl = fm; } else { hi = m; fh = fm; }
            }
            t = mid + half * .5 * (lo + hi); AT(t);
            if (t > 2e-5 && t <= b) {
                if (shadow) return 1;
                double e = 1e-5 * FR, m[3];
                for (int k = 0; k < 3; k++) { memcpy(m, q, sizeof m); m[k] += e; g[k] = field(m); m[k] -= 2 * e; g[k] -= field(m); }
                V nn = unit(v3(g[0], g[1], g[2])); int front = dot(nn, d) < 0; if (!front) nn = mul(nn, -1);
                h->t = t; h->n = h->s = nn;
                float r = sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2]) / FR;
                h->c = lut(front ? LUT0 : LUT1, r); return 1;
            }
        }
        f0 = f1; u0 = u1;
    }
    return 0;
}

static int hit_mesh(V o, V d, float tmin, float tmax, Hit *h, int any) {
    if (!NT) return 0;
    float ix = 1 / (fabsf(d.x) < 1e-12f ? 1e-12f : d.x), iy = 1 / (fabsf(d.y) < 1e-12f ? 1e-12f : d.y), iz = 1 / (fabsf(d.z) < 1e-12f ? 1e-12f : d.z);
    int st[128], sp = 0, best = -1; float bu = 0, bv = 0, t = tmax; st[sp++] = 0;
    while (sp) {
        const Node *nd = &B[st[--sp]];
        if (nd->n) {
            for (int i = nd->a; i < nd->a + nd->n; i++) {
                const float *q = TRI + 9 * i; V a = L3(q), e1 = L3(q + 3), e2 = L3(q + 6);
                V p = cross(d, e2); float det = dot(e1, p); if (fabsf(det) < 1e-20f) continue;
                float inv = 1 / det; V s = sub(o, a); float u = dot(s, p) * inv; if (u < 0 || u > 1) continue;
                V r = cross(s, e1); float v = dot(d, r) * inv; if (v < 0 || u + v > 1) continue;
                float w = dot(e2, r) * inv; if (w <= tmin || w >= t) continue;
                if (any) return 1;
                t = w; best = ID[i]; bu = u; bv = v;
            }
            continue;
        }
        float tn[2];
        for (int k = 0; k < 2; k++) {
            const Node *c = &B[nd->a + k];
            float x0 = (c->lo[0] - o.x) * ix, x1 = (c->hi[0] - o.x) * ix, y0 = (c->lo[1] - o.y) * iy, y1 = (c->hi[1] - o.y) * iy,
                  z0 = (c->lo[2] - o.z) * iz, z1 = (c->hi[2] - o.z) * iz;
            float xa = LOW(x0, x1), xb = TOP(x0, x1), ya = LOW(y0, y1), yb = TOP(y0, y1), za = LOW(z0, z1), zb = TOP(z0, z1);
            float a = TOP(xa, ya), b = LOW(xb, yb), c1 = TOP(za, tmin), c2 = LOW(zb, t); a = TOP(a, c1); b = LOW(b, c2);
            tn[k] = a <= b * 1.0000004f ? a : 1e30f;
        }
        int f = tn[0] < tn[1];
        if (tn[f] < 1e30f) st[sp++] = nd->a + f;
        if (tn[!f] < 1e30f) st[sp++] = nd->a + !f;
    }
    if (best < 0) return 0;
    const int *q = T + 3 * best; float w = 1 - bu - bv;
    V g = unit(cross(sub(L3(P + 3 * q[1]), L3(P + 3 * q[0])), sub(L3(P + 3 * q[2]), L3(P + 3 * q[0]))));
    V s = unit(add(add(mul(L3(N + 3 * q[0]), w), mul(L3(N + 3 * q[1]), bu)), mul(L3(N + 3 * q[2]), bv)));
    if (dot(g, s) < 0) g = mul(g, -1);
    int front = dot(g, d) < 0; const float *c = front ? C0 : C1;
    if (!front) { g = mul(g, -1); s = mul(s, -1); }
    if (dot(s, d) > -.02f) s = unit(sub(s, mul(d, dot(s, d) + .02f)));
    h->t = t; h->n = g; h->s = s;
    h->c = add(add(mul(L3(c + 3 * q[0]), w), mul(L3(c + 3 * q[1]), bu)), mul(L3(c + 3 * q[2]), bv));
    return 1;
}

/* ---- light: a sky, soft lamps far away */
static struct { V p, e; float r; } LA[6]; static int NL;
static V SKY0, SKY1; static float ROUGH, F0; static int BOUNCES;
void light(int n, const float *l, const float *sky, const float *mat, int bounces) {
    NL = n;
    for (int i = 0; i < n; i++) { const float *q = l + 7 * i; LA[i].p = unit(L3(q)); LA[i].r = q[3]; LA[i].e = L3(q + 4); }
    SKY0 = L3(sky); SKY1 = L3(sky + 3); ROUGH = mat[0]; F0 = mat[1]; BOUNCES = bounces;
}
static V sky(V d) { float u = .5f + .5f * d.z; return add(mul(SKY0, 1 - u), mul(SKY1, u)); }
static void frame(V n, V *a, V *b) {
    float s = copysignf(1, n.z), k = -1 / (s + n.z), m = n.x * n.y * k;
    *a = v3(1 + s * n.x * n.x * k, s * m, -s * n.x); *b = v3(m, s + n.y * n.y * k, -n.y);
}
static int nearest(V o, V d, float tmin, float tmax, Hit *h) {
    int r = 0; h->t = tmax;
    if (hit_mesh(o, d, tmin, tmax, h, 0)) r = 1;
    Hit g; if (hit_implicit(o, d, h->t, &g, 0)) { *h = g; r = 1; }
    return r;
}
static int hidden(V o, V d) {                                          /* what stands between a point and a lamp */
    Hit h; return hit_implicit(o, d, 1e9f, &h, 1) || hit_mesh(o, d, 1e-4f, 1e9f, &h, 1);
}
static V lamp(int i, V *d, float a, float b) {                         /* a direction towards the lamp; returns radiance times solid angle / pi */
    float c = cosf(LA[i].r), z = 1 - a * (1 - c), s = sqrtf(fmaxf(0, 1 - z * z)), f = 2 * PI * b; V x, y; frame(LA[i].p, &x, &y);
    *d = add(mul(LA[i].p, z), add(mul(x, s * cosf(f)), mul(y, s * sinf(f))));
    return mul(LA[i].e, 2 * (1 - c));
}
static float ggx(V n, V v, V l, float al, float *fr) {                  /* microfacets of Trowbridge and Reitz: brdf times cosine, without Fresnel */
    V h = unit(add(v, l)); float nl = dot(n, l), nv = fmaxf(dot(n, v), 1e-3f), nh = dot(n, h), a2 = al * al;
    if (nl <= 0) return 0;
    float k = nh * nh * (a2 - 1) + 1, D = a2 / (PI * k * k);
    float gl = nl * sqrtf(nv * nv * (1 - a2) + a2), gv = nv * sqrtf(nl * nl * (1 - a2) + a2);
    *fr = powf(1 - fmaxf(0, dot(h, v)), 5);
    return D * .5f / (gl + gv) * nl;
}
/* First: what the filter needs. The light of the first matt surface is kept apart from the gloss. */
typedef struct { V alb, n, diff; float t; int hit; } First;
static V trace(V o, V d, Q *q, First *fi) {
    V thr = v3(1, 1, 1), L = v3(0, 0, 0); int bounce = 0; float a, b; fi->hit = 0; fi->t = 0; fi->diff = fi->n = fi->alb = L;
    V before = L;
    for (int k = 0; k < 40; k++) {
        Hit h; int got = nearest(o, d, k ? 1e-4f : 0, 1e9f, &h);
        if (!got) { if (k) L = add(L, had(thr, sky(d))); break; }
        V x = add(o, mul(d, h.t)); float c = -dot(h.s, d); if (c < 0) c = 0;
        if (!fi->hit) { fi->hit = 1; fi->n = h.s; fi->t = h.t; }
        float g = 1 - c, f = F0 + (1 - F0) * g * g * g * g * g, al = ROUGH * ROUGH;
        V at = add(x, mul(h.n, fmaxf(1e-4f, FK >= 10 ? 5 * FEPS : 0)));
        if (FK >= 10) for (int r = 0; r < 12; r++) {                     /* where the bound is far below the distance, step off until it clears the
                                                                            tolerance of the shadow rays: otherwise the surface shades itself */
            double p[3] = {at.x, at.y, at.z}; if (distance(p) > 3 * FEPS) break;
            at = add(at, mul(h.n, 3 * FEPS));
        }
        int all = bounce == 0; float w = 1; int from = 0, to = NL;
        if (!all && NL > 1) { draw2(q, &a, &b); from = (int)(a * NL); if (from >= NL) from = NL - 1; to = from + 1; w = NL; }
        V base = mul(had(thr, h.c), 1 - f), dl = v3(0, 0, 0);
        for (int i = from; i < to; i++) {
            V ld; float fr = 0; draw2(q, &a, &b); V e = lamp(i, &ld, a, b); float cs = dot(ld, h.s);
            if (cs <= 0 || dot(ld, h.n) <= 0 || hidden(at, ld)) continue;
            V t = mul(e, w); dl = add(dl, mul(t, cs));
            if (!all) continue;
            float s = ggx(h.s, mul(d, -1), ld, al, &fr) * PI;
            L = add(L, mul(had(thr, t), (F0 + (1 - F0) * fr) * s));
        }
        if (all) { fi->alb = base; before = L; }
        L = add(L, had(base, dl));
        o = at; bounce++;
        draw2(q, &a, &b);
        float pick = clampf(f, .2f, .9f);   /* the mirror image is drawn more often than it weighs */
        if (a < pick) {                                      /* the mirror image of the scene; the lamps are counted above */
            if (all) fi->diff = sub(L, before);
            if (bounce > BOUNCES) return L;
            V r = unit(add(d, mul(h.s, 2 * c))), u, v; frame(r, &u, &v); draw2(q, &a, &b);
            float ct = powf(1 - a, 1 / (2 / (al * al + 1e-9f) + 1)), s = sqrtf(fmaxf(0, 1 - ct * ct));
            d = unit(add(mul(r, ct), add(mul(u, s * cosf(2 * PI * b)), mul(v, s * sinf(2 * PI * b)))));
            if (dot(d, h.n) <= 0) return L;
            thr = mul(thr, f / pick); continue;
        }
        if (all) fi->hit = 2;
        thr = mul(base, 1 / (1 - pick));
        if (bounce > BOUNCES) break;
        V u, v; frame(h.s, &u, &v); draw2(q, &a, &b); float s = sqrtf(a);
        d = unit(add(mul(h.s, sqrtf(fmaxf(0, 1 - a))), add(mul(u, s * cosf(2 * PI * b)), mul(v, s * sinf(2 * PI * b)))));
        if (dot(d, h.n) <= 0) break;
    }
    if (fi->hit == 2) fi->diff = sub(L, before);
    return L;
}
/* cam: eye, right, up, forward (right and up carry half the field).
   out: 16 floats a pixel: matt light, rest, matt colour, normal, depth, variance of the two lights, cover */
void render(int w, int h, int spp, const float *cam, float *out) {
    V e = L3(cam), rx = L3(cam + 3), uy = L3(cam + 6), fw = L3(cam + 9);
#pragma omp parallel for schedule(dynamic, 4)
    for (int j = 0; j < h; j++) for (int i = 0; i < w; i++) {
        double s[13] = {0}, m1 = 0, m2 = 0, r1 = 0, r2 = 0; int hits = 0;
        for (int k = 0; k < spp; k++) {
            Q q = {mix32(j * 73856093u ^ mix32(i * 19349663u + 77u)), k, 0}; float a, b; draw2(&q, &a, &b);
            a = a < .5f ? sqrtf(2 * a) - 1 : 1 - sqrtf(2 - 2 * a); b = b < .5f ? sqrtf(2 * b) - 1 : 1 - sqrtf(2 - 2 * b);   /* tent filter */
            float x = 2 * (i + .5f + a) / w - 1, y = 1 - 2 * (j + .5f + b) / h;
            V d = unit(add(fw, add(mul(rx, x), mul(uy, y))));
            First f; V L = trace(e, d, &q, &f), D = f.diff, R = sub(L, f.diff);
            float big = fmaxf(R.x, fmaxf(R.y, R.z)); if (big > 6) R = mul(R, 6 / big);
            big = fmaxf(D.x, fmaxf(D.y, D.z)); if (big > 6) D = mul(D, 6 / big);
            float all = D.x + D.y + D.z + R.x + R.y + R.z; if (!(all == all)) continue;
            float al = f.alb.x + f.alb.y + f.alb.z, dl = al > 1e-6f ? (D.x + D.y + D.z) / al : 0, rl = (R.x + R.y + R.z) / 3;
            s[0] += D.x; s[1] += D.y; s[2] += D.z; s[3] += R.x; s[4] += R.y; s[5] += R.z; s[6] += f.alb.x; s[7] += f.alb.y; s[8] += f.alb.z;
            s[9] += f.n.x; s[10] += f.n.y; s[11] += f.n.z; if (f.hit) { s[12] += f.t; hits++; } m1 += dl; m2 += dl * dl; r1 += rl; r2 += rl * rl;
        }
        float *p = out + 16 * ((long)j * w + i); for (int k = 0; k < 12; k++) p[k] = s[k] / spp;
        p[12] = hits ? s[12] / hits : 1e4; p[13] = (m2 / spp - m1 * m1 / spp / spp) / spp; p[14] = (r2 / spp - r1 * r1 / spp / spp) / spp; p[15] = hits / (float)spp;
    }
}
/* Wavelet filter with stops at the edges (Dammertz et al., 2010; Schied et al., 2017 for the variance): noise out, edges of
   shape, depth, colour and shadow in. im: 3 floats a pixel, var: its variance, g: the render, which: 0 matt light over colour, 1 rest */
void smooth(int w, int h, const float *g, float *im, float *var, int rounds, float sl) {
    float *a = malloc(12L * w * h), *b = malloc(4L * w * h), ker[3] = {.375f, .25f, .0625f};
    for (int r = 0; r < rounds; r++) {
        int st = 1 << r;
#pragma omp parallel for schedule(static)
        for (int j = 0; j < h; j++) for (int i = 0; i < w; i++) {
            long c = (long)j * w + i; const float *gc = g + 16 * c; float lc = im[3 * c] + im[3 * c + 1] + im[3 * c + 2], v = 0, vw = 0;
            for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) { int q = j + y, p = i + x; if (q < 0 || p < 0 || q >= h || p >= w) continue;
                float k = (y ? .25f : .5f) * (x ? .25f : .5f); v += k * var[(long)q * w + p]; vw += k; }
            float sd = 3 * sl * sqrtf(fmaxf(0, v / vw)) + 1e-4f, s[3] = {0}, sv = 0, sw = 0;
            /* slope of the depth, from the nearer neighbour on each axis */
            float zx = 1e9f, zy = 1e9f;
            if (i) zx = gc[12] - g[16 * (c - 1) + 12]; if (i < w - 1 && fabsf(g[16 * (c + 1) + 12] - gc[12]) < fabsf(zx)) zx = g[16 * (c + 1) + 12] - gc[12];
            if (j) zy = gc[12] - g[16 * (c - w) + 12]; if (j < h - 1 && fabsf(g[16 * (c + w) + 12] - gc[12]) < fabsf(zy)) zy = g[16 * (c + w) + 12] - gc[12];
            for (int y = -2; y <= 2; y++) for (int x = -2; x <= 2; x++) {
                int q = j + y * st, p = i + x * st; if (q < 0 || p < 0 || q >= h || p >= w) continue;
                long n = (long)q * w + p; const float *gn = g + 16 * n; float k = ker[abs(x)] * ker[abs(y)];
                if (x || y) {
                    float dn = (gc[9] - gn[9]) * (gc[9] - gn[9]) + (gc[10] - gn[10]) * (gc[10] - gn[10]) + (gc[11] - gn[11]) * (gc[11] - gn[11]);
                    float dz = fabsf(gn[12] - gc[12] - zx * x * st - zy * y * st) / (.002f * gc[12] + .3f * (fabsf(zx * x) + fabsf(zy * y)) * st);
                    float da = fabsf(gc[15] - gn[15]) * 8, dl = fabsf(im[3 * n] + im[3 * n + 1] + im[3 * n + 2] - lc) / sd;
                    k *= expf(-dn * 60 - dz - da - dl);
                }
                sw += k; sv += k * k * var[n]; for (int t = 0; t < 3; t++) s[t] += k * im[3 * n + t];
            }
            for (int t = 0; t < 3; t++) a[3 * c + t] = s[t] / sw; b[c] = sv / sw / sw;
        }
        memcpy(im, a, 12L * w * h); memcpy(var, b, 4L * w * h);
    }
    free(a); free(b);
}
/* A polynomial surface as a luminous film: along each ray, every layer adds gain times the thickness crossed, 1 / cos of the angle of sight up to
   edge. Colour: the table l at the place w . (x, y, z, distance to the centre, 1). One ray a point of out, 3 floats each. */
void layers(int w, int h, const float *cam, const float *l, const float *p, float gain, float edge, float *out) {
    V e = L3(cam), rx = L3(cam + 3), uy = L3(cam + 6), fw = L3(cam + 9);
#pragma omp parallel for schedule(dynamic, 4)
    for (int j = 0; j < h; j++) for (int i = 0; i < w; i++) {
        V d = unit(add(fw, add(mul(rx, 2 * (i + .5f) / w - 1), mul(uy, 1 - 2 * (j + .5f) / h)))), o = e; Hit r; float *q = out + 3 * ((long)j * w + i);
        for (int k = 0; k < 9 && hit_implicit(o, d, 1e9f, &r, 0); k++) {
            V x = add(o, mul(d, r.t)); float c = fabsf(dot(r.n, d)), a = gain * fminf(1 / fmaxf(c, 1e-6f), edge);
            V m = lut(l, p[0] * x.x + p[1] * x.y + p[2] * x.z + p[3] * sqrtf(dot(x, x)) + p[4]); q[0] += a * m.x; q[1] += a * m.y; q[2] += a * m.z; o = add(x, mul(d, 2e-4f));
        }
    }
}
double probe(int kind, const double *p, const double *q) { double s[32]; int k = FK; memcpy(s, FP, sizeof s); FK = kind; memcpy(FP, p, sizeof FP);
    double r = kind >= 10 ? distance(q) : field(q); FK = k; memcpy(FP, s, sizeof s); return r; }

/* ---- plane curves: segments added to a picture, smooth edges */
/* The nearest triangle at every pixel centre: its depth z and, if col is given, its colour. q: x, y in pixels, depth. */
void skin(long n, const int *t, const float *q, const float *col, int w, int h, float *z, float *im) {
#pragma omp parallel for schedule(static) num_threads(2)
    for (int half = 0; half < 2; half++) for (long k = 0; k < n; k++) {
        const int *v = t + 3 * k; const float *a = q + 3 * v[0], *b = q + 3 * v[1], *c = q + 3 * v[2];
        float s = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]); if (!(fabsf(s) > 1e-9f)) continue;
        int i0 = fmaxf(0, ceilf(fminf(a[0], fminf(b[0], c[0])) - .5f)), i1 = fminf(w - 1, floorf(fmaxf(a[0], fmaxf(b[0], c[0])) - .5f));
        int j0 = fmaxf(half ? h / 2 : 0, ceilf(fminf(a[1], fminf(b[1], c[1])) - .5f)), j1 = fminf((half ? h : h / 2) - 1, floorf(fmaxf(a[1], fmaxf(b[1], c[1])) - .5f));
        for (int j = j0; j <= j1; j++) for (int i = i0; i <= i1; i++) {
            float x = i + .5f - a[0], y = j + .5f - a[1], u = (x * (c[1] - a[1]) - (c[0] - a[0]) * y) / s, r = ((b[0] - a[0]) * y - x * (b[1] - a[1])) / s, o = 1 - u - r;
            if (u < -1e-4f || r < -1e-4f || o < -1e-4f) continue;
            long m = (long)j * w + i; float d = 1 / (o / a[2] + u / b[2] + r / c[2]); if (d >= z[m]) continue;
            z[m] = d; if (col) for (int e = 0; e < 3; e++) im[3 * m + e] = o * col[3 * v[0] + e] + u * col[3 * v[1] + e] + r * col[3 * v[2] + e];
        }
    }
}
void segments(long n, const double *x0, const double *y0, const double *x1, const double *y1, const float *val, double hw, int w, int h, float *im) {
    for (long s = 0; s < n; s++) {
        double ax = x0[s], ay = y0[s], bx = x1[s], by = y1[s], dx = bx - ax, dy = by - ay, l = sqrt(dx * dx + dy * dy) + 1e-12, r = hw + 1;
        dx /= l; dy /= l;
        int i0 = fmax(0, floor(fmin(ax, bx) - r)), i1 = fmin(w - 1, ceil(fmax(ax, bx) + r)), j0 = fmax(0, floor(fmin(ay, by) - r)), j1 = fmin(h - 1, ceil(fmax(ay, by) + r));
        for (int j = j0; j <= j1; j++) {
            int a = i0, b = i1;
            if (fabs(dy) > 1e-9) {                                      /* the pixels of the row within reach of the line */
                double xc = ax + (j + .5 - ay) * dx / dy, e = r / fabs(dy) + 1; a = fmax(a, floor(xc - e)); b = fmin(b, ceil(xc + e));
            }
            for (int i = a; i <= b; i++) {
                double px = i + .5 - ax, py = j + .5 - ay, u = px * dx + py * dy, v = fabs(px * dy - py * dx);
                double c = fmin(1, fmax(0, hw + .5 - v)) * fmin(1, fmax(0, u + .5)) * fmin(1, fmax(0, l - u + .5));
                if (c > 0) im[(long)j * w + i] += c * val[s];
            }
        }
    }
}
"""
_LIB = None


def lib():
    """The compiled kernels, built once a run."""
    global _LIB
    if _LIB is None:
        with tempfile.TemporaryDirectory(prefix="mordicus-images-") as d:
            (Path(d) / "k.c").write_text(KERNELS)
            subprocess.run(["cc", "-O3", "-march=native", "-fno-math-errno", "-fopenmp", "-shared", "-fPIC", "-o", f"{d}/k.so", f"{d}/k.c", "-lm"], check=True)
            _LIB = ctypes.CDLL(f"{d}/k.so")
        _LIB.probe.restype = ctypes.c_double
        call("nodes", np.ascontiguousarray(np.linalg.inv(np.vander(-np.cos((np.arange(7) + .5) * np.pi / 7), 7, increasing=True))))
    return _LIB


KEEP = {}                       # the arrays of the scene: C holds their addresses only


def call(name, *args):
    """Call a kernel: arrays by address, float as float, int as int, ('l', n) as long, ('d', x) as double."""
    conv = []
    for a in args:
        if isinstance(a, np.ndarray):
            assert a.flags.c_contiguous
            conv.append(a.ctypes.data_as(ctypes.c_void_p))
        elif isinstance(a, tuple):
            conv.append({"l": ctypes.c_long, "d": ctypes.c_double}[a[0]](a[1]))
        elif isinstance(a, (float, np.floating)):
            conv.append(ctypes.c_float(a))
        elif a is None:
            conv.append(None)
        else:
            conv.append(ctypes.c_int(int(a)))
    return getattr(lib(), name)(*conv)


# ---------------------------------------------------------------- colour and files
CUSTOM = {   # monotone in lightness
    "ocean": "#000000 #0a1f3d #12406b #1f6a94 #4c9bb8 #9cc9d6 #f2f7f5",
    "braise": "#000000 #2a0a1e #6a1423 #b23a1e #e8842a #f8c763 #fff6d8",
    "or": "#120a12 #3a1a22 #7a3524 #b9682c #e2a04a #f6d58c #fff8e2",
}


linear, srgb = style.linear, style.srgb


def colour(t, name):
    """[0, 1] to sRGB floats, by one of CUSTOM or a text of '#rrggbb' stops."""
    return style.shade(t, CUSTOM.get(name, name))


def tone(x, exposure=1.):
    """Linear light to sRGB floats, with a shoulder: the fit of the ACES curve by Narkowicz."""
    x = np.maximum(x * exposure, 0)
    return srgb(x * (2.51 * x + .03) / (x * (2.43 * x + .59) + .14))


def shrink(a, k):
    """Mean over k x k blocks."""
    h, w = a.shape[0] // k * k, a.shape[1] // k * k
    a = a[:h, :w]
    return a.reshape(h // k, k, w // k, k, *a.shape[2:]).mean(axis=(1, 3))


# ---------------------------------------------------------------- meshes: (points, normals, front colour, back colour, triangles)
def grid(p, n, c, back=None, loop=(False, False)):
    nu, nv = p.shape[:2]
    i, j = np.meshgrid(np.arange(nu if loop[0] else nu - 1), np.arange(nv if loop[1] else nv - 1), indexing="ij")
    a, b = i * nv + j, (i + 1) % nu * nv + j
    d, e = i * nv + (j + 1) % nv, (i + 1) % nu * nv + (j + 1) % nv
    t = np.stack([a, b, e, a, e, d], -1).reshape(-1, 3)
    c = np.broadcast_to(np.asarray(c, float), p.shape).reshape(-1, 3)
    back = c if back is None else np.broadcast_to(np.asarray(back, float), p.shape).reshape(-1, 3)
    return p.reshape(-1, 3), n.reshape(-1, 3), c, back, t


def tube(x, r, c, closed=True, sides=24, caps=True, twist=0):
    """A tube of radius r (one or one a point) round the polyline x, the frame carried without spin, then turned `twist` times."""
    x = np.asarray(x, float)
    n = len(x)
    d = np.roll(x, -1, 0) - np.roll(x, 1, 0)
    if not closed:
        d[0], d[-1] = x[1] - x[0], x[-1] - x[-2]
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    u = np.empty_like(x)
    a = np.eye(3)[np.argmin(np.abs(d[0]))]
    u[0] = a - d[0] * (a @ d[0]); u[0] /= np.linalg.norm(u[0])
    for k in range(1, n):
        a = u[k - 1] - d[k] * (u[k - 1] @ d[k])
        u[k] = a / np.linalg.norm(a)
    v = np.cross(d, u)
    turn = np.zeros(n)
    if closed:
        a = u[-1] - d[0] * (u[-1] @ d[0])
        turn = -np.arctan2(a @ v[0], a @ u[0]) * np.arange(n) / n
    f = np.arange(sides) * 2 * np.pi / sides + (turn + 2 * np.pi * twist * np.arange(n) / n)[:, None]
    nn = np.cos(f)[..., None] * u[:, None] + np.sin(f)[..., None] * v[:, None]
    r = np.broadcast_to(np.asarray(r, float), (n,))
    c = np.broadcast_to(np.asarray(c, float), (n, 3))
    m = [grid(x[:, None] + r[:, None, None] * nn, nn, c[:, None], None, (closed, True))]
    if not closed and caps:
        m += [ball(x[0], r[0], c[0]), ball(x[-1], r[-1], c[-1])]
    return join(*m)


def ball(o, r, c, n=24):
    a, b = np.meshgrid(np.linspace(0, np.pi, n), np.arange(2 * n) * np.pi / n, indexing="ij")
    q = np.stack([np.sin(a) * np.cos(b), np.sin(a) * np.sin(b), np.cos(a)], -1)
    return grid(np.asarray(o) + r * q, q, c, None, (False, True))


def join(*parts):
    base = np.cumsum([0] + [len(m[0]) for m in parts])
    return tuple(np.concatenate([m[k] + (base[i] if k == 4 else 0) for i, m in enumerate(parts)]) for k in range(5))


# ---------------------------------------------------------------- the studio
WARM, COOL = (1., .93, .82), (.75, .87, 1.)


def lamp(direction, radius, power, tint=(1, 1, 1)):
    """A far soft lamp: power is the light it gives to a white sheet that faces it."""
    e = np.asarray(tint, float) * power / (2 * (1 - math.cos(radius)))
    return [*direction, radius, *e]


def shot(w, h, eye, look, field, mesh=None, solid=None, lamps=None, sky=((.10, .10, .12), (.42, .46, .55)), rough=.3, gloss=.04, bounces=2, spp=20, clean=4., raw=False):
    """One picture on black, sRGB floats, or, raw, the numbers of each pixel (see render) and the matt light without its noise. field: width of view in degrees."""
    if FAST:
        w, h, spp = w // 3, h // 3, max(spp // 2, 8)
    if mesh is None:
        mesh = (np.zeros((1, 3)),) * 4 + (np.zeros((0, 3)),)
    KEEP["mesh"] = [np.ascontiguousarray(a, t) for a, t in zip(mesh, (np.float32,) * 4 + (np.int32,))]
    p, n, c, b, t = KEEP["mesh"]
    call("mesh", ("l", len(t)), t, p, n, c, b)
    s = dict(kind=0, steps=0, radius=1., eps=1e-3, p=(), lut=("#ffffff #ffffff", "#ffffff #ffffff")) | (solid or {})
    KEEP["solid"] = [np.ascontiguousarray(np.concatenate([s["p"], np.zeros(32 - len(s["p"]))]), np.float64),
                     *(np.ascontiguousarray(l if isinstance(l, np.ndarray) else linear(colour(np.linspace(0, 1, 256), l)), np.float32) for l in s["lut"])]
    call("implicit", s["kind"], s["steps"], float(s["radius"]), float(s["eps"]), *KEEP["solid"])
    lamps = lamps or [lamp((-.5, -.6, .9), .22, 2.6, WARM), lamp((.9, -.3, .25), .35, .7, COOL)]
    f32 = lambda *a: np.ascontiguousarray(np.hstack([np.ravel(q) for q in a]), np.float32)
    call("light", len(lamps), f32(*lamps), f32(*sky), f32(rough, gloss), bounces)
    eye, look = np.asarray(eye, float), np.asarray(look, float); fw = look - eye; fw /= np.linalg.norm(fw)
    rx = np.cross(fw, (0, 0, 1)); rx /= np.linalg.norm(rx)
    uy = np.cross(rx, fw); k = math.tan(math.radians(field / 2))
    g = np.zeros((h, w, 16), np.float32)
    call("render", w, h, spp, f32(eye, rx * k, uy * k * h / w, fw), g)
    matt = np.ascontiguousarray(g[..., :3] / np.maximum(g[..., 6:9], 1e-4)); rest = g[..., 3:6].copy()
    if raw:
        call("smooth", g.shape[1], g.shape[0], g, matt, g[..., 13].copy(), 5, float(clean))
        return g, matt
    if clean:                                                                          # a finer filter leaves a grain in the shadows
        call("smooth", w, h, g, matt, g[..., 13].copy(), 5, float(clean))
        call("smooth", w, h, g, rest, g[..., 14].copy(), 3, 1.5)
    dither = np.random.default_rng(1).triangular(-1, 0, 1, (h, w, 1)) / 255                # no rings in the dark gradients
    return tone(matt * np.maximum(g[..., 6:9], 1e-4) + rest) + dither


# ---------------------------------------------------------------- light on black: surfaces as films, curves as threads
def framed(eye, look, w, h, x, fill=.95, up=(0, 0, 1)):
    """The camera at eye, towards look, moved and zoomed so that the points x are centred and fill the picture."""
    c = style.camera(eye, look, 40, w, h, up); q = c.see(np.reshape(x, (-1, 3)))[0]; lo, hi = q.min(0), q.max(0); k = fill * min(c.w / (hi - lo)[0], c.h / (hi - lo)[1])
    c.s *= k; c.shift = tuple(-k * ((lo + hi) / 2 - [c.w / 2, c.h / 2]) / [c.w, c.h])
    return c


def nearest(canvas, mesh, light=None):
    """What an opaque mesh hides on a style.Canvas: a function of points, 1 in front of it, 0 behind. light: one a point of the mesh, to draw it too."""
    h, w = canvas.light.shape[:2]; q, z = canvas.cam.see(mesh[0]); depth = np.full((h, w), 1e9, np.float32)
    call("skin", ("l", len(mesh[4])), np.ascontiguousarray(mesh[4], np.int32), style.f32(np.concatenate([q * canvas.k, z[:, None]], 1)), None if light is None else style.f32(light), w, h, depth, canvas.light)
    def seen(x, slack=.09):
        q, z = canvas.cam.see(x); i, j = (np.clip(q[..., a] * canvas.k, 0, m - 1).astype(int) for a, m in ((0, w), (1, h)))
        return np.clip(2 - 2 * (z - depth[j, i]) / slack, 0, 1)
    return seen


def wound(x, r, n, twist, closed=True):
    """n threads wound on the tube of radius r round the curve x: points [thread, i]."""
    return tube(x, r, 0., closed, n, caps=False, twist=twist)[0].reshape(len(x), n, 3).swapaxes(0, 1)


def mobius_points(u, v):
    """A segment turns by half a turn while its middle goes round a circle."""
    er = np.stack([np.cos(u), np.sin(u), 0 * u], -1)
    return er + np.asarray(v)[..., None] * (np.cos(u / 2)[..., None] * er + np.sin(u / 2)[..., None] * np.array([0, 0, 1.]))


@picture("ruban-de-mobius")
def mobius():
    """A film with 21 lines along the band, two by two the same curve but for the middle one; the colour is the distance to the axis."""
    u, v = np.linspace(0, 2 * np.pi, 1201)[:, None], np.linspace(-.46, .46, 161)
    q = mobius_points(u, v); far = .5 + .5 * np.cos(u / 2) * v / .46
    c = style.Canvas(framed((-2.4, -3.8, 2.6), (.02, 0, -.09), 1080, 720, q, .92), 2)
    c.veil(q, style.glow(.26 + .5 * far, "feu"), .17, 9)
    for k in range(0, 161, 8):
        c.threads(q[:, k], style.glow(.3 + .55 * far[:, k], "feu")[None] * (1.2 if k in (0, 160) else .55), 1.6 if k in (0, 160) else .9)
    return c.picture(1.5, .1)


@picture("bouteille-de-klein")
def klein():
    """Franzoni, 2012: a tube of varying radius round a loop with a cusp; it closes inside out. A film, with 38 of its circles."""
    t = np.pi * (1 - np.cos(np.linspace(0, np.pi, 1201)))[1:-1, None]                      # finer at the two ends
    q = klein_points(t, np.arange(360) * 2 * np.pi / 360); col = np.broadcast_to(style.glow(.34 + .3 * np.sin(t / 2) ** 2, "lagon"), q.shape)
    c = style.Canvas(framed((2., -6., 2.4), (0, 0, 1), 1080, 900, q, .92, (.9, 0, .5)), 2)
    c.veil(q, col, .15, 12, (False, True), 1.1)
    for a in np.linspace(.2, 2 * np.pi - .2, 38):
        k = np.argmin(np.abs(t - a)); c.threads(q[k], col[k] * .45, .8, True)
    return c.picture(1.7, .1)


def klein_points(t, f, a=20., b=11., c=5., d=.5):
    x, z = a * (1 - np.cos(t)), b * np.sin(t) * (1 - np.cos(t))
    dx, dz = a * np.sin(t), b * (np.cos(t) - np.cos(2 * t))
    l = np.hypot(dx, dz); dx, dz = dx / l, dz / l
    r = c - d * (t - np.pi) * np.sqrt(t * (2 * np.pi - t))
    return np.stack([z + r * np.cos(f) * dx, r * np.sin(f), x - r * np.cos(f) * dz], -1) / a


def calabi(k1, k2, n=5, nx=61, nt=61, xi=1., alpha=np.pi / 4):
    """One of the n^2 patches of z1^n + z2^n = 1 (Hanson, 1994), projected from four dimensions to three."""
    s = np.linspace(-1, 1, nx); u = np.linspace(0, 1, nt)                                  # close-set where z1 or z2 vanishes
    u = u ** (n / 2) / (u ** (n / 2) + (1 - u) ** (n / 2))
    x, t = np.meshgrid(xi * np.sign(s) * np.abs(s) ** (n / 2), np.pi / 2 * u, indexing="ij")
    q = x + 1j * t
    root = lambda v: np.abs(v) ** (2 / n) * np.exp(2j / n * np.angle(v))
    z1 = np.exp(2j * np.pi * k1 / n) * root(np.cosh(q))
    z2 = np.exp(2j * np.pi * k2 / n) * root(-1j * np.sinh(q))
    return z1, z2, np.stack([z1.real, z2.real, math.cos(alpha) * z1.imag + math.sin(alpha) * z2.imag], -1)


@picture("tranche-de-calabi-yau")
def calabi_yau():
    """25 films, lighter by k1 + k2 modulo 5 and towards the eye, with their edges and one line each way."""
    part = {k: calabi(*k, nx=121, nt=121)[2] for k in itertools.product(range(5), repeat=2)}
    c = style.Canvas(framed((2.6, -5.2, 2.6), (0, 0, 0), 1080, 960, list(part.values())), 2)
    for k, q in part.items():
        t = .26 * (sum(k) % 5) / 4 + .2 * np.clip(.5 - (c.cam.see(q)[1] - c.cam.d) / 2.8, 0, 1); col = style.glow(.26 + t, "orchidee")
        c.veil(q, col, (.1 + .14 * t).ravel(), 12, power=1.15)
        for e in (q[0], q[-1], q[:, 0], q[:, -1]):
            c.threads(e, style.glow(.72, "orchidee") * .42, .8)
        c.threads(np.stack([q[60], q[:, 60]]), np.stack([col[60], col[:, 60]]) * .45, .6)
    return c.picture(1.6, .1)


@picture("surface-de-boy")
def boy():
    """A film, light at the centre of the disc and dark at its rim, with 25 circles of the disc."""
    r, f = np.meshgrid(np.linspace(0, 1, 501), np.arange(1400) * 2 * np.pi / 1400, indexing="ij")
    q = (boy_points(r * np.exp(1j * f)) + [0, 0, .8]) * [1, -1, -1]; col = style.glow(.8 - .5 * r, "aurore")
    c = style.Canvas(framed((3.7, -2.1, 3.0), (0, 0, -.13), 1080, 960, q, .91), 2)
    c.veil(q, col, .19, 9, (False, True))
    for k in range(20, 501, 20):
        c.threads(q[k], col[k] * .55, .8, True)
    return c.picture(1.5, .1)


def boy_points(w):
    """The immersion of Bryant and Kusner; w and -1/conj(w) give the same point."""
    d = w ** 6 + math.sqrt(5) * w ** 3 - 1
    d = np.where(np.abs(d) < 1e-12, 1e-12, d)
    g = np.stack([-1.5 * (w * (1 - w ** 4) / d).imag, -1.5 * (w * (1 + w ** 4) / d).real, ((1 + w ** 6) / d).imag - .5], -1)
    return g / np.sum(g * g, -1, keepdims=True)


# matt solids on black: the light is traced once on a grey solid, then the gradient is laid on it
def chalk(t, side=1.):
    """Colours read back by matt(): one grey in red, a value from 0 to 1 in green, another in blue."""
    return .6 * np.stack(np.broadcast_arrays(1., np.asarray(t, float), side), -1)


class matt:
    """Pictures h x w of a matt grey solid: light received, mark and side (the values of chalk), n (normal), p (point seen),
    face (cosine of the angle of sight), cover (0 outside the solid, 1 inside)."""
    def __init__(self, w, h, eye, look, field, mesh=None, solid=None, lamps=None, fill=.08, spp=16, **more):
        k, d, eye, look = 2, np.linspace(0, 1, 256), np.asarray(eye, float), np.asarray(look, float)       # k: four points a pixel, one for the double size
        g, l = shot(w * k, h * k, eye, look, field, mesh, dict(lut=(chalk(d), chalk(d, 0))) | solid if solid else None, lamps, ((fill * .2,) * 3, (fill,) * 3),
                    rough=1., gloss=0., spp=spp // k ** 2, raw=True, **more)
        c = style.camera(eye, look, field, g.shape[1] / style.SCALE, g.shape[0] / style.SCALE); x, y = np.meshgrid(np.arange(g.shape[1]) + .5 - g.shape[1] / 2, g.shape[0] / 2 - .5 - np.arange(g.shape[0]))
        v = c.f + (x[..., None] * c.r + y[..., None] * c.u) / c.s; v /= np.linalg.norm(v, axis=-1, keepdims=True); a = np.maximum(g[..., 6], 1e-6)
        self.light, self.mark, self.side, self.cover = l[..., 0], g[..., 7] / a, g[..., 8] / a, g[..., 15]
        self.n = g[..., 9:12] / np.maximum(np.linalg.norm(g[..., 9:12], axis=-1, keepdims=True), 1e-6); self.p = eye + v * g[..., 12:13]; self.face = np.abs(np.sum(self.n * v, -1))

    def paint(self, u, name, halo=.1, wide=8.):
        """u in [0, 1]: the place in the gradient, black at 0."""
        c = style.srgb(style.bloom(shrink(style.glow(u, name) * self.cover[..., None], 2 // style.SCALE), halo, wide * style.SCALE))
        return style.finish(c + np.random.default_rng(1).triangular(-1, 0, 1, c.shape[:2])[..., None] / 255)


def implicit_film(canvas, solid, name, place, gain, edge=8.):
    """The luminous film of a polynomial surface added to a style.Canvas; place: weights of x, y, z, the distance to the centre and 1 in the gradient."""
    c = canvas.cam; k = c.w / 2 / c.s; f32 = lambda *a: style.f32(np.hstack([np.ravel(q) for q in a]))
    KEEP["solid"] = [np.ascontiguousarray(np.concatenate([solid.get("p", ()), np.zeros(32 - len(solid.get("p", ())))]), np.float64), style.f32(style.glow(np.linspace(0, 1, 256), name))]
    call("implicit", solid["kind"], solid["steps"], float(solid["radius"]), 1e-3, *KEEP["solid"], KEEP["solid"][1])
    call("layers", canvas.light.shape[1], canvas.light.shape[0], f32(c.eye, c.r * k, c.u * k * c.h / c.w, c.f - c.r * c.w * c.shift[0] / c.s + c.u * c.h * c.shift[1] / c.s), KEEP["solid"][1], f32(place), float(gain), float(edge), canvas.light)


@picture("gyroide")
def gyroid():
    m = matt(1080, 960, (12, -17, 12), (0, 0, 0), 34.5, solid=dict(kind=1, steps=500, radius=2 * np.pi, p=(0.,)), lamps=[lamp((-.8, -.35, .75), .25, 1.)], spp=32)
    return m.paint((np.where(m.side > .5, .55, .35) + .4 * m.mark) * np.minimum(m.light, 1) ** .5 + .4 * (1 - m.face) ** 3, "lagon")


@picture("sextique-de-barth")
def barth():
    m = matt(1080, 900, (4.4, -4.8, 3.2), (0, 0, 0), 33, solid=dict(kind=2, steps=300, radius=math.sqrt(3) - 1e-4), lamps=[lamp((-.6, -.55, .75), .25, 1.)], spp=32)
    return m.paint((.25 + .75 * m.mark ** 1.5) * np.minimum(m.light, 1) ** .5, "aurore")


def clebsch_forms(p=1., q=0., r=.6, s=1., alpha=1.):
    """The five forms x0..x4, of sum zero, as rows (a, b, c, d) of a X + b Y + c Z + d."""
    f = np.zeros((5, 4))
    for k in range(3):
        f[k] = alpha * math.cos(2 * np.pi * k / 3), alpha * math.sin(2 * np.pi * k / 3), -(p - r) / 3, -(q + s) / 3
    f[3] = 0, 0, p, q
    f[4] = 0, 0, -r, s
    return f


def clebsch_lines():
    """The 27 lines of x0^3 + ... + x4^3 = 0, x0 + ... + x4 = 0: two points each, in the coordinates x0..x4."""
    out = []
    for m in range(5):
        a, b, c, d = [k for k in range(5) if k != m]
        for i, j, k, l in ((a, b, c, d), (a, c, b, d), (a, d, b, c)):
            u, v = np.zeros(5), np.zeros(5); u[i], u[j] = 1, -1; v[k], v[l] = 1, -1
            out.append((u, v))
    seen = set()
    for s in itertools.permutations(range(5)):
        key = min(tuple((e * t + o) % 5 for t in s) for e in (1, -1) for o in range(5))
        if key not in seen:
            seen.add(key); z = np.exp(2j * np.pi * np.array(key) / 5)
            out.append((z.real, z.imag))
    return out


@picture("cubique-de-clebsch")
def clebsch(form=clebsch_forms(), radius=2.9, eye=(-7.8, -6.7, 3.4)):
    rods = []
    for u, v in clebsch_lines():
        a, b = affine(form, u, v)
        k = -(a @ b); h = radius ** 2 - np.sum((a + k * b) ** 2)
        if h > 0:
            e = math.sqrt(h) * .999
            rods.append(a + (k + np.linspace(-e, e, 100))[:, None] * b)
    assert len(rods) == 27
    c = style.Canvas(style.camera(eye, (0, 0, -.12), 36.5, 1080, 900, shift=(.05, 0)), 3)
    implicit_film(c, dict(kind=3, steps=200, radius=radius, p=form.ravel()), "glace", (0, 0, .11, 0, .44), .2)
    c.threads(np.array(rods), style.glow(.95, "glace"), 1.4)
    return c.picture(1.4)


def affine(form, u, v):
    """A line of the projective space, given by two points in x0..x4, as a point and a unit vector of X, Y, Z."""
    m = np.vstack([form[:4], [0, 0, 0, 1.]])                                             # X, Y, Z, 1 -> x0..x3 ; the last row gives the scale
    a = np.linalg.solve(form[:4], u[:4]); b = np.linalg.solve(form[:4], v[:4])           # homogeneous X, Y, Z, W
    if abs(a[3]) < abs(b[3]):
        a, b = b, a
    d = b[:3] - a[:3] * (b[3] / a[3])
    return a[:3] / a[3], d / np.linalg.norm(d)


@picture("mandelbulb")
def mandelbulb():
    m = matt(1080, 900, (1.6, -3.0, 1.3), (0, 0, 0), 42, solid=dict(kind=11, steps=900, radius=1.21, eps=5e-4, p=(8, 0, 0, 0, 0, 1.15, -.32)), bounces=1,
             lamps=[lamp((-.75, -.35, .75), .25, 1.3)])
    return m.paint((.3 + .7 * m.mark) * np.minimum(m.light, 1) ** .5, "feu")


@picture("julia-quaternions")
def quaternion_julia():
    m = matt(1080, 760, (.6, -4.3, 1.4), (.03, 0, 0), 37.5, solid=dict(kind=10, steps=3000, radius=1.7, eps=2.5e-4, p=(-.2, .6, .2, .2, 0., 2.2, -.55)),
             lamps=[lamp((-.7, -.3, .8), .25, 1.)])
    return m.paint((.3 + .7 * m.mark) * np.minimum(m.light, 1) ** .5, "orchidee")


@picture("eponge-de-menger")
def menger():
    n = np.ones(3) / math.sqrt(3)
    m = matt(1080, 900, (2.6, 3.4, 3.0), (-.05, -.05, 0), 38, solid=dict(kind=12, steps=300, radius=1.74, eps=4e-4, p=(4, *n, 0.)),
             lamps=[lamp((.3, .9, .9), .2, 1.)], spp=32)
    r = np.linalg.norm(m.p, axis=-1)
    return m.paint(np.where(m.side < .5, 1 - .3 * r, .25 + .4 * m.mark) * np.minimum(m.light, 1) ** .5, "aube")


def hopf_rings():
    """Circles z / w = constant of the unit 3-sphere, in stereographic projection, on three tori; with their place on the lap, 0 to 1."""
    t = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    for eta, n, lap in ((.62, 40, .62), (.92, 56, .80), (1.22, 66, 1.)):
        for k in range(n):
            x = 2 * np.pi * lap * k / n
            a, b, c, d = math.cos(eta) * np.cos(t + x), math.cos(eta) * np.sin(t + x), math.sin(eta) * np.cos(t), math.sin(eta) * np.sin(t)
            yield np.stack([c, d, b], 1) / (1 - a)[:, None], k / n


@picture("fibration-de-hopf")
def hopf():
    """162 threads; the tint goes from violet to cream and back along each torus."""
    q, k = map(np.array, zip(*hopf_rings())); c = style.Canvas(framed((4.5, -7, 5.5), (-.05, 0, -.32), 1080, 760, q), 3)
    c.threads(q, np.broadcast_to(style.glow(.36 + .5 * np.sin(np.pi * k) ** 2, "aurore")[:, None], q.shape) * 1.1, .85, True, 6.5, 13, .16)
    return c.picture(1.4, .1)


def torus_knot(p, q, n, big=2., small=.8, shift=0.):
    t = np.arange(n) * 2 * np.pi / n
    r = big + small * np.cos(q * t + shift)
    return np.stack([r * np.cos(p * t), r * np.sin(p * t), small * np.sin(q * t + shift)], 1)


@picture("noeud-torique")
def knot():
    """40 threads wound on the tube, nine turns; what the tube hides keeps 6 % of its light. Seen along the axis, or a strand that points at the eye looks cut."""
    n = 3600; x = torus_knot(3, 8, n); y = wound(x, .235, 40, 9); c = style.Canvas(framed((0, 0, 9.3), (0, 0, 0), 1080, 960, y, .93, (0, 1, 0)), 3)
    seen = nearest(c, tube(x, .235, 0., sides=48)); col = style.glow(.32 + .5 * np.sin(np.pi * np.arange(n) / n) ** 2, "aube")
    c.threads(y, col * (.07 + 1.08 * seen(y))[..., None], .85, True, 8.2, 10.8, .3)
    return c.picture(1.4, .1)


def borromean_rings():
    t = np.linspace(0, 2 * np.pi, 400, endpoint=False); a, b, o = 1.62 * np.cos(t), np.sin(t), 0 * t
    return np.stack([a, b, o], 1), np.stack([o, a, b], 1), np.stack([b, o, a], 1)


@picture("anneaux-borromeens")
def borromean(tones=(("aurore", .82), ("aurore", .56), ("aurore", .37))):
    """30 threads wound on each ring, six turns; three tones of one gradient, far apart in lightness."""
    x = borromean_rings(); y = [wound(r, .2, 30, 6) for r in x]; c = style.Canvas(framed((3.8, -5., 3.9), (0, 0, 0), 1080, 900, y, .93), 3)
    seen = nearest(c, join(*(tube(r, .2, 0., sides=48) for r in x)))
    for q, (name, t) in zip(y, tones):
        c.threads(q, style.glow(t, name) * (.08 + 1.22 * seen(q))[..., None], .95, True, 5.4, 9, .3)
    return c.picture(1.4, .1)


def trefoil_link(n=1500):
    """The curve z^2 + w^3 = 0 of the unit 3-sphere, in stereographic projection."""
    m = brentq(lambda r: r ** 3 + r * r - 1, 0, 1); t = np.arange(n) * 2 * np.pi / n
    z, w = m ** 1.5 * np.exp(1j * (3 * t + np.pi / 2)), m * np.exp(2j * t)
    return np.stack([w.real, w.imag, z.real], 1) / (1 - z.imag)[:, None]


def milnor_fibre(far=3.6, nx=241, nt=161):
    """z^2 + w^3 real and positive on the unit 3-sphere, in six patches: z = cosh q, w = (-i sinh q)^(2/3) times roots of unity, brought to the sphere by
    (m^3/2 z, m w)."""
    s, u = np.linspace(-1, 1, nx), np.linspace(0, 1, nt); u = u ** 1.5 / (u ** 1.5 + (1 - u) ** 1.5)       # close-set where z or w vanishes
    x, t = np.meshgrid(far * np.sign(s) * np.abs(s) ** 1.5, np.pi / 2 * u, indexing="ij"); q = x + 1j * t; v = -1j * np.sinh(q)
    for i, j in itertools.product(range(2), range(3)):
        z, w = (-1) ** i * np.cosh(q), np.exp(2j * np.pi * j / 3) * np.abs(v) ** (2 / 3) * np.exp(2j / 3 * np.angle(v)); a, b = np.abs(z) ** 2, np.abs(w) ** 2
        m = 1 / np.maximum(np.cbrt(a), np.sqrt(b))
        for _k in range(40):                                                                   # Newton: a m^3 + b m^2 = 1, from above
            m = m - (a * m ** 3 + b * m * m - 1) / (3 * a * m * m + 2 * b * m)
        yield z * m ** 1.5, w * m


@picture("surface-de-seifert")
def seifert():
    """A film, rose on one side and lilac on the other, eleven lines on each patch, and the knot that bounds it."""
    knot = trefoil_link(3000); c = style.Canvas(framed((3., -7., 3.9), (0, 0, -.05), 1080, 760, knot, .93), 2)
    for z, w in milnor_fibre():
        p = np.stack([w.real, w.imag, z.real], -1) / (1 - z.imag)[..., None]; n = np.cross(np.gradient(p, axis=0), np.gradient(p, axis=1))
        t = .3 + .12 * np.linalg.norm(p, axis=-1); lilac, rose = (style.glow(t, g) for g in style.SIGNED["rose-lilas"])
        c.veil(p, np.where((np.sum(n * c.cam.rays(p), -1) > 0)[..., None], rose, lilac), .32, 7)
        c.threads(p[20:240:20], style.glow(.6, "orchidee") * .3, .7)
    c.threads(knot, style.glow(.86, "orchidee") * 1.2, 2., True)
    return c.picture(1.7, .13)


@picture("coquille-spirale")
def shell():
    k, n = math.log(3.0) / (2 * np.pi), 24                                                 # 28 ribs a turn, n rows of points a rib
    f, s = np.meshgrid(np.linspace(-14 * np.pi, 0, 196 * n + 1), np.arange(400) * 2 * np.pi / 400, indexing="ij")
    g = np.exp(k * f)
    rib = 1 + .02 * np.cos(28 * f)
    r, z = 1.15 + np.cos(s) * rib, -2.2 + 1.1 * np.sin(s) * rib
    p = np.stack([g * r * np.cos(f), g * r * np.sin(f), g * z], -1)
    c = style.Canvas(style.camera((3.4, 7.6, 1.6), (.15, 0, -1.66), 27, 1080, 900, shift=(.077, 0)), 3)
    age = np.clip(.9 + .62 * f / (6 * np.pi), .15, 1)
    c.veil(p, style.glow(.52 * age, "aube"), .16, 9, (False, True))
    c.threads(p[::n], style.glow(age[::n], "aube") * .7, np.clip(1.5 * g[::n, 0] ** .4, .35, 1.5)[:, None], True, 6.5, 10, .25)
    c.threads(p[-1], style.glow(.97, "aube"), 2.2, True)
    return c.picture(1.5)


def loxodromes(a, tau):
    """Inside one of the twelve bands of the sphere: longitude a, tangent of the half colatitude from the pole of contact."""
    return np.abs((a - 1.1 * np.log(tau) + np.pi / 12) % (np.pi / 6) - np.pi / 12) < .13


@picture("ombre-stereographique")
def stereographic():
    """Each ray of sight is followed: outside of a band (black, but for its rim), inside of a band, then the table, lit where the light finds a gap."""
    f = np.linspace(0, 2 * np.pi, 200); disc = np.stack([3.9 * np.cos(f), 3.9 * np.sin(f), 0 * f], 1)
    c = style.Canvas(framed((2., -6., 5.6), (0, 0, .3), 1080, 800, np.concatenate([disc, [[0, 0, 2.2]]]), .97), 3); m, k = c.cam, c.k; h, w = c.light.shape[:2]
    tone = lambda e: style.glow(np.clip((np.cbrt(e) - .45) / .55, 0, 1) ** .8, "feu")                   # e: light received, 1 where the sphere touches the table
    for j in range(0, h, 180):
        y, x = np.mgrid[j:min(j + 180, h), 0:w] + .5
        d = m.f * m.s + (x / k - m.w * (.5 + m.shift[0]))[..., None] * m.r - (y / k - m.h * (.5 + m.shift[1]))[..., None] * m.u; d /= np.linalg.norm(d, axis=-1, keepdims=True)
        o = m.eye - [0, 0, 1]; b = d @ o; e = b * b - (o @ o - 1); free, out = np.ones(b.shape, bool), np.zeros(d.shape)
        for side in (-1, 1):
            q = o + (-b + side * np.sqrt(np.maximum(e, 0)))[..., None] * d; high = np.clip(q[..., 2], -1 + 1e-12, 1 - 1e-12)
            on = free & (e > 0) & loxodromes(np.arctan2(q[..., 1], q[..., 0]), np.sqrt((1 + high) / (1 - high))); free &= ~on
            out[on] = tone(.6 / np.linalg.norm(q[on] - [0, 0, 1], axis=-1)) if side > 0 else style.glow(.25 * (1 - np.abs(np.sum(q * d, -1)[on])) ** 4, "feu")
        q = m.eye - m.eye[2] / np.minimum(d[..., 2:], -1e-9) * d; r = np.hypot(q[..., 0], q[..., 1])
        lit = free & (d[..., 2] < 0) & ~loxodromes(np.arctan2(q[..., 1], q[..., 0]), r / 2); out[lit] = tone((1 + r[lit] ** 2 / 4) ** -1.5); c.light[j:j + 180] = out
    return c.picture(2., .08)


@picture("hyperboloide-de-droites")
def hyperboloid():
    """Two families of 60 straight threads, light at the waist and dark at the ends."""
    u = np.linspace(0, 1, 200)[:, None]; a = np.arange(60)[:, None] * np.pi / 30; rods = []
    for sign in (1, -1):
        e, f = a - sign * np.pi / 3, a + sign * np.pi / 3
        rods.append((1 - u) * np.stack([np.cos(e), np.sin(e), 0 * a - 1.25], -1) + u * np.stack([np.cos(f), np.sin(f), 0 * a + 1.25], -1))
    rods = np.concatenate(rods); c = style.Canvas(framed((2.2, -5.2, 2.2), (0, 0, -.09), 1080, 1000, rods), 3)
    c.threads(rods, style.glow(.84 - .54 * np.abs(2 * u[:, 0] - 1), "feu"), 1.1, False, 4.8, 7.2, .3)
    return c.picture(1.35, .11)


@picture("phyllotaxie")
def phyllotaxis():
    n = 620; parts = []
    k = np.arange(1, n + 1); r = np.sqrt(k / n); f = k * np.pi * (3 - math.sqrt(5))
    for a, b, i in zip(r, f, k):
        parts.append(ball((a * math.cos(b), a * math.sin(b), .42 * (1 - a * a) ** 1.0), .9 / math.sqrt(n) * (.75 + .4 * a), linear(colour(.98 - .72 * a, "or")), n=14))
    return shot(1080 * style.SCALE, 760 * style.SCALE, (0, -1.9, 2.7), (0, -.2, .04), 45, join(*parts), rough=.6, gloss=0., spp=24 // style.SCALE)


def hilbert3(order):
    """Skilling's algorithm: the corners of the cube of side 2^order in the order of Hilbert's curve."""
    out = []
    for h in range(8 ** order):
        x = [0, 0, 0]
        for b in range(3 * order):
            if h >> (3 * order - 1 - b) & 1:
                x[b % 3] |= 1 << (order - 1 - b // 3)
        t = x[2] >> 1
        for i in (2, 1):
            x[i] ^= x[i - 1]
        x[0] ^= t
        q = 2
        while q != 1 << order:
            m = q - 1
            for i in (2, 1, 0):
                if x[i] & q:
                    x[0] ^= m
                else:
                    t = (x[0] ^ x[i]) & m; x[0] ^= t; x[i] ^= t
            q <<= 1
        out.append(x)
    return np.array(out, float)


def smooth_corners(p, r=.42, n=13):
    """Quarter turns of radius r in place of the right angles of a lattice path."""
    out = [p[:1]]
    f = np.linspace(0, np.pi / 2, n)[:, None]
    for a, b, c in zip(p[:-2], p[1:-1], p[2:]):
        u, v = b - a, c - b
        out.append(b[None] if u @ v > .5 else b - r * u + r * (np.sin(f) * u + (1 - np.cos(f)) * v))
    return np.concatenate(out + [p[-1:]])


@picture("courbe-de-hilbert")
def hilbert():
    """14 threads wound on the tube, the light grows along the curve; what the tube hides is not drawn."""
    x = smooth_corners(hilbert3(3)) - 3.5; s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))])
    m = np.linspace(0, s[-1], 6000); x = np.stack([np.interp(m, s, v) for v in x.T], 1)
    r = .27 * np.sqrt(1 - (1 - np.minimum(np.minimum(m, s[-1] - m) / .27, 1)) ** 2) + 1e-4; y = wound(x, r, 14, 28, False)       # round ends
    c = style.Canvas(framed((11, -15, 10.5), (0, 0, -.45), 1080, 900, y), 3); seen = nearest(c, tube(x, r, 0., False, 32))
    c.threads(y, style.glow(.28 + .6 * m / s[-1], "glace") * 1.4 * seen(y, .1)[..., None], .9, False, 15, 26, .1)
    return c.picture(1.5, .09)


# ---------------------------------------------------------------- plane curves
def lines(x, y, w, h, half=.7, value=1.):
    """One polyline of brightness value, one or one a point, added to a dark picture; NaN lifts the pen."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    val = np.broadcast_to(np.asarray(value, np.float32), x.shape)
    ok = np.isfinite(x[:-1] + x[1:] + y[:-1] + y[1:])
    buf = np.zeros((h, w), np.float32)
    call("segments", ("l", int(ok.sum())), *(np.ascontiguousarray(a[ok]) for a in (x[:-1], y[:-1], x[1:], y[1:])),
         np.ascontiguousarray(val[:-1][ok]), ("d", half), w, h, buf)
    return buf


@picture("courbes-de-lissajous")
def lissajous():
    k = style.SCALE; w, h = 2160 * k, 1440 * k; t = np.linspace(0, 2 * np.pi, 4001)
    im = np.zeros((h, w), np.float32)
    for f in np.linspace(.12, .62, 34):
        im += lines(w / 2 + .47 * w * np.sin(3 * t + f), h / 2 + .47 * h * np.sin(4 * t), w, h, k, .85)
    return shrink(colour(1 - np.exp(-1.1 * im), "braise"), 2)


@picture("harmonographe")
def harmonograph():
    """x and y: two damped pendulums each, frequencies nearly in the ratio 2 to 3."""
    k = style.SCALE; w, h = 2160 * k, 1440 * k; t = np.linspace(0, 330, 90001); e = np.exp(-.008 * t)
    swing = lambda *terms: e * sum(a * np.sin(f * t + q) for a, f, q in terms)
    x = swing((.658, 2., 5.474), (.873, 2.005, 3.416)); y = swing((.990, 3., 5.666), (.622, 3.002, 2.997))
    fit = lambda v: (v - (v.max() + v.min()) / 2) / np.ptp(v)
    im = lines(w / 2 + .95 * w * fit(x), h / 2 + .95 * h * fit(y), w, h, .95 * k, .8 - .35 * t / 330)
    return shrink(colour(1 - np.exp(-1.2 * im), "ocean"), 2)


@picture("table-de-multiplication")
def times_table():
    w, h, n = 2160 * style.SCALE, 1800 * style.SCALE, 1000
    a = 2 * np.pi * np.arange(n) / n; b = 7 * a; r = .485 * h
    x = np.stack([np.cos(a), np.cos(b), np.full(n, np.nan)], 1).ravel(); y = np.stack([np.sin(a), np.sin(b), np.full(n, np.nan)], 1).ravel()
    im = lines(w / 2 + r * y, h / 2 - r * x, w, h, .8 * style.SCALE, .42)
    return shrink(colour(1 - np.exp(-im), "braise"), 2)


# ---------------------------------------------------------------- checks
def linking(a, b):
    """Gauss's integral for two closed curves given by their points."""
    da, db = np.roll(a, -1, 0) - a, np.roll(b, -1, 0) - b
    r = (a + da / 2)[:, None] - (b + db / 2)[None]
    return np.sum(np.einsum("ijk,ijk->ij", r, np.cross(da[:, None], db[None])) / np.linalg.norm(r, axis=-1) ** 3) / (4 * np.pi)


def gap(a, b):
    return np.min(np.linalg.norm(a[:, None] - b[None], axis=-1))


@check("ruban-de-mobius")
def _():
    v = np.linspace(-.46, .46, 9); a, b = mobius_points(np.array([[0.], [2 * np.pi]]), v)
    return f"the end is the start turned by half a turn: {np.abs(b - a[::-1]).max():.1e}"


@check("bouteille-de-klein")
def _():
    f = np.linspace(0, 2 * np.pi, 50); e = 1e-7
    a, b = klein_points(np.array([[e]]), f)[0], klein_points(np.array([[2 * np.pi - e]]), np.pi - f)[0]
    t = np.linspace(.3, 2 * np.pi - .3, 9001); x1, z1 = 20 * np.sin(t), 11 * (np.cos(t) - np.cos(2 * t))
    k = np.abs(x1 * 11 * (2 * np.sin(2 * t) - np.sin(t)) - z1 * 20 * np.cos(t)) / np.hypot(x1, z1) ** 3
    r = 5 - .5 * (t - np.pi) * np.sqrt(t * (2 * np.pi - t))
    return f"the two ends match, one turned over: {np.abs(a - b).max():.1e}; radius times curvature at most {np.max(k * r):.2f}: no fold"


@check("tranche-de-calabi-yau")
def _():
    patches = [calabi(a, b)[:2] for a, b in itertools.product(range(5), repeat=2)]; m = 30
    worst = max(np.abs(z1 ** 5 + z2 ** 5 - 1).max() for z1, z2 in patches)
    half = np.array([np.stack([z1[side, k], z2[side, k]], -1) for z1, z2 in patches for k in (0, -1) for side in (slice(m, None), slice(m, None, -1))])
    shared = {int(np.sum(np.abs(half - h).max((1, 2)) < 1e-6)) for h in half}
    return f"z1^5 + z2^5 - 1 at most {worst:.1e}; {len(half)} inner half edges, each one in {shared} patches"


@check("surface-de-boy")
def _():
    w = np.random.default_rng(1).uniform(.2, 1, 500) * np.exp(1j * np.random.default_rng(2).uniform(0, 7, 500))
    return f"w and -1/conj(w) give one point: {np.abs(boy_points(w) - boy_points(-1 / np.conj(w))).max():.1e}"


@check("gyroide")
def _():
    """Mean curvature of the level surface, against the size of the principal curvatures."""
    q = np.random.default_rng(1).uniform(-np.pi, np.pi, (4000, 3))
    f = lambda q: np.sin(q[:, 0]) * np.cos(q[:, 1]) + np.sin(q[:, 1]) * np.cos(q[:, 2]) + np.sin(q[:, 2]) * np.cos(q[:, 0])
    e = np.eye(3) * 1e-4
    grad = lambda q: np.stack([(f(q + d) - f(q - d)) / 2e-4 for d in e], 1)
    for _k in range(30):
        g = grad(q); q = q - (f(q) / np.sum(g * g, 1))[:, None] * g
    g = grad(q); n = np.linalg.norm(g, axis=1); u = g / n[:, None]
    hess = np.stack([(grad(q + d) - grad(q - d)) / 2e-4 for d in e], 1)
    pr = np.eye(3) - u[:, :, None] * u[:, None, :]
    s = np.einsum("nij,njk,nkl->nil", pr, hess, pr) / n[:, None, None]
    mean = np.trace(s, axis1=1, axis2=2) / 2; size = np.sqrt(np.sum(s * s, (1, 2)) / 2)
    return f"mean curvature, root mean square: {np.sqrt(np.mean(mean ** 2)):.4f}, against {np.sqrt(np.mean(size ** 2)):.3f} for the principal ones"


@check("sextique-de-barth")
def _():
    g = (1 + math.sqrt(5)) / 2
    two = {tuple(np.round(np.roll(v, k), 12)) for v in itertools.product((-1, 0, 1), repeat=3) if sum(map(abs, v)) == 1 for k in range(3)}
    two |= {tuple(np.round(np.roll(np.array([a * g, b / g, c]) / 2, k), 12)) for a, b, c in itertools.product((-1, 1), repeat=3) for k in range(3)}
    three = {tuple(map(float, v)) for v in itertools.product((-1, 1), repeat=3)}
    three |= {tuple(np.round(np.roll([a / g, b * g, 0], k), 12)) for a, b in itertools.product((-1, 1), repeat=2) for k in range(3)}
    f = lambda q: lib().probe(2, np.zeros(32).ctypes.data_as(ctypes.c_void_p), np.ascontiguousarray(q, float).ctypes.data_as(ctypes.c_void_p))
    worst = max(max(abs(f(np.array(v))), *(abs(f(v + e) - f(v - e)) / 2e-5 for e in np.eye(3) * 1e-5)) for v in list(two) + list(three))
    return f"{len(two)} nodes at distance 1, {len(three)} at distance sqrt(3): value and gradient at most {worst:.1e}"


@check("cubique-de-clebsch")
def _():
    form, worst, far = clebsch_forms(), 0., 0.
    for u, v in clebsch_lines():
        a, b = affine(form, u, v); far = max(far, np.linalg.norm(a - (a @ b) * b))
        for t in np.linspace(-3, 3, 9):
            y = form @ np.append(a - (a @ b) * b + t * b, 1); worst = max(worst, abs(np.sum(y ** 3)), abs(y.sum()))
    return f"{len(clebsch_lines())} lines, on the surface to {worst:.1e}, the farthest at {far:.2f} from the centre"


def _bound(kind, p, radius, inside):
    """The distance bound of a fractal against the distance to the nearest point known to be inside."""
    f = lambda q: lib().probe(kind, np.ascontiguousarray(np.concatenate([p, np.zeros(32 - len(p))])).ctypes.data_as(ctypes.c_void_p),
                              np.ascontiguousarray(q, float).ctypes.data_as(ctypes.c_void_p))
    g = np.linspace(-radius, radius, 90); q = np.stack(np.meshgrid(g, g, g), -1).reshape(-1, 3)
    d = np.array([f(v) for v in q]); core = q[inside(q)]
    out = q[d > .02][::97]
    true = np.array([np.min(np.linalg.norm(core - v, axis=1)) for v in out]); mine = d[d > .02][::97]
    return f"{len(out)} points: bound over the distance to the set, at most {np.max(mine / true):.2f} (1 or less: no overshoot)"


@check("mandelbulb")
def _():
    def inside(c):
        z = np.zeros_like(c)
        for _k in range(8):
            r = np.linalg.norm(z, axis=1); th = 8 * np.arccos(np.clip(z[:, 2] / np.maximum(r, 1e-300), -1, 1)); ph = 8 * np.arctan2(z[:, 1], z[:, 0])
            z = np.minimum(r, 9)[:, None] ** 8 * np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], 1) + c
        return np.linalg.norm(z, axis=1) < 2
    return _bound(11, [8.], 1.3, inside)


@check("julia-quaternions")
def _():
    """No solid core here, c is outside the Mandelbrot set: walk down the estimate to the set; the way walked is at least the distance.
    The estimate passes it at about one point in a hundred near the set: the picture made with steps of half the length is the same, but for its grain."""
    par = np.array([-.2, .6, .2, .2] + [0.] * 28); f = lambda q: lib().probe(10, par.ctypes.data_as(ctypes.c_void_p), np.ascontiguousarray(q).ctypes.data_as(ctypes.c_void_p))
    rng = np.random.default_rng(4); ratio = []
    while len(ratio) < 1500:
        q0 = rng.uniform(-1.6, 1.6, 3); d0 = f(q0); q, d = q0, d0
        if d0 < .01:
            continue
        for _k in range(400):
            e = .02 * d; g = np.array([f(q + e * u) - f(q - e * u) for u in np.eye(3)]); n = np.linalg.norm(g)
            if d < 1e-5 or n == 0:
                break
            q = q - .5 * d * g / n; d = f(q)
        if d < 1e-5:
            ratio.append(d0 / np.linalg.norm(q - q0))
    return f"{len(ratio)} points: estimate over the way to the set, median {np.median(ratio):.2f}, at most {max(ratio):.2f}, over 1 at {np.mean(np.array(ratio) > 1):.2%} of them"


@check("eponge-de-menger")
def _():
    """Hits of the cubes of step 4, by the digits in base 3, against the sign of the distance."""
    q = np.random.default_rng(3).uniform(-1, 1, (4000, 3)); k = np.floor((q + 1) / 2 * 81).astype(int); solid = np.ones(4000, bool)
    for _k in range(4):
        solid &= np.sum(k % 3 == 1, 1) < 2; k //= 3
    f = np.array([lib().probe(12, np.array([4., 0, 0, 0, 9.] + [0.] * 27).ctypes.data_as(ctypes.c_void_p), v.ctypes.data_as(ctypes.c_void_p)) for v in q])
    return f"{np.sum((f < 0) != solid)} disagreements over 4000 points; solid share {solid.mean():.3f}, (20/27)^4 = {(20 / 27) ** 4:.3f}"


@check("fibration-de-hopf")
def _():
    rings = [r for r, _k in hopf_rings()]; rng = np.random.default_rng(1)
    link = {round(linking(rings[a], rings[b]), 2) for a, b in (rng.choice(len(rings), 2, replace=False) for _k in range(60))}
    flat = max(np.linalg.svd(r - r.mean(0))[1][2] for r in rings); free = min(gap(a[::3], b[::3]) for a, b in itertools.combinations(rings, 2))
    return f"{len(rings)} rings, 60 pairs of linking number {link}; off their plane by {flat:.1e}; at least {free:.4f} apart"


@check("noeud-torique")
def _():
    x = torus_knot(3, 8, 3000); d = np.linalg.norm(x[::6, None] - x[None, ::6], axis=-1); i = np.arange(500)
    far = np.minimum(np.abs(i[:, None] - i), 500 - np.abs(i[:, None] - i)) > 30
    return f"strands {d[far].min():.2f} apart for a tube of diameter 0.47; gcd(3, 8) = {math.gcd(3, 8)}"


@check("anneaux-borromeens")
def _():
    r = borromean_rings()
    return "linking " + ", ".join(f"{linking(r[a], r[b]):.3f}, gap {gap(r[a], r[b]):.2f}" for a, b in ((0, 1), (0, 2), (1, 2))) + " for a tube of diameter 0.40"


@check("surface-de-seifert")
def _():
    part = list(milnor_fibre()); edge = np.array([[z[i, ::k], w[i, ::k]] for z, w in part for i in (0, -1) for k in (1, -1)]); v = [z * z + w ** 3 for z, w in part]
    rim = np.array([np.stack([z[side, k], w[side, k]]) for z, w in part for k in (0, -1) for side in (slice(120, None), slice(120, None, -1))])
    shared = {int(np.sum(np.abs(rim - r).max((1, 2)) < 1e-6)) for r in rim}
    return (f"on the sphere to {max(np.abs(np.abs(z) ** 2 + np.abs(w) ** 2 - 1).max() for z, w in part):.1e}; z^2 + w^3: imaginary part at most {max(np.abs(x.imag).max() for x in v):.1e}, "
            f"real part at least {min(x.real.min() for x in v):.1e}, at most {np.abs(edge[:, 0] ** 2 + edge[:, 1] ** 3).max():.1e} on the last line before the knot; each inner half edge in {shared} patches")


@check("ombre-stereographique")
def _():
    psi = np.linspace(-2, 2, 9); lam = 1.1 * psi
    q = np.stack([np.cos(lam) / np.cosh(psi), np.sin(lam) / np.cosh(psi), np.tanh(psi) + 1], 1)
    s = q[:, :2] * (2 / (2 - q[:, 2]))[:, None]
    on = [bool(loxodromes(np.arctan2(p[1], p[0]), np.hypot(*p) / 2)) for p in s]
    return f"shadow radius against 2 exp(latitude): {np.abs(np.hypot(*s.T) - 2 * np.exp(psi)).max():.1e}; angle to the meridian {math.degrees(math.atan(1.1)):.1f} degrees; middle of a band in the shadow of a band: {all(on)}"


@check("hyperboloide-de-droites")
def _():
    a, b = -np.pi / 3, np.pi / 3; u = np.linspace(0, 1, 101)[:, None]; q = (1 - u) * [math.cos(a), math.sin(a), -1.25] + u * [math.cos(b), math.sin(b), 1.25]
    return f"x^2 + y^2 - 0.75 (z / 1.25)^2 = {np.ptp(q[:, 0] ** 2 + q[:, 1] ** 2 - .75 * (q[:, 2] / 1.25) ** 2):.1e} away from a constant, waist {np.hypot(q[50, 0], q[50, 1]):.3f}"


@check("phyllotaxie")
def _():
    """Steps of number to the two nearest earlier balls, on the dome: the numbers of spirals. On a flat head, 89 would already show at the rim."""
    k = np.arange(1, 621); a = np.sqrt(k / 620); f = k * np.pi * (3 - math.sqrt(5)); q = np.stack([a * np.cos(f), a * np.sin(f), .42 * (1 - a * a)], 1); out = {}
    for lo, hi in ((60, 150), (150, 300), (300, 500), (500, 620)):
        steps = [i - j for i in range(lo, hi) for j in np.argsort(np.linalg.norm(q[:i] - q[i], axis=1))[:2]]
        v, c = np.unique(steps, return_counts=True); out[f"{lo}-{hi}"] = {int(a): int(b) for a, b in zip(v, c) if b > 9}
    return str(out)


@check("courbe-de-hilbert")
def _():
    x = hilbert3(3)
    return f"{len(np.unique(x, axis=0))} distinct cells of {8 ** 3}, steps of length {set(np.linalg.norm(np.diff(x, axis=0), axis=1))}"


@check("table-de-multiplication")
def _():
    """Envelope of the chords a -> 7 a: contact point of neighbouring chords against the epicycloid of six cusps."""
    a = np.linspace(.1, .9, 7); e = 1e-5
    def meet(a):
        p, q, r, s = np.exp(1j * a), np.exp(7j * a), np.exp(1j * (a + e)), np.exp(7j * (a + e))
        d, f = q - p, s - r; t = np.imag(np.conj(f) * (r - p)) / np.imag(np.conj(f) * d); return p + t * d
    return f"{max(abs(meet(v) - (7 * np.exp(1j * v) + np.exp(7j * v)) / 8) for v in a):.1e}; cusps at {abs((7 - 1) / 8):.2f} of the radius"


if __name__ == "__main__":
    args = sys.argv[1:]
    out = OUT
    if "--out" in args:
        k = args.index("--out"); out = Path(args[k + 1]); out.mkdir(parents=True, exist_ok=True); del args[k:k + 2]
    if "--fast" in args:
        FAST = True; args.remove("--fast")
    if "--list" in args:
        print("\n".join(PICTURES)); sys.exit()
    table = CHECKS if "--check" in args else PICTURES
    big, names = "--large" in args, [a for a in args if a not in ("--check", "--large")] or list(table)
    for name in names:
        t0 = time.time()
        r = table[name]() if table is CHECKS else style.large(name, table[name]) if big else style.save(name, table[name](), 170_000, out)
        print(f"{name}: {r}, {time.time() - t0:.0f} s", flush=True)
