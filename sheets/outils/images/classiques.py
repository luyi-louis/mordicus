#!/usr/bin/env python3
"""Compute the classic pictures of the picture of the day: Images/<id>.webp.

Penrose tilings, Sierpinski, cardioids, impossible figures, a simulated collision, strange attractors, ruled surfaces.

Usage:  python3 -B outils/images/classiques.py [--out DIR] [--fast] [id ...]   compute (every picture by default)
        python3 -B outils/images/classiques.py --check [id ...]                checks of the mathematics, nothing written
        python3 -B outils/images/classiques.py --large [id ...]                twice the points each way, in Images/grand/
        python3 -B outils/images/classiques.py --list

Needs numpy, scipy, Pillow and a C compiler named cc with OpenMP: the loops that numpy cannot vectorise (ray tracing, trajectories) are the C text KERNELS, compiled into a temporary folder.
Solids are path traced: triangles and round rods in a bounding volume hierarchy, lamps, sky; light met
after a bounce is capped, against sparks.
The captions are in Images/classiques.json. Colour: lightness carries the information, never the hue alone."""
# SPDX-License-Identifier: Apache-2.0
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
import ctypes, math, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np
from scipy import ndimage
import style

ROOT = Path(__file__).resolve().parent.parent.parent
OUT = ROOT / "Images"
PICTURES, CHECKS = {}, {}
FAST = False                    # --fast: few rays, to choose a view
PHI = (1 + math.sqrt(5)) / 2


def picture(name):
    return lambda f: PICTURES.setdefault(name, f)


def check(name):
    """The function yields (what, value, limit): the check holds when |value| <= limit."""
    return lambda f: CHECKS.setdefault(name, f)


# ---------------------------------------------------------------- C kernels
KERNELS = r"""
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
static inline V mad(V a, V d, float t) { return v3(a.x + d.x * t, a.y + d.y * t, a.z + d.z * t); }
static inline V mix(V a, V b, float t) { return add(mul(a, 1 - t), mul(b, t)); }
static inline float dot(V a, V b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline V cross(V a, V b) { return v3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x); }
static inline V unit(V a) { return mul(a, 1 / sqrtf(dot(a, a) + 1e-30f)); }

/* ---- samples: points of the plastic-number sequence, reordered for each pixel and dimension (Kensler's permutation) */
static inline uint32_t mix32(uint32_t x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; return x ^ (x >> 16); }
static uint32_t shuffle(uint32_t i, uint32_t l, uint32_t p) {
    uint32_t w = l - 1; w |= w >> 1; w |= w >> 2; w |= w >> 4; w |= w >> 8; w |= w >> 16;
    do {
        i ^= p; i *= 0xe170893du; i ^= p >> 16; i ^= (i & w) >> 4; i ^= p >> 8; i *= 0x0929eb3fu; i ^= p >> 23;
        i ^= (i & w) >> 1; i *= 1 | p >> 27; i *= 0x6935fa69u; i ^= (i & w) >> 11; i *= 0x74dcb303u;
        i ^= (i & w) >> 2; i *= 0x9e501cc3u; i ^= (i & w) >> 2; i *= 0xc860a3dfu; i &= w; i ^= i >> 5;
    } while (i >= l);
    return (i + p) % l;
}
typedef struct { uint32_t seed, i, n, dim; } Q;
static void draw2(Q *q, float *a, float *b) {
    uint32_t s = mix32(q->seed + 0x9e3779b9u * ++q->dim), k = shuffle(q->i, q->n, s), t = mix32(s ^ 0xa511e9b3u);
    double u = k * 0.7548776662466927 + (s >> 8) / 16777216., v = k * 0.5698402909980532 + (t >> 8) / 16777216.;
    *a = (float)fmin(u - floor(u), .9999999); *b = (float)fmin(v - floor(v), .9999999);
}

/* ---- the scene. kind 0: triangle a b c, normals n?, colours c?; kind 1: rod from a to b, radius c.x, colours at a and b */
typedef struct { V a, b, c, na, nb, nc, ca, cb, cc; float kind, mat, spare; } Prim;
typedef struct { float f0, rough, mirror, glow; } Mat;
typedef struct { float lo[3], hi[3]; int a, n; } Node;
static const Prim *S; static const Mat *M; static Node *B; static int NB, *ID; static float *BB;

static void grow(float *lo, float *hi, const float *b) { for (int k = 0; k < 3; k++) { lo[k] = fminf(lo[k], b[k]); hi[k] = fmaxf(hi[k], b[3 + k]); } }
static void empty(float *lo, float *hi) { for (int k = 0; k < 3; k++) { lo[k] = 1e30f; hi[k] = -1e30f; } }
static float area(const float *lo, const float *hi) { float a = hi[0] - lo[0], b = hi[1] - lo[1], c = hi[2] - lo[2]; return a < 0 ? 0 : a * b + b * c + c * a; }
static void build(int node, int depth) {
    enum { K = 16 }; int a = B[node].a, n = B[node].n;
    empty(B[node].lo, B[node].hi); float cl[3], ch[3]; empty(cl, ch);
    for (int i = a; i < a + n; i++) {
        float *b = BB + 6 * ID[i], c[6]; grow(B[node].lo, B[node].hi, b);
        for (int k = 0; k < 3; k++) c[k] = c[3 + k] = .5f * (b[k] + b[3 + k]);
        grow(cl, ch, c);
    }
    if (n <= 2 || depth > 56) return;
    float best = area(B[node].lo, B[node].hi) * n; int bk = -1, bs = 0;
    for (int k = 0; k < 3; k++) {
        if (ch[k] - cl[k] < 1e-9f) continue;
        float lo[K][3], hi[K][3], right[K], l[3], h[3], s = K / (ch[k] - cl[k]); int cnt[K] = {0}, c = 0;
        for (int b = 0; b < K; b++) empty(lo[b], hi[b]);
        for (int i = a; i < a + n; i++) {
            float *q = BB + 6 * ID[i]; int b = (.5f * (q[k] + q[3 + k]) - cl[k]) * s; if (b > K - 1) b = K - 1;
            cnt[b]++; grow(lo[b], hi[b], q);
        }
        empty(l, h);
        for (int b = K - 1; b > 0; b--) { float m[6]; memcpy(m, lo[b], 12); memcpy(m + 3, hi[b], 12); if (cnt[b]) grow(l, h, m); c += cnt[b]; right[b] = c ? area(l, h) * c : 0; }
        empty(l, h); c = 0;
        for (int b = 0; b < K - 1; b++) {
            float m[6]; memcpy(m, lo[b], 12); memcpy(m + 3, hi[b], 12); if (cnt[b]) grow(l, h, m); c += cnt[b];
            float cost = area(l, h) * c + right[b + 1] + .4f * area(B[node].lo, B[node].hi);
            if (c && c < n && cost < best) { best = cost; bk = k; bs = b; }
        }
    }
    int m = 0;
    if (bk >= 0) {
        float s = K / (ch[bk] - cl[bk]); int i = a, j = a + n - 1;
        while (i <= j) {
            float *q = BB + 6 * ID[i]; int b = (.5f * (q[bk] + q[3 + bk]) - cl[bk]) * s; if (b > K - 1) b = K - 1;
            if (b <= bs) i++; else { int t = ID[i]; ID[i] = ID[j]; ID[j--] = t; }
        }
        m = i - a;
    }
    if (m == 0 || m == n) { if (n <= 8) return; m = n / 2; }
    int l = NB; NB += 2;
    B[l].a = a; B[l].n = m; B[l + 1].a = a + m; B[l + 1].n = n - m; B[node].a = l; B[node].n = 0;
    build(l, depth + 1); build(l + 1, depth + 1);
}
void scene(long n, const Prim *s, const Mat *m) {
    free(B); free(ID); S = s; M = m; NB = 1;
    B = malloc(sizeof(Node) * (2 * n + 1)); ID = malloc(4 * n); BB = malloc(24 * n);
    for (long i = 0; i < n; i++) {
        const Prim *p = s + i; float *b = BB + 6 * i, r = p->kind > 0 ? p->c.x : 0; const V *q = &p->a; ID[i] = i; empty(b, b + 3);
        for (int k = 0; k < (p->kind > 0 ? 2 : 3); k++) { float c[6] = {q[k].x - r, q[k].y - r, q[k].z - r, q[k].x + r, q[k].y + r, q[k].z + r}; grow(b, b + 3, c); }
        for (int k = 0; k < 3; k++) { b[k] -= 1e-5f; b[3 + k] += 1e-5f; }
    }
    B[0].a = 0; B[0].n = n; build(0, 0); free(BB);
}
typedef struct { float t, u, v; int id; } Hit;
static double rod(const Prim *p, V o, V d) {
    double s = dot(sub(p->a, o), d), r = p->c.x;                                  /* origin moved next to the rod */
    double ox = o.x + s * d.x - p->a.x, oy = o.y + s * d.y - p->a.y, oz = o.z + s * d.z - p->a.z;
    double bx = p->b.x - p->a.x, by = p->b.y - p->a.y, bz = p->b.z - p->a.z;
    double bb = bx * bx + by * by + bz * bz, bd = bx * d.x + by * d.y + bz * d.z, bo = bx * ox + by * oy + bz * oz;
    double od = ox * d.x + oy * d.y + oz * d.z, oo = ox * ox + oy * oy + oz * oz, a = bb - bd * bd, y = 0;
    if (a > 1e-12 * bb && bb > 0) {
        double b = bb * od - bo * bd, h = b * b - a * (bb * oo - bo * bo - r * r * bb);
        if (h < 0) return -1;
        double t = (-b - sqrt(h)) / a; y = bo + t * bd;
        if (y > 0 && y < bb) return t + s;
    } else y = bd > 0 ? -1 : 1;
    if (y > 0 && bb > 0) { ox -= bx; oy -= by; oz -= bz; od = ox * d.x + oy * d.y + oz * d.z; oo = ox * ox + oy * oy + oz * oz; }
    double h = od * od - oo + r * r; return h < 0 ? -1 : -od - sqrt(h) + s;
}
static int trace(V o, V d, float tmax, Hit *h) {
    float inv[3] = {1 / (fabsf(d.x) < 1e-12f ? 1e-12f : d.x), 1 / (fabsf(d.y) < 1e-12f ? 1e-12f : d.y), 1 / (fabsf(d.z) < 1e-12f ? 1e-12f : d.z)}, *oo = &o.x;
    int st[128], sp = 0, node = 0; h->t = tmax; h->id = -1;
    for (;;) {
        Node *q = B + node;
        if (q->n) {
            for (int i = q->a; i < q->a + q->n; i++) {
                const Prim *p = S + ID[i];
                if (p->kind > 0) { double t = rod(p, o, d); if (t > 1e-4 && t < h->t) { h->t = t; h->id = ID[i]; } continue; }
                V e = sub(p->b, p->a), f = sub(p->c, p->a), g = cross(d, f); float det = dot(e, g); if (fabsf(det) < 1e-14f) continue;
                float k = 1 / det; V s = sub(o, p->a); float u = dot(s, g) * k; if (u < 0 || u > 1) continue;
                V w = cross(s, e); float v = dot(d, w) * k; if (v < 0 || u + v > 1) continue;
                float t = dot(f, w) * k; if (t > 1e-4f && t < h->t) { h->t = t; h->u = u; h->v = v; h->id = ID[i]; }
            }
        } else {
            float en[2];
            for (int c = 0; c < 2; c++) {
                Node *r = B + q->a + c; float a = 0, b = h->t;
                for (int k = 0; k < 3; k++) { float x = (r->lo[k] - oo[k]) * inv[k], y = (r->hi[k] - oo[k]) * inv[k]; if (x > y) { float z = x; x = y; y = z; } if (x > a) a = x; if (y < b) b = y; }
                en[c] = a <= b * 1.00001f ? a : 1e30f;
            }
            int f = en[1] < en[0]; if (en[!f] < 1e29f) st[sp++] = q->a + !f; if (en[f] < 1e29f) { node = q->a + f; continue; }
        }
        for (;;) { if (!sp) return h->id >= 0; node = st[--sp]; break; }
    }
}
static void frame(V n, V *a, V *b) { *a = unit(fabsf(n.x) < .7f ? cross(n, v3(1, 0, 0)) : cross(n, v3(0, 1, 0))); *b = cross(n, *a); }
typedef struct { V eye, right, up, front; float field, ortho; V sky0, sky1; int nl; } View;
static V sky(const View *w, V d) { return mix(w->sky0, w->sky1, .5f + .5f * d.z); }
static float ggx(float nh, float a) { float a2 = a * a, d = nh * nh * (a2 - 1) + 1; return a2 / (PI * d * d); }
static float smith(float c, float a) { float a2 = a * a; return 2 * c / (c + sqrtf(a2 + (1 - a2) * c * c)); }

static V radiance(V o, V d, const View *w, const float *lamps, Q *q) {
    V sum = v3(0, 0, 0), thr = v3(1, 1, 1); int straight = 1, depth = 0;
    for (int n = 0; n < 40 && depth < 3; n++) {
        Hit h; if (!trace(o, d, 1e30f, &h)) return straight ? sum : add(sum, had(thr, sky(w, d)));
        const Prim *p = S + h.id; Mat m = M[(int)p->mat]; V x = mad(o, d, h.t), ng, ns, c; float ra, rb;
        if (p->kind > 0) {
            V e = sub(p->b, p->a); float l = dot(e, e), s = l > 0 ? dot(sub(x, p->a), e) / l : 0; s = s < 0 ? 0 : s > 1 ? 1 : s;
            ng = ns = unit(sub(x, mad(p->a, e, s))); c = mix(p->ca, p->cb, s);
        } else {
            float a = 1 - h.u - h.v; ng = unit(cross(sub(p->b, p->a), sub(p->c, p->a)));
            ns = unit(add(add(mul(p->na, a), mul(p->nb, h.u)), mul(p->nc, h.v))); c = add(add(mul(p->ca, a), mul(p->cb, h.u)), mul(p->cc, h.v));
            if (dot(ng, d) > 0) ng = mul(ng, -1);
            if (dot(ns, ng) < 0) ns = mul(ns, -1);
        }
        if (m.glow > 0) { sum = add(sum, had(thr, mul(c, m.glow))); if (m.glow > 50) return sum; }
        if (dot(ns, d) > -1e-3f) ns = ng;
        V on = mad(x, ng, 3e-4f), v = mul(d, -1);
        if (m.mirror > 0) { thr = had(thr, c); d = mad(d, ns, -2 * dot(d, ns)); o = on; continue; }
        float nv = fmaxf(dot(ns, v), 1e-3f), al = m.rough * m.rough; V spec = v3(m.f0, m.f0, m.f0), dif = c;
        int all = depth == 0 || w->nl < 2, one = 0;                               /* after a bounce, one lamp drawn at random stands for all */
        if (!all) { draw2(q, &ra, &rb); one = ra * w->nl; }
        for (int k = 0; k < w->nl; k++) {
            if (!all && k != one) continue;
            const float *L = lamps + 7 * k; V to = sub(v3(L[0], L[1], L[2]), x); float d2 = dot(to, to), dist = sqrtf(d2), s2 = L[3] * L[3] / d2, cm = sqrtf(fmaxf(0, 1 - s2)), r1, r2;
            draw2(q, &r1, &r2); float ct = 1 - r1 * (1 - cm), stt = sqrtf(fmaxf(0, 1 - ct * ct)), ph = 2 * PI * r2; V z = mul(to, 1 / dist), a, b; frame(z, &a, &b);
            V l = unit(add(mul(z, ct), add(mul(a, stt * cosf(ph)), mul(b, stt * sinf(ph))))); float nl = dot(ns, l); if (nl <= 0 || dot(ng, l) <= 0) continue;
            Hit g0; if (trace(on, l, dist - L[3] * 1.001f, &g0)) continue;
            V hh = unit(add(l, v)); float vh = fmaxf(dot(v, hh), 0), fr = powf(1 - vh, 5), g = ggx(fmaxf(dot(ns, hh), 0), al) * smith(nl, al) * smith(nv, al) / (4 * nl * nv);
            V F = add(spec, mul(sub(v3(1, 1, 1), spec), fr)), f = add(mul(F, g), mul(had(dif, v3(1 - F.x, 1 - F.y, 1 - F.z)), 1 / PI));
            V e = mul(had(had(thr, f), v3(L[4], L[5], L[6])), nl * 2 * PI * (1 - cm) * (all ? 1 : w->nl)); float t = fmaxf(e.x, fmaxf(e.y, e.z));
            sum = add(sum, depth && t > .6f ? mul(e, .6f / t) : e);                  /* rare bright paths, seen as sparks, are held back */
        }
        depth++; straight = 0; draw2(q, &ra, &rb); V a, b; frame(ns, &a, &b);
        float fv = m.f0 + (1 - m.f0) * powf(1 - nv, 5), pick, rc; draw2(q, &pick, &rc); float ps = fminf(.5f, .15f + fv);
        if (pick < ps) {
            float ct = sqrtf((1 - ra) / (1 + (al * al - 1) * ra)), stt = sqrtf(1 - ct * ct), ph = 2 * PI * rb;
            V hh = add(mul(ns, ct), add(mul(a, stt * cosf(ph)), mul(b, stt * sinf(ph)))), l = mad(d, hh, -2 * dot(d, hh)); float nl = dot(ns, l), vh = dot(v, hh);
            if (nl <= 0 || vh <= 0 || dot(l, ng) <= 0) return sum;
            V F = add(spec, mul(sub(v3(1, 1, 1), spec), powf(1 - vh, 5))); thr = mul(had(thr, F), smith(nl, al) * smith(nv, al) * vh / (nv * fmaxf(ct, 1e-4f)) / ps); d = l;
        } else {
            float r = sqrtf(ra), ph = 2 * PI * rb; d = unit(add(mul(ns, sqrtf(1 - ra)), add(mul(a, r * cosf(ph)), mul(b, r * sinf(ph))))); if (dot(d, ng) <= 0) return sum;
            thr = mul(had(thr, dif), (1 - fv) / (1 - ps));
        }
        o = on; float top = fmaxf(thr.x, fmaxf(thr.y, thr.z)); if (top < .002f) return sum;
        if (depth > 1 && top < .3f) { draw2(q, &ra, &rb); if (ra > top / .3f) return sum; thr = mul(thr, .3f / top); }
    }
    return sum;
}
void render(int w, int h, int spp, const float *f, int nl, const float *lamps, float *out) {
    View k; memcpy(&k.eye, f, 12 * 4); k.field = f[12]; k.ortho = f[13]; memcpy(&k.sky0, f + 14, 6 * 4); k.nl = nl; float cap = f[20];
    #pragma omp parallel for schedule(dynamic, 4)
    for (int j = 0; j < h; j++) for (int i = 0; i < w; i++) {
        V s = v3(0, 0, 0);
        for (int n = 0; n < spp; n++) {
            Q q = {mix32(j * 73856093u ^ i * 19349663u), n, spp, 0}; float a, b; draw2(&q, &a, &b); if (spp == 1) a = b = .5f;
            float x = ((i + a) / w - .5f) * k.field, y = (.5f * h - j - b) / w * k.field; V o, d;
            if (k.ortho > 0) { o = add(k.eye, add(mul(k.right, x), mul(k.up, y))); d = k.front; }
            else { o = k.eye; d = unit(add(k.front, add(mul(k.right, x), mul(k.up, y)))); }
            V c = radiance(o, d, &k, lamps, &q); float t = fmaxf(c.x, fmaxf(c.y, c.z)); if (t > cap) c = mul(c, cap / t); s = add(s, c);
        }
        float *p = out + 3 * ((long)j * w + i); p[0] = s.x / spp; p[1] = s.y / spp; p[2] = s.z / spp;
    }
}

/* ---- flows in space and maps of the plane */
static void flow(int kind, const double *p, const double *q, double *r) {
    double x = q[0], y = q[1], z = q[2];
    switch (kind) {
    case 0: r[0] = sin(y) - p[0] * x; r[1] = sin(z) - p[0] * y; r[2] = sin(x) - p[0] * z; break;                            /* Thomas */
    case 1: r[0] = -p[0] * x - 4 * y - 4 * z - y * y; r[1] = -p[0] * y - 4 * z - 4 * x - z * z; r[2] = -p[0] * z - 4 * x - 4 * y - x * x; break;   /* Halvorsen */
    case 2: r[0] = (z - p[1]) * x - p[3] * y; r[1] = p[3] * x + (z - p[1]) * y; r[2] = p[2] + p[0] * z - z * z * z / 3 - (x * x + y * y) * (1 + p[4] * z) + p[5] * z * x * x * x; break;   /* Aizawa */
    }
}
static void rk4(int kind, const double *p, double *q, double h) {
    double a[3], b[3], c[3], d[3], t[3];
    flow(kind, p, q, a); for (int k = 0; k < 3; k++) t[k] = q[k] + h / 2 * a[k];
    flow(kind, p, t, b); for (int k = 0; k < 3; k++) t[k] = q[k] + h / 2 * b[k];
    flow(kind, p, t, c); for (int k = 0; k < 3; k++) t[k] = q[k] + h * c[k];
    flow(kind, p, t, d); for (int k = 0; k < 3; k++) q[k] += h / 6 * (a[k] + 2 * b[k] + 2 * c[k] + d[k]);
}
void orbit(int kind, const double *p, double *q, double h, long n, long every, float *out) {   /* n points, one step in `every` */
    for (long i = 0; i < n; i++) { for (long e = 0; e < every; e++) rk4(kind, p, q, h); for (int k = 0; k < 3; k++) out[3 * i + k] = q[k]; }
}
/* Largest Lyapunov exponent: two close trajectories, brought back to the distance eps after each step (Benettin). */
double lyapunov(int kind, const double *p, double *q, double h, long skip, long n) {
    double e = 1e-8, s = 0, r[3]; for (long i = 0; i < skip; i++) rk4(kind, p, q, h);
    r[0] = q[0] + e; r[1] = q[1]; r[2] = q[2];
    for (long i = 0; i < n; i++) {
        rk4(kind, p, q, h); rk4(kind, p, r, h); double d = sqrt((r[0] - q[0]) * (r[0] - q[0]) + (r[1] - q[1]) * (r[1] - q[1]) + (r[2] - q[2]) * (r[2] - q[2]));
        s += log(d / e); for (int k = 0; k < 3; k++) r[k] = q[k] + (r[k] - q[k]) * e / d;
    }
    return s / (n * h);
}
/* Density of a trajectory seen by a camera: hist[w*h][2] = time spent, time x colour value (speed). m: 2 x 4 projection. */
void light(int kind, const double *p, double *q, double h, long skip, long n, const double *m, int w, int hh, float *hist) {
    double r[3], v[3]; for (long i = 0; i < skip; i++) rk4(kind, p, q, h);
    for (long i = 0; i < n; i++) {
        memcpy(r, q, 24); rk4(kind, p, q, h); flow(kind, p, q, v);
        double x0 = m[0] * r[0] + m[1] * r[1] + m[2] * r[2] + m[3], y0 = m[4] * r[0] + m[5] * r[1] + m[6] * r[2] + m[7];
        double x1 = m[0] * q[0] + m[1] * q[1] + m[2] * q[2] + m[3], y1 = m[4] * q[0] + m[5] * q[1] + m[6] * q[2] + m[7];
        double sp = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); int c = 1 + (int)(hypot(x1 - x0, y1 - y0) / .7);
        for (int e = 0; e < c; e++) {
            double t = (e + .5) / c, x = x0 + t * (x1 - x0) - .5, y = y0 + t * (y1 - y0) - .5; int a = floor(x), b = floor(y);
            if (a < 0 || b < 0 || a > w - 2 || b > hh - 2) continue;
            float fx = x - a, fy = y - b, g = 1.f / c, k[4] = {(1 - fx) * (1 - fy) * g, fx * (1 - fy) * g, (1 - fx) * fy * g, fx * fy * g};
            long i0 = (long)b * w + a, id[4] = {i0, i0 + 1, i0 + w, i0 + w + 1};
            for (int s = 0; s < 4; s++) { hist[2 * id[s]] += k[s]; hist[2 * id[s] + 1] += k[s] * sp; }
        }
    }
}
/* de Jong map x' = sin(a y) - cos(b x), y' = sin(c x) - cos(d y): visits, and visits x length of the last jump. */
void dejong(const double *p, long n, int w, int h, double x0, double y0, double scale, float *hist) {
    double x = .1, y = .1;
    for (long i = -200; i < n; i++) {
        double u = sin(p[0] * y) - cos(p[1] * x), v = sin(p[2] * x) - cos(p[3] * y), s = hypot(u - x, v - y); x = u; y = v;
        int a = floor((x - x0) / scale), b = floor((y0 - y) / scale); if (i < 0 || a < 0 || b < 0 || a >= w || b >= h) continue;
        hist[2 * ((long)b * w + a)] += 1; hist[2 * ((long)b * w + a) + 1] += s;
    }
}
double dejong_lyapunov(const double *p, long n) {
    double x = .1, y = .1, a = 1, b = 0, s = 0;
    for (long i = -200; i < n; i++) {
        double u = p[1] * sin(p[1] * x) * a + p[0] * cos(p[0] * y) * b, v = p[2] * cos(p[2] * x) * a + p[3] * sin(p[3] * y) * b, r = hypot(u, v), t = sin(p[0] * y) - cos(p[1] * x);
        y = sin(p[2] * x) - cos(p[3] * y); x = t; a = u / r; b = v / r; if (i >= 0) s += log(r);
    }
    return s / n;
}
"""
_LIB = None


def lib():
    global _LIB
    if _LIB is None:
        with tempfile.TemporaryDirectory(prefix="mordicus-images-") as d:
            src, so = Path(d) / "k.c", Path(d) / "k.so"
            src.write_text(KERNELS)
            subprocess.run(["cc", "-O3", "-march=native", "-ffast-math", "-fno-finite-math-only", "-fopenmp", "-shared", "-fPIC", "-w",
                            "-o", str(so), str(src), "-lm"], check=True)
            _LIB = ctypes.CDLL(str(so))
    return _LIB


def call(name, *args, real=False):
    """Call a C function: arrays by address, float as double, int as int; ('l', n) is a long."""
    f, a = getattr(lib(), name), []
    f.restype = ctypes.c_double if real else None
    for x in args:
        if isinstance(x, np.ndarray):
            assert x.flags.c_contiguous
            a.append(ctypes.c_void_p(x.ctypes.data))
        elif isinstance(x, tuple):
            a.append(ctypes.c_long(int(x[1])))
        elif isinstance(x, float):
            a.append(ctypes.c_double(x))
        else:
            a.append(ctypes.c_int(int(x)))
    return f(*a)


# ---------------------------------------------------------------- colour and files
def linear(c):
    """'#rrggbb' or sRGB values from 0 to 1, to linear light."""
    if isinstance(c, str):
        c = [int(c[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    c = np.asarray(c, float)
    return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)


def srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= .0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - .055)


def shrink(a, k):
    h, w = a.shape[0] // k * k, a.shape[1] // k * k
    return a[:h, :w].reshape(h // k, k, w // k, k, *a.shape[2:]).mean((1, 3))


# ---------------------------------------------------------------- solids: rows of 30 numbers, the Prim of the C text
def tri(a, b, c, col, mat=0, n=None):
    """Triangles from three arrays (n, 3); colour: one, or one per triangle (n, 3), or a triple of arrays, one per corner."""
    a, b, c = (np.atleast_2d(np.asarray(x, float)) for x in (a, b, c))
    p = np.zeros((len(a), 30), np.float32)
    p[:, 0:3], p[:, 3:6], p[:, 6:9] = a, b, c
    if n is None:
        q = np.cross(b - a, c - a); q /= np.linalg.norm(q, axis=1)[:, None] + 1e-30
        n = (q, q, q)
    cc = col if isinstance(col, tuple) else (col, col, col)
    for k in range(3):
        p[:, 9 + 3 * k:12 + 3 * k] = n[k]; p[:, 18 + 3 * k:21 + 3 * k] = linear(cc[k]) if isinstance(cc[k], str) else cc[k]
    p[:, 28] = mat
    return p


def quad(a, b, c, d, col, mat=0):
    return np.vstack([tri(a, b, c, col, mat), tri(a, c, d, col, mat)])


def rods(a, b, r, col, mat=0, col2=None, cut=1):
    """Round rods from a to b; cut: number of pieces, for long threads, so that the boxes of the hierarchy stay tight."""
    a, b = np.atleast_2d(np.asarray(a, float)), np.atleast_2d(np.asarray(b, float))
    if cut > 1:
        i, k = np.repeat(np.arange(len(a)), cut), np.tile(np.arange(cut), len(a))[:, None] / cut
        c0 = np.broadcast_to(linear(col) if isinstance(col, str) else col, a.shape)[i]
        c1 = c0 if col2 is None else np.broadcast_to(linear(col2) if isinstance(col2, str) else col2, a.shape)[i]
        d = (b - a)[i]; a = a[i]
        return rods(a + k * d, a + (k + 1 / cut) * d, r, c0 + k * (c1 - c0), mat, c0 + (k + 1 / cut) * (c1 - c0))
    p = np.zeros((len(a), 30), np.float32)
    p[:, 0:3], p[:, 3:6], p[:, 6] = a, b, r
    p[:, 18:21] = linear(col) if isinstance(col, str) else col
    col2 = col if col2 is None else col2
    p[:, 21:24] = linear(col2) if isinstance(col2, str) else col2
    p[:, 27] = 1; p[:, 28] = mat
    return p


def material(f0=0, rough=1, mirror=0, glow=0):
    return [f0, rough, mirror, glow]


def shot(w, h, solid, mats, eye, look, field, lamps, up=(0, 0, 1), ortho=False, sky=("#000000", "#000000"), spp=48, cap=6.):
    """field: width seen, in units of length (ortho) or of the distance to the eye. lamps: (centre, radius, linear colour)."""
    eye, look = np.asarray(eye, float), np.asarray(look, float)
    front = look - eye; front /= np.linalg.norm(front)
    right = np.cross(front, up); right /= np.linalg.norm(right)
    f = np.concatenate([eye, right, np.cross(right, front), front, [field, float(ortho)], linear(sky[0]), linear(sky[1]), [cap]]).astype(np.float32)
    L = np.array([[*c, r, *rgb] for c, r, rgb in lamps], np.float32)
    solid, mats = np.ascontiguousarray(solid, np.float32), np.array(mats, np.float32)
    if FAST:
        w, h, spp = w // 2, h // 2, max(8, spp // 4)
    out = np.zeros((h, w, 3), np.float32)
    call("scene", ("l", len(solid)), solid, mats)
    call("render", w, h, spp, f, len(L), L, out)
    return out


def lamp(centre, radius, power):
    """power: the light received at the origin, facing the lamp."""
    d2 = float(np.dot(centre, centre))
    return centre, radius, np.full(3, power * d2 / (math.pi * radius ** 2))


# ---------------------------------------------------------------- Penrose tilings, by inflation of half tiles
def xy(z, h=0.):
    return np.stack([z.real, z.imag, np.broadcast_to(h, z.shape)], -1)


def rhombs(n, view=None):
    """Half rhombs (acute, A, B, C), BC the diagonal shared by the two halves, after n subdivisions of a wheel of ten; edge 1."""
    k = np.arange(10)
    b, c = np.exp(1j * np.pi * (2 * k - 1) / 10), np.exp(1j * np.pi * (2 * k + 1) / 10)
    b, c = np.where(k % 2, c, b), np.where(k % 2, b, c)
    t, s = (np.ones(10, bool), np.zeros(10, complex), b, c), PHI ** n
    for i in range(n):
        q, a, b, c = t
        a0, b0, c0, a1, b1, c1 = a[q], b[q], c[q], a[~q], b[~q], c[~q]
        p, u, v = a0 + (b0 - a0) / PHI, b1 + (a1 - b1) / PHI, b1 + (c1 - b1) / PHI
        t = (np.repeat([True, False, False, False, True], [len(a0), len(a0), len(a1), len(a1), len(a1)]),
             np.concatenate([c0, p, v, u, v]), np.concatenate([p, c0, c1, v, u]), np.concatenate([b0, a0, a1, b1, a1]))
        if view:
            keep = np.abs(t[1]) * s < view + 4 * PHI ** (n - i)
            t = tuple(x[keep] for x in t)
    return t[0], *(x * s for x in t[1:])


def kites(n, view=None, star=False):
    """Half kites (True: tail, side, head) and half darts (False: tip, wing, notch) after n subdivisions of five kites, or five darts,
    around the origin; short edge 1, long edge phi. The axis of a whole tile joins the first vertex to the third."""
    k = np.arange(10)
    side, axis = np.exp(2j * np.pi * (k // 2 + (k % 2 - .5)) / 5), np.exp(2j * np.pi * (k // 2) / 5)
    t = (np.full(10, not star), np.zeros(10, complex), side * PHI, axis * (1 if star else PHI))
    for i in range(n):
        q, a, b, c = t
        T, S, H, D, W, N = a[q], b[q], c[q], a[~q], b[~q], c[~q]
        P, Q, R = T + (S - T) / PHI ** 2, T + (H - T) / PHI, D + (W - D) / PHI
        t = (np.repeat([True, True, False, True, False], [len(T), len(T), len(T), len(D), len(D)]),
             np.concatenate([S, S, T, D, W]), np.concatenate([H, P, Q, R, N]), np.concatenate([Q, Q, P, N, R]))
        t = (t[0], *(x * PHI for x in t[1:]))
        if view:
            keep = np.abs(t[1]) < view + 6                                               # five or ten centres: the lost tiles stay outside
            t = tuple(x[keep] for x in t)
    return t


def whole(q, a, b, c):
    """Whole tiles from the halves: each tile once, (kind, first vertex, side, third vertex, other side)."""
    d = a + (c - a) / np.abs(c - a) ** 2 * ((b - a) * np.conj(c - a)).conjugate()       # mirror image of b in the axis ac
    key = np.round(np.stack([(a + 2 * c).real, (a + 2 * c).imag, q * 1.], -1), 3)
    _, i = np.unique(key, axis=0, return_index=True)
    return q[i], a[i], b[i], c[i], d[i]


@check("cerfs-volants-de-penrose")
def check_kites():
    for star in (False, True):
        q, a, b, c = kites(6, star=star)
        yield "edges of the half kites", max(np.ptp(np.abs(b - a)[q]), abs(np.abs(b - a)[q][0] - PHI), abs(np.abs(c - b)[q][0] - 1)), 1e-9
        yield "edges of the half darts", max(abs(np.abs(b - a)[~q][0] - PHI), np.ptp(np.abs(c - b)[~q]), abs(np.abs(c - b)[~q][0] - 1)), 1e-9
        # Conway's rule: the tail and the head of a kite, the wings of a dart carry one letter, the other vertices the other letter
        z = np.concatenate([a, b, c]); s = np.concatenate([q, ~q, q]); u, i = np.unique(np.round(np.stack([z.real, z.imag], -1), 4), axis=0, return_inverse=True)
        m = np.bincount(i.ravel(), s) / np.bincount(i.ravel())
        yield "vertices that carry two letters", int(np.sum((m > 0) & (m < 1))), 0
        # every inner edge belongs to two halves, and the area is that of the ten first triangles
        ar = np.abs(((b - a) * np.conj(c - a)).imag) / 2
        yield "relative error of the area", ar.sum() / (5 * (PHI if not star else 1) * math.sin(math.pi / 5) * PHI * PHI ** 12) - 1, 1e-9
        yield "ratio of kites to darts minus phi", q.sum() / (~q).sum() - PHI, .02
        e = np.stack([np.concatenate([(a + b), (b + c), (a + c)]).real, np.concatenate([(a + b), (b + c), (a + c)]).imag], -1)
        far = np.abs(e[:, 0] + 1j * e[:, 1]) / 2 < 12
        n = np.unique(np.round(e, 4), axis=0, return_counts=True)
        inner = np.hypot(*n[0].T) / 2 < 12
        yield "inner edges not shared by two halves", int(np.sum(n[1][inner] != 2)), 0


def inset(p, d):
    """Polygon (n, k) of complex numbers, counterclockwise, every edge moved inwards by d."""
    e = np.roll(p, -1, 1) - p; e /= np.abs(e); f = np.roll(e, 1, 1)                      # edge after, edge before the vertex
    return p + d * (e - f) / (f.conjugate() * e).imag                                    # crossing of the two moved lines


@picture("cerfs-volants-de-penrose")
def penrose_kites():
    """The kites and darts whose middle is within 12.6 short edges of the centre: one gradient with the distance to the centre, the darts later in it."""
    R = 12.6; q, a, b, c, d = whole(*kites(7, view=26)); k = np.abs(a + b + c + d) / 4 < R; q, p = q[k], np.stack([a, b, c, d], 1)[k]
    p = np.where((((p[:, 1] - p[:, 0]).conjugate() * (p[:, 2] - p[:, 0])).imag < 0)[:, None], p[:, [0, 3, 2, 1]], p)      # counterclockwise
    p = inset(p, .035); n = len(p); r = np.abs(p) / R; f = np.where(q, 1, .8)[:, None] * [[.8, .93, 1, .93]]
    col = style.glow(np.where(q[:, None], .98 - .75 * r ** 1.15, .62 - .47 * r ** 1.15), "feu") * f[..., None]
    i = np.arange(4 * n).reshape(n, 4); c = style.Canvas(style.camera((0, 0, 9), wide=2.2 * R, up=(0, 1, 0)), 3)
    return c.film(xy(p), np.broadcast_to([0, 0, 1.], (n, 4, 3)), col, np.vstack([i[:, [0, 1, 2]], i[:, [0, 2, 3]]]), 1.).picture(1.9, .1, 7)


@picture("toit-de-wieringa")
def roof():
    acute, a, b, c = rhombs(8, view=36)
    z = np.concatenate([a, b, c]); u, i = np.unique(np.round(np.stack([z.real, z.imag], -1), 4), axis=0, return_inverse=True)
    level = heights(z, i.ravel(), len(a))
    z0 = level[i.ravel()].reshape(3, -1) * .5
    d = b + c - a; zd = z0[1] + z0[2] - z0[0]
    P = [xy(a, z0[0]), xy(b, z0[1]), xy(d, zd), xy(c, z0[2])]
    key = np.round(np.stack([(b + c).real, (b + c).imag], -1), 3); _, k = np.unique(key, axis=0, return_index=True)
    P = [p[k] for p in P]
    top = level.max() / 2; fade = lambda x: np.clip((13.6 - np.hypot(x[..., 0], x[..., 1])) / 8, 0, 1)   # the roof melts into the black
    corners = lambda *x: np.stack(x, 1); S = quad(*P, "#ffffff"); near = np.hypot(*S[:, :2].T) < 15.5; t = corners(*(x[:, 2] / top for x in (S[:, :3], S[:, 3:6], S[:, 6:9])))
    e = np.vstack([np.hstack([P[j], P[(j + 1) % 4]]) for j in range(4)]); e = e[np.hypot(*e[:, :2].T) < 14.5]
    _, k = np.unique(np.round(e[:, :3] + e[:, 3:], 3), axis=0, return_index=True); e = e[k]                    # an edge belongs to two rhombs: drawn once
    L = mark(rods(e[:, :3], e[:, 3:], .022, "#ffffff"), .6 + .75 * corners(e[:, 2], e[:, 5], e[:, 5]) / top, corners(fade(e[:, :3]), fade(e[:, 3:]), fade(e[:, 3:])))
    S = mark(S, .4 + .6 * t, corners(fade(S[:, :3]), fade(S[:, 3:6]), fade(S[:, 6:9])))[near]
    view = (0, -17, 19), (0, .1, 0), 1.04
    c, u, f = flat(1200, 800, np.vstack([S, L]), *view); r = received(1200, 800, S, *view, lamps=[lamp((-24, -6, 15), 3, 2.)], fill="#55") / np.maximum(c, 1e-6)
    return lit(u * f * np.minimum(r, 1) ** .5, "lagon", c)


def heights(z, i, n):
    """Level of each vertex of the rhomb tiling: sum of its five integer coordinates, found by walking along the edges."""
    from scipy.sparse import coo_matrix, csgraph
    m = i.max() + 1
    ia, ib, ic = i[:n], i[n:2 * n], i[2 * n:]
    s, t = np.concatenate([ia, ia]), np.concatenate([ib, ic])
    e = np.concatenate([z[n:2 * n] - z[:n], z[2 * n:] - z[:n]])
    k = np.round(np.angle(e / e[0]) / (np.pi / 5)).astype(int) % 10                       # direction of the edge, in tenths of a turn
    assert np.abs(e[0] * np.exp(1j * np.pi * k / 5) - e).max() < 1e-6
    step = np.where(k % 2 == 0, 1, -1)                                                    # the five directions e_j are the even ones, -e_j the odd ones
    g = coo_matrix((np.ones(len(s)), (s, t)), (m, m)).tocsr(); g = g + g.T
    order, pred = csgraph.breadth_first_order(g, ia[0], directed=False)
    w = coo_matrix((np.concatenate([step, -step]), (np.concatenate([s, t]), np.concatenate([t, s]))), (m, m)).tocsr()
    c = coo_matrix((np.ones(2 * len(s)), (np.concatenate([s, t]), np.concatenate([t, s]))), (m, m)).tocsr()
    h = np.zeros(m)
    val = np.asarray(w[pred[order[1:]], order[1:]]).ravel() / np.asarray(c[pred[order[1:]], order[1:]]).ravel()
    for v, x in zip(order[1:], val):
        h[v] = h[pred[v]] + x
    seen = np.zeros(m, bool); seen[order] = True
    return np.where(seen, h - h[order].min(), 0)


@check("toit-de-wieringa")
def check_roof():
    acute, a, b, c = rhombs(7)
    z = np.concatenate([a, b, c]); u, i = np.unique(np.round(np.stack([z.real, z.imag], -1), 4), axis=0, return_inverse=True)
    h = heights(z, i.ravel(), len(a)); l = h[i.ravel()].reshape(3, -1)
    yield "number of levels minus 4", len(np.unique(h)) - 4, 0
    A, B, C = (xy(x, y / 2) for x, y in zip((a, b, c), l))
    d1 = np.linalg.norm(B - C, axis=1); d2 = np.linalg.norm(B + C - 2 * A, axis=1)
    r = np.maximum(d1, d2) / np.minimum(d1, d2)
    yield "ratio of the diagonals minus phi, every rhomb", np.abs(r - PHI).max(), 1e-6
    yield "ratio of the thick to the thin rhombs minus phi", (~acute).sum() / acute.sum() - PHI, .02


@picture("arcs-de-conway")
def conway():
    """Two arcs on each kite and each dart; the light of a curve goes down with the number of its arcs."""
    from scipy.sparse import coo_matrix, csgraph
    half, dots = 12.7, 96 * style.SCALE + 1; q, a, b, c, _ = whole(*kites(8, view=48)); C = style.Canvas(style.camera((-1.3, 0, 9), (-1.3, 0, 0), wide=2 * half, up=(0, 1, 0)), 3)      # no curve in the corners
    for z, wide, gain in zip(arcs(q, a, b, c, dots), (3.6, 2.4), (1., .85)):
        e = np.concatenate([z[:, 0], z[:, -1]]); m = len(z)
        u, i, n = np.unique(np.round(np.stack([e.real, e.imag], -1), 4), axis=0, return_inverse=True, return_counts=True); i = i.ravel()
        _, lab = csgraph.connected_components(coo_matrix((np.ones(m), (i[:m], i[m:])), (len(u), len(u))), directed=False)
        size = np.where(np.bincount(lab, n < 2) > 0, 9999, np.bincount(lab[i[:m]], minlength=lab.max() + 1))[lab[i[:m]]]       # 9999: goes out of the piece computed
        near = np.abs(z).min(1) < 1.5 * half; t = np.log(size[near] / 5) / math.log(400)
        C.threads(xy(z[near]), np.repeat((gain * style.glow(.95 - .62 * np.clip(t, 0, 1), "aurore"))[:, None], dots, 1), wide)
    return C.picture(2., .12, 1.6)


R_LONG, R_SHORT = 1., 1 / PHI ** 2                  # radii of the arcs around the tail and around the head of a kite; edges cut in the golden ratio


def arc_shapes(q, a, b, c, first):
    """Arcs around the first vertex (they cut the long edges) or around the third (the short edges): centre, radius, middle direction, half angle."""
    o, far = (a, c) if first else (c, a)
    r = np.where(q, R_LONG, PHI - R_LONG) if first else np.where(q, R_SHORT, 1 - R_SHORT)
    v = (far - o) / np.abs(far - o)
    return o, r, v, np.abs(np.angle((b - o) / v))


def arcs(q, a, b, c, n=3):
    """Points of the arcs, from one end to the other."""
    out = []
    for first in (True, False):
        o, r, v, g = arc_shapes(q, a, b, c, first)
        out.append(o[:, None] + (r * v)[:, None] * np.exp(1j * g[:, None] * np.linspace(-1, 1, n)))
    return out


@check("arcs-de-conway")
def check_arcs():
    """Every closed curve has the symmetry of the regular pentagon."""
    from scipy.sparse import coo_matrix, csgraph
    q, a, b, c, d = whole(*kites(8))
    for name, curve in zip(("long", "short"), arcs(q, a, b, c)):
        e = np.concatenate([curve[:, 0], curve[:, 2]])
        u, i, n = np.unique(np.round(np.stack([e.real, e.imag], -1), 4), axis=0, return_inverse=True, return_counts=True)
        i = i.ravel(); m = len(curve)
        g = coo_matrix((np.ones(m), (i[:m], i[m:])), (len(u), len(u)))
        k, lab = csgraph.connected_components(g, directed=False)
        closed = np.bincount(lab, n < 2) == 0
        mid = curve[:, 1]; worst, sizes = 0., []
        for j in np.flatnonzero(closed):
            z = mid[lab[i[:m]] == j]; o = z.mean(); z = z - o
            y = z * np.exp(2j * np.pi / 5)
            worst = max(worst, np.abs(z[:, None] - y).min(0).max()) if len(z) < 3000 else worst; sizes.append(len(z))
        print(f"    {name}: {closed.sum()} closed curves, arcs per curve {sorted(set(sizes))}")
        yield f"{name}: largest gap after a fifth of a turn", worst, 1e-3


def spectrum2(n=4096, step=1 / 8, r=1080):
    """Squared Fourier transform, 1 at the centre, of the vertices of a rhomb tiling under a Gaussian window: 2r x 2r bins of 2 pi / (n step).
    Each vertex is spread over the grid by a narrow Gaussian, whose transform is divided out (Greengard and Lee): a coarser
    sharing between the four nearest cells leaves false spots, folded back from outside the band."""
    _, a, b, c = rhombs(12, view=4 * WINDOW)
    z = np.unique(np.round(np.concatenate([a, b, c]), 5)); z = z[np.abs(z) < 4 * WINDOW]
    g, s = np.exp(-np.abs(z) ** 2 / (2 * WINDOW ** 2)), 1.14                               # s: width of the spreading, in cells
    x, y = z.real / step + n / 2, z.imag / step + n / 2; i, j = np.floor(x).astype(int), np.floor(y).astype(int); m = np.zeros(n * n)
    for u in range(-6, 8):
        for v in range(-6, 8):
            m += np.bincount((j + v) * n + i + u, g * np.exp(-((x - i - u) ** 2 + (y - j - v) ** 2) / (2 * s * s)), n * n)
    f = np.fft.fftshift(np.abs(np.fft.rfft2(m.reshape(n, n))), 0)                         # half a plane; the other half is its mirror image
    f = np.hstack([f[n // 2 - r + 1:n // 2 + r + 1, 1:r + 1][::-1, ::-1], f[n // 2 - r:n // 2 + r, :r]])
    q = np.exp(-2 * (np.pi * s * np.arange(-r, r) / n) ** 2)
    return (f / f[r, r] / (q[:, None] * q)) ** 2


@picture("diffraction-quasicristal")
def diffraction():
    """Bright spots of the squared Fourier transform of the vertices of a rhomb tiling; the strong ones have a wider halo."""
    i = spectrum2(); spot = np.where(i > 4e-5, i ** .30, 0)                                # weak spots lifted, as on an overexposed plate
    halo = shrink(6 * ndimage.gaussian_filter(spot, 3.2) + 70 * ndimage.gaussian_filter(spot * i ** .12, 8.) + 60 * ndimage.gaussian_filter(spot * i ** .2, 24), 2 // style.SCALE)
    return style.shade(1.07 * (1 - np.exp(-2.6 * halo)) - .09, "glace")


WINDOW = 50.                    # standard deviation of the Gaussian window, in edges


@check("diffraction-quasicristal")
def check_diffraction():
    _, a, b, c = rhombs(12, view=4 * WINDOW)
    z = np.unique(np.round(np.concatenate([a, b, c]), 5)); z = z[np.abs(z) < 4 * WINDOW]; g = np.exp(-np.abs(z) ** 2 / (2 * WINDOW ** 2))
    f = lambda k: np.abs((g * np.exp(-1j * (z * np.conj(k)).real)).sum()) ** 2 / g.sum() ** 2
    # the strongest spot of a ring, then its nine images by tenths of a turn
    best = max((f(r * np.exp(1j * t)), r, t) for r in np.arange(11, 14, .02) for t in np.arange(0, np.pi / 5, .02))
    v = [f(best[1] * np.exp(1j * (best[2] + k * np.pi / 5))) for k in range(10)]
    print(f"    strongest spot at {best[1]:.3f} rad per edge, intensity {best[0]:.3f} of the centre")
    yield "spread of the ten images of the strongest spot", np.ptp(v) / np.mean(v), .02
    # the drawn picture against the exact sum, at spots drawn at random: no false spot
    i, unit_ = spectrum2(), 2 * np.pi * 8 / 4096; at = np.argwhere(i > 4e-5); at = at[np.random.default_rng(0).choice(len(at), 60)]
    yield "largest relative error of the picture at 60 lit points", max(abs(i[y, x] / f(complex(x - 1080, y - 1080) * unit_) - 1) for y, x in at), 1e-3


# ---------------------------------------------------------------- Sierpinski
@picture("triangle-de-sierpinski")
def pascal():
    """The odd binomial coefficients of 128 rows, one small white column each, seen aslant from above on black."""
    rows, h = 128, .022; k, j = np.array([(k, j) for k in range(rows) for j in range(k + 1) if not j & (k - j)]).T; g = math.sqrt(3) / 2
    a = math.radians(-22); turn = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    at = lambda x, y, z: np.column_stack([np.stack([(j - k / 2 + x) / rows, 2 * g / 3 - (k + y) * g / rows], -1) @ turn.T, np.full(len(j), z)])
    lo, hi = ([at(0, 0, z), at(-.5, 1, z), at(.5, 1, z)] for z in (0, h)); S = [tri(*hi, "#ffffff")]
    for m in range(3):
        o = (m + 1) % 3; S += [tri(lo[m], lo[o], hi[o], "#ffffff"), tri(lo[m], hi[o], hi[m], "#ffffff")]
    view = (0, -1.8, 1.75), (-.07, .0, 0), .45; S = mark(np.vstack(S)); c, _, _ = flat(1080, 800, S, *view)
    e = received(1080, 800, S, *view, lamps=[lamp((-.9, .8, 1.1), .12, 7.5)], spp=200) / np.maximum(c, 1e-6)
    return lit(np.minimum(e, 1) ** .5, "perle", c, .04)


@check("triangle-de-sierpinski")
def check_pascal():
    bad = 0
    for n in range(128):
        for j in range(n + 1):
            c, v = math.comb(n, j), 0
            while c % 2 == 0:
                c //= 2; v += 1
            bad += v != bin(j).count("1") + bin(n - j).count("1") - bin(n).count("1")
    yield "entries whose exponent of 2 is not the number of carries", bad, 0
    yield "odd entries of the 128 rows minus 3^7", sum(math.comb(n, j) % 2 for n in range(128) for j in range(n + 1)) - 3 ** 7, 0


def tetrix(level):
    """Lower corners of the small tetrahedra, and the four corners of the large one, edge 1."""
    v = np.array([[0, 0, 0], [1, 0, 0], [.5, math.sqrt(3) / 2, 0], [.5, math.sqrt(3) / 6, math.sqrt(2 / 3)]])
    o = np.zeros((1, 3))
    for k in range(level):
        o = (o[:, None] + v / 2 ** (k + 1)).reshape(-1, 3)
    return o, v


# solids on black: the light received by a matt grey solid, and numbers painted flat on it, each traced once; then the gradient
def mark(s, *values):
    """The rows of tri() or rods() with numbers in place of colours: up to two, one or an array (rows,), or (rows, 3), one per corner."""
    s = s.copy(); s[:, 18:27:3] = 1; s[:, 28] = 0
    for k, v in enumerate(values):
        s[:, 19 + k:27:3] = np.broadcast_to(np.reshape(v, (-1, 1)) if np.ndim(v) == 1 else v, (len(s), 3))
    return s


def flat(w, h, S, *view, mats=(), spp=16, **more):
    """Pictures h x w of the cover and of the numbers of mark(), without any light. mats: the materials 1, 2... of the scene."""
    S = np.array(S); S[:, 18:27] /= np.where(S[:, 28:29] == 0, 100, 1); k = style.SCALE
    a = shot(w * k, h * k, S, [material(glow=100), *mats], *view, [], spp=max(spp // k ** 2, 1), cap=1e9, **more)
    c = a[..., 0]; return c, *(a[..., j] / np.maximum(c, 1e-6) for j in (1, 2))


def received(w, h, S, *view, lamps=(), fill="#30", spp=48, **more):
    """Picture h x w of the light received by the solid, painted in one matt grey: far or near lamps, and a weak sky."""
    S = np.array(S); S[:, 18:27] = .6; k = style.SCALE
    a = shot(w * k, h * k, S, [material()], *view, list(lamps), sky=("#000000", "#" + fill[1:] * 3), spp=max(spp // k ** 2, 8), **more)
    return a[..., 0] / .6


def lit(u, name, cover, halo=.1, wide=8., extra=0.):
    """Places u in a gradient, black at 0, to the picture; extra: light added, h x w x 3."""
    c = style.srgb(style.bloom(style.glow(u, name) * cover[..., None] + extra, halo, wide * style.SCALE))
    return style.finish(c + np.random.default_rng(1).triangular(-1, 0, 1, c.shape[:2])[..., None] / 255)


@picture("tetraedre-de-sierpinski")
def tetrahedron():
    n = 6
    o, v = tetrix(n); g = v.mean(0) * [1, 1, 0]; s = 1 / 2 ** n
    a = math.radians(-10); R = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    p = [((o + s * x) - g) @ R.T for x in v]
    S = np.vstack([mark(tri(p[i], p[j], p[k], "#ffffff"), np.stack([p[q][:, 2] for q in (i, j, k)], 1) / math.sqrt(2 / 3)) for i, j, k in ((0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3))])
    view = (0, -3.3, .8), (0, 0, .385), .355
    c, t, _ = flat(1080, 960, S, *view)
    e = received(1080, 960, S, *view, lamps=[lamp((-2.4, -2.8, 1.8), .35, 2.2)], fill="#58") / np.maximum(c, 1e-6)
    return lit((.42 + .58 * t) * np.minimum(e, 1) ** .5, "feu", c)


@check("tetraedre-de-sierpinski")
def check_tetrix():
    o, v = tetrix(9)
    n = [len(np.unique(np.floor((o + v.mean(0) / 2 ** 9) @ np.linalg.inv(v[1:]) * 2 ** k), axis=0)) for k in (3, 8)]
    yield "box dimension minus 2", math.log2(n[1] / n[0]) / 5 - 2, .02


# ---------------------------------------------------------------- cardioids
@picture("cardioide-de-revolution")
def cardioid():
    """r = k (1 - cos t), t the angle from the vertical axis, turned half a turn about that axis, for five values of k: luminous films, bright on the cut."""
    t, f = np.pi * np.linspace(0, 1, 361)[:, None], np.pi * np.linspace(0, 1, 361); c = style.Canvas(style.camera((0, -9, 2.7), (0, 0, -.79), 17, 1080, 940))
    for k in (1, .8, .6, .4, .2):
        r = k * (1 - np.cos(t)); p = np.stack([r * np.sin(t) * np.cos(f), r * np.sin(t) * np.sin(f), r * np.cos(t) + 0 * f], -1); col = style.glow(1.04 - .66 * k, "orchidee")
        c.veil(p, col, .085, 7); c.threads(p[:, 15:-1:15].swapaxes(0, 1), col * .28, .6); c.threads(np.concatenate([p[:, 0], p[-2:0:-1, -1]]), col * 1.25, 2., True)
    return c.picture(1.6)


# ---------------------------------------------------------------- impossible figures: real solids, seen from the one direction where they close
def box(lo, hi, *planes):
    """Faces of a box, cut by half spaces (n, c): n.p <= c is kept. List of convex polygons, seen from outside or inside alike."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    c = np.array([[(hi if k >> i & 1 else lo)[i] for i in range(3)] for k in range(8)])
    faces = [c[list(f)] for f in ((0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5))]
    for n, d in planes:
        n, out, cap = np.asarray(n, float), [], []
        for f in faces:
            s, g = f @ n - d, []
            for i in range(len(f)):
                j = (i + 1) % len(f)
                if s[i] <= 1e-12:
                    g.append(f[i])
                if (s[i] > 1e-12) != (s[j] > 1e-12):
                    x = f[i] + (f[j] - f[i]) * s[i] / (s[i] - s[j]); g.append(x); cap.append(x)
            if len(g) > 2:
                out.append(np.array(g))
        if len(cap) > 2:
            q = np.unique(np.round(cap, 9), axis=0); m = q.mean(0); u = q[0] - m; w = np.cross(n, u)
            out.append(q[np.argsort(np.arctan2((q - m) @ w / np.linalg.norm(w), (q - m) @ u / np.linalg.norm(u)))])
        faces = out
    return faces


def solid(faces, col, mat=0):
    return np.vstack([tri(f[0], f[i], f[i + 1], col, mat) for f in faces for i in range(1, len(f) - 1)])


def facets(s, u, plane=True):
    """Rows of flat faces marked for flat(): the place in the gradient, u(corners, axis of the face), and a number for each plane (or for
    each axis only), so that outlined() finds where two faces meet on the picture."""
    c = s[:, :9].reshape(-1, 3, 3); axis = np.abs(s[:, 9:12]).argmax(1); d = c[np.arange(len(s)), 0, axis]
    _, i = np.unique(np.round(np.stack([axis, d * plane], 1), 4), axis=0, return_inverse=True)
    return mark(s, u(c, axis[:, None]), (i.ravel() + 1) / (i.max() + 2))


def outlined(w, h, S, name, *view, width=1., edge=.5, halo=.12, **more):
    """Flat faces of three tones on black, the edges seen between two of them drawn as threads of light."""
    c, u, _ = flat(w, h, S, *view, spp=144, **more); k = max(2, 4 // style.SCALE)
    a, _, i = flat(k * w, k * h, S, *view, spp=1, **more); i = ndimage.median_filter(np.where(a > .2, i, 0), 3); e = np.zeros(a.shape); k = len(a) // len(c)
    e[1:] = np.abs(np.diff(i, axis=0)) > 1e-4; e[:, 1:] += np.abs(np.diff(i, axis=1)) > 1e-4
    e = np.minimum(shrink(ndimage.gaussian_filter(np.minimum(e, 1), .5 * width * k), k) * 1.6, 1)
    v = ndimage.maximum_filter(u, 3)                                                      # a silhouette also lights the pixels just outside
    return lit(u, name, c, halo, extra=edge * (e * np.maximum(c, .8))[..., None] * style.glow(np.minimum(v + np.minimum(1.4 * v, .35), 1), name))


VIEW = np.ones(3) / math.sqrt(3)              # towards the viewer: the diagonal of the cube, so p and p + t (1, 1, 1) are seen at one place


def tribar(L=5):
    """Three bars at right angles, open: the last cube, at (L, L, L), is seen exactly on the first one. What would hide the first bar
    is cut away from that cube and from the third bar, along the line of sight."""
    end = lambda s: ((s[0], s[1], s[2]), L * (s[0] + s[1] + s[2]))
    a, b = (L, L, L), (L + 1, L + 1, L + 1)
    return [box((0, 0, 0), (L + 1, 1, 1)), box((L, 1, 0), (L + 1, L + 1, 1)), box((L, L, 1), (L + 1, L + 1, L), ((1, -1, 0), 0)), box((L, L, 1), (L + 1, L + 1, L), ((-1, 1, 0), 0), ((0, -1, 1), -1)),
            box(a, b, end((1, 0, -1)), end((0, 1, -1))), box(a, b, end((1, -1, 0)), end((0, -1, 1)))]       # y or z the largest coordinate in the cube


@picture("triangle-de-penrose")
def penrose_triangle(name="aurore"):
    L = 5
    right = np.cross(-VIEW, (0, 0, 1)); right /= np.linalg.norm(right); up = np.cross(right, -VIEW)
    parts = tribar(L); pts = np.concatenate([f for q in parts for f in q])
    x, y = pts @ right, pts @ up; o = right * (x.max() + x.min()) / 2 + up * (y.max() + y.min()) / 2
    o = o + VIEW * ((pts @ VIEW).max() + (pts @ VIEW).min()) / 2
    across = (x.max() - x.min()) / 2
    S = [facets(np.vstack([solid([f - o for f in q], "#ffffff") for q in parts]), lambda p, axis: np.array([.36, .62, .88])[axis] + .1 * (p @ up - p @ right) / across, False)]
    # the mirror holds the vertical of the picture: its image is the solid turned about that vertical
    psi = math.radians(58); m = math.cos(psi) * VIEW - math.sin(psi) * right
    dist = .25 - ((pts - o) @ m).min(); along = np.cross(up, m)
    at = lambda sx, sy: (lambda k: -dist * m + along * k + up * sy)((sx - (-dist * m) @ right) / (along @ right))
    image = (pts - o) @ right - 2 * ((pts - o) @ m + dist) * (m @ right)                  # where the reflection falls, across
    x0, x1, y1 = image.min() - .55, image.max() + .55, (y.max() - y.min()) / 2 + .75
    c = [at(x0, -y1), at(x1, -y1), at(x1, y1), at(x0, y1)]
    S.append(quad(*c, linear("#e6e6e6"), 1))
    S.append(mark(rods(np.array(c), np.roll(c, -1, 0), .025, "#ffffff"), .9, .99))
    left = (x.min() - x.max()) / 2 - .35; look = right * (left + x1 + .35) / 2; field = x1 + .35 - left
    print(f"    object {x.max() - x.min():.2f} wide, reflection from {image.min():.2f} to {image.max():.2f}, field {field:.2f} x {2 * y1:.2f}")
    return outlined(1200, 660, np.vstack(S), name, look + VIEW * 60, look, field, mats=[material(mirror=1)], ortho=True)


@check("triangle-de-penrose")
def check_tribar():
    """Seen along the diagonal, the end cube covers the first one exactly, and nothing of it lies on the hidden face."""
    L = 5; parts = tribar(L); e1 = np.array([1, -1, 0]) / math.sqrt(2); e2 = np.array([1, 1, -2]) / math.sqrt(6)
    s = lambda p: np.stack([p @ e1, p @ e2], -1)
    yield "distance on the picture between the first and the last cube", np.abs(s(np.full(3, L)) - s(np.zeros(3))).max(), 1e-12
    vol, g = 0., np.random.default_rng(3)
    for q in parts[2:]:                                                                   # points of the faces near the viewer, moved to the first bar's place
        for f in q:
            w = g.dirichlet(np.ones(len(f)), 400) @ f - L
            t = np.maximum(np.maximum(1 - w[:, 0], -w[:, 2]), 0) + 1e-6
            w = w + t[:, None]
            yield "points that hide the first bar", int(np.sum((w[:, 0] > 1) & (np.abs(w[:, 1:] - .5).max(1) < .5 - 1e-4))), 0
    for q in parts[4:]:
        p = np.concatenate(q); m = p.mean(0)
        vol += sum(abs(np.dot(f[0] - m, np.cross(f[i] - m, f[i + 1] - m))) / 6 for f in q for i in range(1, len(f) - 1))
    yield "volume left in the end cube minus 2/3", vol - 2 / 3, 1e-9


STAIRS = (5, 4, 3, 2)


def stairs(n=STAIRS):
    """Positions and heights of the steps: n steps forward, left, back, right; the next step would be seen on the first one."""
    d = [(1, 0), (0, 1), (-1, 0), (0, -1)]; p = [(0, 0)]
    for k, m in enumerate(n):
        for _ in range(m):
            p.append((p[-1][0] + d[k][0], p[-1][1] + d[k][1]))
    N = sum(n); h = (n[0] - n[2]) / N
    return p, h, N


@picture("escalier-de-penrose")
def penrose_stairs():
    p, h, N = stairs(); base = -6; p = np.array(p, float); d = np.repeat(np.diff(p, axis=0), 12, 0)[:, None]; m = np.repeat(p[:N] + .5, 12, 0)[:, None]
    S = np.vstack([solid(box((*p[k], base), (*(p[k] + 1), k * h)), "#ffffff") for k in range(N)])
    look = np.array([3.5, 2., .42]) - np.array([-1, -1, 2]) / math.sqrt(6) * .55
    def place(q, axis):                                                                   # a step grows lighter forwards, a wall melts into the black downwards
        y = (q - look) @ [-1, -1, 2] / math.sqrt(6)
        return np.where(axis == 2, .74 + .4 * np.sum((q[..., :2] - m) * d, -1), np.array([.6, .4, 0])[axis] * (y + 2.7) / 2.9)
    o = np.array([[*(p[k] + .5), k * h + .13] for k in (0, 2, 5, 7, 9, 11)])              # beads, all going up
    return outlined(1080, 800, np.vstack([facets(S, place), mark(rods(o, o, .12, "#ffffff"), 1., .99)]), "aube", look + VIEW * 60, look, 7.6, ortho=True)


@check("escalier-de-penrose")
def check_stairs():
    p, h, N = stairs()
    end = np.array([*p[N], N * h])
    yield "the step after the last one, from the first one, off the line of sight", np.linalg.norm(np.cross(end, VIEW)), 1e-12
    yield "last step not lower than the first", -min(0, h), 0


def cube_bars(t=.15):
    """The twelve bars of a cube of side 1 (centre at the origin): (axis, low corner, high corner)."""
    out = []
    for a in range(3):
        for i in (-1, 1):
            for j in (-1, 1):
                m = np.zeros(3); m[(a + 1) % 3], m[(a + 2) % 3] = i * (.5 - t / 2), j * (.5 - t / 2)
                e = np.full(3, t / 2); e[a] = .5 - t
                out.append((a, m - e, m + e))
    return out


CUBE_VIEW = np.array([1, .47, .40]) / np.linalg.norm([1, .47, .40])


def crossed():
    """Bars of the front face (x > 0) and of the back face (x < 0) that cross on the picture: (front, back, lo, hi, n)."""
    B = cube_bars(); out = []
    for i, (a, l, u) in enumerate(B):
        for j, (b, m, v) in enumerate(B):
            if a and b and a != b and l[0] > 0 > m[0]:
                n = np.cross(CUBE_VIEW, np.eye(3)[b]); n /= np.linalg.norm(n)               # across the back bar, on the picture
                c = np.array([[(v if k >> e & 1 else m)[e] for e in range(3)] for k in range(8)]) @ n
                f = np.array([[(u if k >> e & 1 else l)[e] for e in range(3)] for k in range(8)]) @ n
                q = np.cross(CUBE_VIEW, np.eye(3)[a]); q /= np.linalg.norm(q)
                s = lambda x, y: ((x + y) / 2) @ q
                w = np.array([[(v if k >> e & 1 else m)[e] for e in range(3)] for k in range(8)]) @ q
                if f.min() < c.min() and f.max() > c.max() and w.min() < s(l, u) < w.max():
                    out.append((i, j, c.min(), c.max(), n))
    return out


@picture("cube-impossible")
def impossible_cube():
    B = cube_bars(); S = []; cut = crossed()[0]
    for i, (a, l, u) in enumerate(B):
        if i == cut[0]:                                                                   # the front bar is sawn along the line of sight of the back bar
            S += box(l, u, (cut[4], cut[2])), box(l, u, (-cut[4], -cut[3]))
        else:
            S.append(box(l, u))
    for k in range(8):
        m = np.array([(1 if k >> i & 1 else -1) * .425 for i in range(3)])
        S.append(box(m - .075, m + .075))
    far = .5 * CUBE_VIEW.sum()
    S = facets(np.vstack([solid(q, "#ffffff") for q in S]), lambda p, axis: np.array([.72, .45, .95])[axis] * (.62 + .38 * (p @ CUBE_VIEW) / far))
    return outlined(1080, 1000, S, "glace", CUBE_VIEW * 20, (0, 0, 0), 1.75, ortho=True)


@check("cube-impossible")
def check_cube():
    c = crossed()
    yield "crossings between the front face and the back face, minus 2", len(c) - 2, 0
    yield "width of the gap seen minus width of the back bar", (c[0][3] - c[0][2]) - .15 * np.abs(np.delete(c[0][4], cube_bars()[c[0][1]][0])).sum(), 1e-9


# ---------------------------------------------------------------- a collision, simulated
FIELD, R_TRACK, Z_TRACK = 4.0, 1.20, 2.8      # tesla, metres
LOSS = .03                                    # GeV lost by a charged particle per metre of the tracker


def boost(p, b):
    """Four-vector (E, x, y, z) seen from the frame where its own frame has the velocity b."""
    b = np.asarray(b, float); b2 = b @ b; g = 1 / math.sqrt(1 - b2); bp = p[1:] @ b
    return np.concatenate([[g * (p[0] + bp)], p[1:] + b * ((g - 1) * bp / b2 + g * p[0])])


def event(seed=11):
    """One proton collision with two jets and a Z boson that decays into two muons, over the soft background of others.
    Particles: (kind, charge, px, py, pz, z0), kind 0 charged hadron, 1 photon, 2 neutral hadron, 3 muon; momenta in GeV."""
    g, out = np.random.default_rng(seed), []
    soft = 8                                                                              # simultaneous collisions along the beam
    for v in range(soft):
        z0 = 0. if v == 0 else g.normal(0, .05)
        for kind, mean in ((0, 32 if v else 46), (1, 30), (2, 6)):                        # |eta| < 2.5, about 6.5 charged hadrons per unit
            for _ in range(g.poisson(mean)):
                pt = spectrum(g, 1.1 if kind == 0 else .7); eta, f = g.uniform(-2.5, 2.5), g.uniform(-np.pi, np.pi)
                out.append((kind, g.choice([-1, 1]) if kind == 0 else 0, pt * math.cos(f), pt * math.sin(f), pt * math.sinh(eta), z0))
    jets = [(182., math.radians(208), .35), (96., math.radians(318), -.75)]               # transverse momentum, angle, pseudorapidity
    for pt, f, eta in jets:
        axis = np.array([math.cos(f), math.sin(f), math.sinh(eta)]); p = pt * np.linalg.norm(axis); axis /= np.linalg.norm(axis)
        a = np.cross(axis, (0, 0, 1)); a /= np.linalg.norm(a); b = np.cross(axis, a); left = p
        while left > .6:                                                                  # shares z drawn from (1 - z)^3 / z
            z = (.6 / p) ** (1 - g.random())
            if g.random() > (1 - z) ** 3 or z * p > left:
                left -= .2; continue
            left -= z * p; kt, w = g.exponential(.32) + .05, g.uniform(0, 2 * np.pi)
            q = z * p * axis + kt * (math.cos(w) * a + math.sin(w) * b)
            kind = g.choice([0, 1, 2], p=[.62, .28, .10])
            out.append((kind, g.choice([-1, 1]) if kind == 0 else 0, *q, 0.))
    qx, qy = (-sum(pt * h(f) for pt, f, _ in jets) for h in (math.cos, math.sin)); y, m = .25, 91.19
    mt = math.sqrt(m * m + qx * qx + qy * qy); E, qz = mt * math.cosh(y), mt * math.sinh(y)
    c, w = .22, 1.05; s = math.sqrt(1 - c * c); k = m / 2                                 # direction of the decay in the frame of the Z
    for sign in (1, -1):
        mu = boost(np.array([k, sign * k * s * math.cos(w), sign * k * s * math.sin(w), sign * k * c]), np.array([qx, qy, qz]) / E)
        out.append((3, sign, *mu[1:], 0.))
    return out, (E, qx, qy, qz)


def spectrum(g, p0, n=7):
    """Transverse momentum of a soft particle: density proportional to p / (1 + p / p0)^n."""
    a, b = g.gamma(2), g.gamma(n - 2)
    return p0 * a / b


def path(part, stop=3., step=.006):
    """Points (n, 3) of a track, metres: the curvature follows the field, the momentum falls in the tracker."""
    kind, q, px, py, pz, z0 = part
    pt, f, slope = math.hypot(px, py), math.atan2(py, px), pz / math.hypot(px, py)
    x = y = 0.; z = z0; out = [(x, y, z)]
    for _ in range(6000):
        r = math.hypot(x, y)
        if kind == 3:
            if r > stop:
                break
        elif r > R_TRACK or abs(z) > Z_TRACK:
            break
        f -= .5 * .299792 * q * FIELD / pt * step                                             # a positive charge turns clockwise, field towards the viewer
        x += math.cos(f) * step; y += math.sin(f) * step; z += slope * step
        f -= .5 * .299792 * q * FIELD / pt * step
        if q and r < R_TRACK:
            pt = pt - LOSS * step
            if pt < .04:
                break
        out.append((x, y, z))
    return np.array(out)


def tracks(cam, width):
    """The charged hadrons, coloured by their transverse momentum, and the two muons in white; the hadrons fade towards the edge of the detector."""
    c = style.Canvas(cam)
    for p in event()[0]:
        if p[0] == 0:
            x = path(p); t = min(1, max(0, math.log(math.hypot(p[2], p[3]) / .25) / math.log(24)))
            fade = 1 - np.clip((np.hypot(x[:, 0], x[:, 1]) / R_TRACK - .5) / .5, 0, 1) ** 2
            c.threads(x, style.glow(.4 + .44 * t, "aube") * (fade * (.4 + .7 * t))[:, None], .75 + .9 * t)
        elif p[0] == 3:
            c.threads(path(p, 4.), style.linear("#fff6f2"), width)                                 # out of the frame at both ends
    return c.picture(1.5, .2, 5)


@picture("collision-de-protons")
def collision():
    """Transverse view: the beams are perpendicular to the picture. The tracks fade towards the edge of the detector."""
    return tracks(style.camera((0, 0, 9), wide=2.5, up=(0, 1, 0)), 1.6)


@picture("collision-vue-de-biais")
def collision_oblique():
    """The same collision in perspective: the soft tracks are helices along the beam."""
    return tracks(style.camera((5.2, 2.4, 4.6), (-.05, -.12, .3), 46, 1200, 800, (0, 1, 0)), 1.6)


@check("collision-de-protons")
def check_collision():
    parts, Z = event(); mu = [np.array(p[2:5]) for p in parts if p[0] == 3]
    E = sum(np.linalg.norm(p) for p in mu); p = sum(mu)
    yield "mass of the two muons minus 91.19 GeV", math.sqrt(E * E - p @ p) - 91.19, 1e-6
    yield "transverse momentum of the muons minus that of the Z", np.hypot(p[0] - Z[1], p[1] - Z[2]), 1e-9
    g = np.random.default_rng(5); s = np.array([spectrum(g, 1.1) for _ in range(200000)])
    yield "mean transverse momentum of the soft hadrons minus 0.55 GeV", s.mean() - .55, .01
    t = path((3, 1, 10., 0, 0, 0.), stop=1.1); a, b, c = t[0, :2], t[len(t) // 2, :2], t[-1, :2]
    r = np.linalg.norm(b - a) * np.linalg.norm(c - b) * np.linalg.norm(a - c) / (2 * abs(np.cross(b - a, c - a)))
    yield "radius of a 10 GeV track minus p / (0.3 B), relative", r / (10 / (.299792 * FIELD)) - 1, 5e-3
    n = [sum(1 for p in parts if p[0] == 0), sum(1 for p in parts if p[0] == 0 and math.hypot(p[2], p[3]) < .3 * FIELD * R_TRACK / 2)]
    print(f"    {n[0]} charged hadrons, {n[1]} below {.3 * FIELD * R_TRACK / 2:.2f} GeV; muons: {[round(float(np.hypot(*q[:2])), 1) for q in mu]} GeV")


# ---------------------------------------------------------------- strange attractors
def turn(yaw, pitch, roll=0.):
    """Camera axes (right, up, towards the viewer) as rows; degrees."""
    a, b, c = (math.radians(t) for t in (yaw, pitch, roll))
    m = np.array([[math.cos(a), math.sin(a), 0], [-math.sin(b) * math.sin(a), math.sin(b) * math.cos(a), math.cos(b)],
                  [math.cos(b) * math.sin(a), -math.cos(b) * math.cos(a), math.sin(b)]])
    return np.array([[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]]) @ m


FLOWS = {"attracteur-de-thomas": (0, [.185], [.1, 0, 0], .05), "attracteur-de-halvorsen": (1, [1.4], [-5, 0, 0], .004),
         "attracteur-d-aizawa": (2, [.95, .7, .6, 3.5, .25, .1], [.1, 0, 0], .008)}


def attractor(name, w, h, view, palettes, n=60_000_000, gain=60., fill=.95, blur=.55, power=1.):
    """Time spent by one trajectory in each pixel, logarithmic scale; the colour goes from the first palette to the second with the speed."""
    kind, p, q, dt = FLOWS[name]; p = np.array(p, float); R = turn(*view)
    q = np.array(q, float); pts = np.zeros((60000, 3), np.float32); call("orbit", kind, p, q, float(dt), ("l", 20000), ("l", 1), pts[:20000])
    call("orbit", kind, p, q, float(dt), ("l", 60000), ("l", 12), pts)
    x, y = pts @ R[0], pts @ R[1]; k = 2; W, H = w * k * style.SCALE, h * k * style.SCALE
    s = min(W / np.ptp(x), H / np.ptp(y)) * fill
    m = np.array([*(s * R[0]), W / 2 - s * (x.max() + x.min()) / 2, *(-s * R[1]), H / 2 + s * (y.max() + y.min()) / 2])
    if FAST:
        n //= 5
    hist = np.zeros((H, W, 2), np.float32)
    call("light", kind, p, q, float(dt), ("l", 20000), ("l", n), m, W, H, hist)
    return density(hist, k, blur * style.SCALE, gain, palettes, lambda v, ok: np.percentile(v[ok], [4, 96]), 99.7, power)


def density(hist, k, blur, gain, palettes, span, top, power=1.):
    """Two gradients from pure black: the light is the logarithm of the time spent, the place between the two the mean of the second value."""
    d = shrink(hist, k); d = np.stack([ndimage.gaussian_filter(d[..., c], blur) for c in (0, 1)], -1) if blur else d
    a = d[..., 0]; v = d[..., 1] / (a + 1e-9); lo, hi = span(v, a > np.percentile(a[a > 0], 5)); u = np.clip((v - lo) / (hi - lo), 0, 1)[..., None]
    a = a / np.percentile(a[a > 0], top); t = np.clip(np.log1p(gain * a) / math.log1p(gain), 0, 1) ** power
    return srgb((1 - u) * style.glow(t, palettes[0]) + u * style.glow(t, palettes[1]))


@picture("attracteur-de-thomas")
def thomas():
    """Thomas attractor along x = y = z, fire where it is slow, orchid where it is fast."""
    return attractor("attracteur-de-thomas", 1080, 1080, (135, 35.26), ("feu", "orchidee"), gain=400.)


@picture("attracteur-de-halvorsen")
def halvorsen():
    """Halvorsen attractor along x = y = z, dawn where it is slow, fire where it is fast."""
    return attractor("attracteur-de-halvorsen", 1080, 1000, (135, 35.26), ("aube", "feu"))


@picture("attracteur-d-aizawa")
def aizawa():
    """Langford's flow, called Aizawa attractor, from 18 degrees above: ice where it is slow, orchid where it is fast."""
    return attractor("attracteur-d-aizawa", 1080, 1000, (30, 18), ("glace", "orchidee"))


JONG = (1.4, -2.3, 2.4, -2.1)


@picture("attracteur-de-de-jong")
def dejong():
    """Visits of the de Jong map: ice after the short jumps, lagoon after the long ones."""
    w, k = 1080 * style.SCALE, 2; p = np.array(JONG, float); W = w * k
    hist = np.zeros((W, W, 2), np.float32); s = 4.12 / W
    call("dejong", p, ("l", 40_000_000 if FAST else 250_000_000), W, W, -2.06, 2.06, s, hist)
    return density(hist, k, 0, 30, ("glace", "lagon"), lambda v, ok: (.6, 3.), 99.6)


def _exponent(name):
    def f():
        kind, p, q, dt = FLOWS[name]; p = np.array(p, float)
        l = [call("lyapunov", kind, p, np.array(q, float), float(dt / d), ("l", 40000 * d), ("l", 3_000_000 * d), real=True) for d in (1, 2)]
        print(f"    largest Lyapunov exponent {l[0]:.4f}, {l[1]:.4f} with half the step")
        yield "exponent not above zero", float(min(l) <= .01), 0
        yield "relative change with half the step", l[1] / l[0] - 1, .05
    return f


for _name in FLOWS:
    CHECKS[_name] = _exponent(_name)


@check("attracteur-de-de-jong")
def check_dejong():
    l = [call("dejong_lyapunov", np.array(JONG, float), ("l", n), real=True) for n in (5_000_000, 20_000_000)]
    print(f"    largest Lyapunov exponent {l[0]:.4f}, {l[1]:.4f} per step")
    yield "exponent not above zero", float(min(l) <= .01), 0


# ---------------------------------------------------------------- ruled surfaces: straight threads
@picture("paraboloide-hyperbolique")
def saddle():
    """z = h x y on the square |x|, |y| <= 1: two families of straight threads, coloured by the height, on a luminous film."""
    h, u, s = .8, np.linspace(-1, 1, 33), np.linspace(-1, 1, 121); z = lambda x, y: np.stack(np.broadcast_arrays(x, y, h * x * y), -1)
    tint = lambda p: style.glow(.62 + .29 * p[..., 2] / h, "aurore"); c = style.Canvas(style.camera((3.6, -5.4, 1.7), (-.05, -.03, -.25), 27, 1080, 860))
    p = z(s[:, None], s); c.veil(p, tint(p), .1, 6)
    for p in (z(u[:, None], s), z(s, u[:, None])):
        side = np.abs(u) == 1; c.threads(p, tint(p) * np.where(side, 1.1, .6)[:, None, None], np.where(side, 1.9, .8)[:, None])
    return c.picture(1.8)


@picture("conoide-de-plucker")
def conoid():
    """z = h sin 2t: a horizontal thread turns about the axis while it goes up and down twice a turn; coloured by the height."""
    h = .62; t = np.arange(720) * np.pi / 360; e = np.stack([np.cos(t), np.sin(t), h * np.sin(2 * t)], -1); s = np.linspace(0, 1, 60)[:, None, None]; c = style.Canvas(style.camera((-1.2, -6.4, 3.4), (.02, 0, 0), 19.4, 1080, 860))
    tint = lambda p: style.glow(.56 + .29 * p[..., 2] / h, "aube"); p = s * e * [1, 1, 0] + e * [0, 0, 1]; c.veil(p, tint(p), .1, 6, (False, True))
    c.threads(p[:, ::4].swapaxes(0, 1), tint(p[:, ::4].swapaxes(0, 1)) * .5, .75); c.threads(e, tint(e) * 1.1, 1.8, True)
    return c.picture(1.6)


@picture("tangentes-d-une-helice")
def developable():
    """The tangents of a circular helix, one side only, all cut at the same length; coloured by the place on the helix."""
    turns, r, p, l = 2.1, .55, .165, 1.75; t = np.linspace(-turns, turns, 1401) * np.pi; a = np.stack([r * np.cos(t), r * np.sin(t), p * t], -1)
    d = np.stack([-r * np.sin(t), r * np.cos(t), p + 0 * t], -1) / math.hypot(r, p); q = a + np.linspace(0, l, 50)[:, None, None] * d
    col = style.glow(.34 + .5 * (t - t[0]) / np.ptp(t), "glace"); c = style.Canvas(style.camera((0, -8.2, 5.2), (0, 0, .52), 25.5, 1080, 940))
    c.veil(q, np.broadcast_to(col, q.shape), .07, 6); c.threads(q[:, ::7].swapaxes(0, 1), np.repeat(col[::7, None], 50, 1) * .5, .8); c.threads(a, col * 1.3, 2.4); c.threads(q[-1], col, 1.5)
    return c.picture(1.6)


@check("tangentes-d-une-helice")
def check_ruled():
    """Gaussian curvature from the first and second forms, by finite differences: zero for the tangents, negative for the saddle and the conoid."""
    def curvature(f, u, v, h=1e-3):
        fu, fv = (f(u + h, v) - f(u - h, v)) / (2 * h), (f(u, v + h) - f(u, v - h)) / (2 * h)
        uu, vv = (f(u + h, v) - 2 * f(u, v) + f(u - h, v)) / h ** 2, (f(u, v + h) - 2 * f(u, v) + f(u, v - h)) / h ** 2
        uv = (f(u + h, v + h) - f(u + h, v - h) - f(u - h, v + h) + f(u - h, v - h)) / (4 * h * h)
        n = np.cross(fu, fv); n /= np.linalg.norm(n)
        return ((uu @ n) * (vv @ n) - (uv @ n) ** 2) / ((fu @ fu) * (fv @ fv) - (fu @ fv) ** 2)
    r, p = .55, .165
    helix = lambda t, s: np.array([r * math.cos(t) - s * r * math.sin(t), r * math.sin(t) + s * r * math.cos(t), p * (t + s)])
    cone = lambda t, s: np.array([s * math.cos(t), s * math.sin(t), .62 * math.sin(2 * t)])
    sad = lambda x, y: np.array([x, y, .8 * x * y])
    yield "curvature of the tangent surface", max(abs(curvature(helix, t, s)) for t in (0, 1, 2) for s in (.5, 1, 2)), 1e-5
    yield "curvature of the saddle not negative", float(max(curvature(sad, x, y) for x in (-.5, 0, .7) for y in (-.3, 0, .9)) >= 0), 0
    yield "curvature of the conoid not negative", float(max(curvature(cone, t, s) for t in (0, .3, 1) for s in (.3, .7, 1)) >= 0), 0


@picture("limacons-de-pascal")
def limacons():
    """r = b + cos t, one curve for each height, from b = 0 at the top to b = 2.4 at the bottom; the cardioid, b = 1, is the bright one."""
    t = np.linspace(0, 2 * np.pi, 721); c = style.Canvas(style.camera((-6.5, -11.5, 11.0), (.62, -.16, 1.22), 21, 1080, 960))
    for i in range(49):
        b = i / 20; r = b + np.cos(t); p = np.stack([r * np.cos(t), r * np.sin(t), 0 * t + 1.35 * (2.4 - b)], -1); heart = i == 20
        c.threads(p, style.glow(.98 if heart else .92 - .54 * i / 48, "lagon") * (1.4 if heart else .95), 2.6 * np.clip(7 * r, .3, 1) if heart else 1.1)
    return c.picture(1.6)


# ---------------------------------------------------------------- command line
def main():
    global FAST
    a, out = sys.argv[1:], OUT
    if "--list" in a:
        print("\n".join(PICTURES)); return 0
    if "--fast" in a:
        a.remove("--fast"); FAST = True
    if "--out" in a:
        k = a.index("--out"); out = Path(a[k + 1]); del a[k:k + 2]
    if "--check" in a:
        a.remove("--check"); bad = 0
        for name in a or CHECKS:
            print(name)
            for what, value, limit in CHECKS[name]():
                ok = abs(value) <= limit; bad += not ok
                print(f"  {'ok ' if ok else 'BAD'} {what}: {value:.4g} (limit {limit:g})", flush=True)
        return bad > 0
    big = "--large" in a
    if big:
        a.remove("--large")
    out.mkdir(parents=True, exist_ok=True)
    for name in a or PICTURES:
        t = time.time(); r = style.large(name, PICTURES[name]) if big else style.save(name, PICTURES[name](), 170_000, out)
        print(f"{name}: {r}, {time.time() - t:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
