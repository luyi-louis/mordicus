#!/usr/bin/env python3
"""Compute the classic pictures of the picture of the day: Images/<id>.webp.

Penrose tilings, Sierpinski, cardioids, impossible figures, a simulated collision, strange attractors, ruled surfaces.

Usage:  python3 -B outils/images/classiques.py [--out DIR] [--fast] [id ...]   compute (every picture by default)
        python3 -B outils/images/classiques.py --check [id ...]                checks of the mathematics, nothing written
        python3 -B outils/images/classiques.py --list

Needs numpy, scipy, Pillow and a C compiler named cc with OpenMP: the loops that numpy cannot vectorise (ray tracing, trajectories) are the C text KERNELS, compiled into a temporary folder.
Solids are path traced: triangles and round rods in a bounding volume hierarchy, lamps, sky; light met
after a bounce is capped, against sparks.
The captions are in Images/classiques.json. Colour: lightness carries the information, never the hue alone."""
# SPDX-License-Identifier: Apache-2.0
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
import ctypes, io, math, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage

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
typedef struct { float f0, rough, metal, mirror, opacity, glow, floor, spare; } Mat;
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
static float reach(V o, V d, float tmax) {                                       /* part of the light that crosses the veils */
    float k = 1; Hit h;
    for (int n = 0; n < 24; n++) {
        if (!trace(o, d, tmax, &h)) return k;
        k *= 1 - M[(int)S[h.id].mat].opacity; if (k < .01f) return 0;
        o = mad(o, d, h.t + 2e-4f); tmax -= h.t + 2e-4f; if (tmax <= 0) return k;
    }
    return 0;
}
static void frame(V n, V *a, V *b) { *a = unit(fabsf(n.x) < .7f ? cross(n, v3(1, 0, 0)) : cross(n, v3(0, 1, 0))); *b = cross(n, *a); }
typedef struct { V eye, right, up, front; float field, ortho; V sky0, sky1, back0, back1; float cx, cy, spread, fade0, fade1; V centre; int nl; } View;
static V sky(const View *w, V d) { return mix(w->sky0, w->sky1, .5f + .5f * d.z); }
static float ggx(float nh, float a) { float a2 = a * a, d = nh * nh * (a2 - 1) + 1; return a2 / (PI * d * d); }
static float smith(float c, float a) { float a2 = a * a; return 2 * c / (c + sqrtf(a2 + (1 - a2) * c * c)); }

static V radiance(V o, V d, V back, const View *w, const float *lamps, Q *q) {
    V sum = v3(0, 0, 0), thr = v3(1, 1, 1); int straight = 1, depth = 0;
    for (int n = 0; n < 40 && depth < 3; n++) {
        Hit h; if (!trace(o, d, 1e30f, &h)) return add(sum, had(thr, straight ? back : sky(w, d)));
        const Prim *p = S + h.id; Mat m = M[(int)p->mat]; V x = mad(o, d, h.t), ng, ns, c; float ra, rb;
        if (m.opacity < 1) { draw2(q, &ra, &rb); if (ra >= m.opacity) { o = mad(x, d, 2e-4f); continue; } }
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
        if (m.floor > 0 && straight) {                                            /* the floor melts into the ground colour */
            V f = sub(x, w->centre); f = mad(f, w->front, 0); float r = sqrtf(f.x * f.x + f.y * f.y), k = (r - w->fade0) / (w->fade1 - w->fade0);
            k = k < 0 ? 0 : k > 1 ? 1 : k; k = k * k * (3 - 2 * k); sum = add(sum, had(thr, mul(back, k))); thr = mul(thr, 1 - k); if (k > .999f) return sum;
        }
        if (dot(ns, d) > -1e-3f) ns = ng;
        V on = mad(x, ng, 3e-4f), v = mul(d, -1);
        if (m.mirror > 0) { thr = had(thr, c); d = mad(d, ns, -2 * dot(d, ns)); o = on; continue; }
        float nv = fmaxf(dot(ns, v), 1e-3f), al = m.rough * m.rough; V spec = m.metal > 0 ? c : v3(m.f0, m.f0, m.f0), dif = m.metal > 0 ? v3(0, 0, 0) : c;
        int all = depth == 0 || w->nl < 2, one = 0;                               /* after a bounce, one lamp drawn at random stands for all */
        if (!all) { draw2(q, &ra, &rb); one = ra * w->nl; }
        for (int k = 0; k < w->nl; k++) {
            if (!all && k != one) continue;
            const float *L = lamps + 7 * k; V to = sub(v3(L[0], L[1], L[2]), x); float d2 = dot(to, to), dist = sqrtf(d2), s2 = L[3] * L[3] / d2, cm = sqrtf(fmaxf(0, 1 - s2)), r1, r2;
            draw2(q, &r1, &r2); float ct = 1 - r1 * (1 - cm), stt = sqrtf(fmaxf(0, 1 - ct * ct)), ph = 2 * PI * r2; V z = mul(to, 1 / dist), a, b; frame(z, &a, &b);
            V l = unit(add(mul(z, ct), add(mul(a, stt * cosf(ph)), mul(b, stt * sinf(ph))))); float nl = dot(ns, l); if (nl <= 0 || dot(ng, l) <= 0) continue;
            float vis = reach(on, l, dist - L[3] * 1.001f); if (vis <= 0) continue;
            V hh = unit(add(l, v)); float vh = fmaxf(dot(v, hh), 0), fr = powf(1 - vh, 5), g = ggx(fmaxf(dot(ns, hh), 0), al) * smith(nl, al) * smith(nv, al) / (4 * nl * nv);
            V F = add(spec, mul(sub(v3(1, 1, 1), spec), fr)), f = add(mul(F, g), mul(had(dif, v3(1 - F.x, 1 - F.y, 1 - F.z)), 1 / PI));
            V e = mul(had(had(thr, f), v3(L[4], L[5], L[6])), nl * 2 * PI * (1 - cm) * vis * (all ? 1 : w->nl)); float t = fmaxf(e.x, fmaxf(e.y, e.z));
            sum = add(sum, depth && t > .6f ? mul(e, .6f / t) : e);                  /* rare bright paths, seen as sparks, are held back */
        }
        depth++; straight = 0; draw2(q, &ra, &rb); V a, b; frame(ns, &a, &b);
        float fv = m.f0 + (1 - m.f0) * powf(1 - nv, 5), pick, rc; draw2(q, &pick, &rc); float ps = m.metal > 0 ? 1 : fminf(.5f, .15f + fv);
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
    View k; memcpy(&k.eye, f, 12 * 4); k.field = f[12]; k.ortho = f[13]; memcpy(&k.sky0, f + 14, 12 * 4); k.cx = f[26]; k.cy = f[27]; k.spread = f[28];
    k.fade0 = f[29]; k.fade1 = f[30]; k.centre = v3(f[31], f[32], f[33]); k.nl = nl; float cap = f[34];
    #pragma omp parallel for schedule(dynamic, 4)
    for (int j = 0; j < h; j++) for (int i = 0; i < w; i++) {
        V s = v3(0, 0, 0); float gx = ((i + .5f) / w - k.cx) * w / h, gy = (j + .5f) / h - k.cy, g = sqrtf(gx * gx + gy * gy) / k.spread; g = g > 1 ? 1 : g;
        V back = mix(k.back0, k.back1, g * g * (3 - 2 * g));
        for (int n = 0; n < spp; n++) {
            Q q = {mix32(j * 73856093u ^ i * 19349663u), n, spp, 0}; float a, b; draw2(&q, &a, &b);
            float x = ((i + a) / w - .5f) * k.field, y = (.5f * h - j - b) / w * k.field; V o, d;
            if (k.ortho > 0) { o = add(k.eye, add(mul(k.right, x), mul(k.up, y))); d = k.front; }
            else { o = k.eye; d = unit(add(k.front, add(mul(k.right, x), mul(k.up, y)))); }
            V c = radiance(o, d, back, &k, lamps, &q); float t = fmaxf(c.x, fmaxf(c.y, c.z)); if (t > cap) c = mul(c, cap / t); s = add(s, c);
        }
        float *p = out + 3 * ((long)j * w + i); p[0] = s.x / spp; p[1] = s.y / spp; p[2] = s.z / spp;
    }
}

/* ---- light added to a picture: points (x, y) in pixels, three weights each, shared between four pixels */
void splat(long n, const float *xy, const float *c, int w, int h, float *out) {
    for (long k = 0; k < n; k++) {
        float x = xy[2 * k] - .5f, y = xy[2 * k + 1] - .5f; int i = floorf(x), j = floorf(y); if (i < 0 || j < 0 || i > w - 2 || j > h - 2) continue;
        float u = x - i, v = y - j, q[4] = {(1 - u) * (1 - v), u * (1 - v), (1 - u) * v, u * v};
        float *p[4]; p[0] = out + 3 * ((long)j * w + i); p[1] = p[0] + 3; p[2] = p[0] + 3 * w; p[3] = p[2] + 3;
        for (int e = 0; e < 4; e++) for (int b = 0; b < 3; b++) p[e][b] += q[e] * c[3 * k + b];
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


_M1 = np.array([[.4122214708, .5363325363, .0514459929], [.2119034982, .6806995451, .1073969566], [.0883024619, .2817188376, .6299787005]])
_M2 = np.array([[.2104542553, .7936177850, -.0040720468], [1.9779984951, -2.4285922050, .4505937099], [.0259040371, .7827717662, -.8086757660]])


def oklab(c):
    return np.cbrt(np.asarray(c) @ _M1.T) @ _M2.T


def ramp(t, colours, at=None):
    """Colours met in the perceptual space OKLab, in linear light."""
    lab = oklab(np.array([linear(c) for c in colours]))
    at = np.linspace(0, 1, len(colours)) if at is None else at
    t = np.clip(t, 0, 1)
    x = np.stack([np.interp(t, at, lab[:, k]) for k in range(3)], -1)
    return np.clip((x @ np.linalg.inv(_M2).T) ** 3 @ np.linalg.inv(_M1).T, 0, None)


def tone(x, exposure=1.):
    """Soft shoulder above mid grey, in linear light."""
    x = np.asarray(x) * exposure
    return srgb(x * (1 + x / 5) / (1 + x))


def shrink(a, k):
    h, w = a.shape[0] // k * k, a.shape[1] // k * k
    return a[:h, :w].reshape(h // k, k, w // k, k, *a.shape[2:]).mean((1, 3))


def save(name, rgb, limit=128_000, out=None):
    """rgb: sRGB from 0 to 1. The best WebP quality that stays under the limit."""
    a = np.clip(rgb, 0, 1) * 255
    a += np.random.default_rng(1).uniform(-.5, .5, a.shape[:2])[..., None]        # against bands in the dark gradients
    im = Image.fromarray(np.clip(np.round(a), 0, 255).astype(np.uint8))
    for q in (94, 92, 90, 87, 84, 80, 76, 72, 67, 62, 56, 50, 44):
        f = io.BytesIO(); im.save(f, "WEBP", quality=q, method=6)
        if f.tell() <= limit:
            break
    path = (out or OUT) / f"{name}.webp"
    path.write_bytes(f.getvalue())
    print(f"{path}  {im.width} x {im.height}  {f.tell() // 1000} kB  quality {q}", flush=True)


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


def grid(p, n, col, mat=0):
    """Smooth surface: points and normals (i, j, 3), one colour or an array (i, j, 3)."""
    c = np.broadcast_to(linear(col) if isinstance(col, str) else np.asarray(col), p.shape)
    f = lambda x: (x[:-1, :-1].reshape(-1, 3), x[1:, :-1].reshape(-1, 3), x[1:, 1:].reshape(-1, 3), x[:-1, 1:].reshape(-1, 3))
    P, N, C = f(p), f(n), f(c)
    out = np.vstack([tri(P[0], P[i], P[j], (C[0], C[i], C[j]), mat, (N[0], N[i], N[j])) for i, j in ((1, 2), (2, 3))])
    area = np.linalg.norm(np.cross(out[:, 3:6] - out[:, 0:3], out[:, 6:9] - out[:, 0:3]), axis=1)
    return out[area > 1e-12]


def material(f0=.04, rough=.35, metal=0, mirror=0, opacity=1, glow=0, floor=0):
    return [f0, rough, metal, mirror, opacity, glow, floor, 0]


def shot(w, h, solid, mats, eye, look, field, lamps, up=(0, 0, 1), ortho=False, sky=("#0a0c12", "#5a6884"), back=("#22304a", "#05070d"),
         halo=(.5, .5, .9), fade=(5, 12), spp=48, cap=6.):
    """field: width seen, in units of length (ortho) or of the distance to the eye. lamps: (centre, radius, linear colour)."""
    eye, look = np.asarray(eye, float), np.asarray(look, float)
    front = look - eye; front /= np.linalg.norm(front)
    right = np.cross(front, up); right /= np.linalg.norm(right)
    f = np.concatenate([eye, right, np.cross(right, front), front, [field, float(ortho)], linear(sky[0]), linear(sky[1]), linear(back[0]), linear(back[1]),
                        halo, fade, look, [cap]]).astype(np.float32)
    L = np.array([[*c, r, *rgb] for c, r, rgb in lamps], np.float32)
    solid, mats = np.ascontiguousarray(solid, np.float32), np.array(mats, np.float32)
    if FAST:
        w, h, spp = w // 2, h // 2, max(8, spp // 4)
    out = np.zeros((h, w, 3), np.float32)
    call("scene", ("l", len(solid)), solid, mats)
    call("render", w, h, spp, f, len(L), L, out)
    return out


def lamp(centre, radius, power, tint=(1, 1, 1)):
    """power: the light received at the origin, facing the lamp."""
    d2 = float(np.dot(centre, centre))
    return centre, radius, np.array(tint, float) * power * d2 / (math.pi * radius ** 2)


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


def tiles3d(p, colour, gap, bevel, h, mat, z=0.):
    """Tiles with a bevelled edge; p (n, 4), the diagonal from corner 0 to corner 2 lies inside."""
    turn = ((p[:, 1] - p[:, 0]).conjugate() * (p[:, 2] - p[:, 0])).imag < 0
    p = np.where(turn[:, None], p[:, ::-1][:, [3, 0, 1, 2]], p)
    lo, hi = inset(p, gap), inset(p, gap + bevel)
    out = [quad(*(xy(hi[:, k], z + h) for k in range(4)), colour, mat)]
    for k in range(4):
        j = (k + 1) % 4
        out += [quad(xy(lo[:, k], z), xy(lo[:, j], z), xy(hi[:, j], z + h), xy(hi[:, k], z + h), colour, mat)]
    return np.vstack(out)


@picture("cerfs-volants-de-penrose")
def penrose_kites():
    q, a, b, c, d = whole(*kites(7, view=26))
    ang = np.round(np.angle(c - a) / (np.pi / 5)) % 10
    col = np.where(q[:, None], ramp(.45 + .28 * np.cos(ang * np.pi / 5 - .6), ["#0b2350", "#1f5fa8", "#79b8e6"]),
                   ramp(.55 + .25 * np.cos(ang * np.pi / 5 - .6), ["#b05a10", "#f0a830", "#ffe9a8"]))
    s = tiles3d(np.stack([a, b, c, d], 1), col, .035, .06, .07, 0)
    s = np.vstack([s, quad([-60, -60, 0], [60, -60, 0], [60, 60, 0], [-60, 60, 0], "#0a0d14", 1)])
    return tone(shot(1080, 1080, s, [material(rough=.22, f0=.05), material(rough=.8)], (0, -17, 30), (0, -.4, 0), .62,
                     [lamp((-26, 18, 22), 5, 2.4, (1, .93, .82)), lamp((30, 24, 26), 9, .8, (.75, .85, 1))], sky=("#0a0c12", "#7a8cab"), spp=48), 1.6)


@picture("toit-de-wieringa")
def roof():
    acute, a, b, c = rhombs(8, view=36)
    z = np.concatenate([a, b, c]); u, i = np.unique(np.round(np.stack([z.real, z.imag], -1), 4), axis=0, return_inverse=True)
    level = heights(z, i.ravel(), len(a))
    z0 = level[i.ravel()].reshape(3, -1) * .5
    d = b + c - a; zd = z0[1] + z0[2] - z0[0]
    P = [xy(a, z0[0]), xy(b, z0[1]), xy(d, zd), xy(c, z0[2])]
    key = np.round(np.stack([(b + c).real, (b + c).imag], -1), 3); _, k = np.unique(key, axis=0, return_index=True)
    P = [p[k] for p in P]; q = acute[k]; zm = (z0[1] + z0[2])[k] / 2
    col = np.where(q[:, None], linear("#e8902a"), ramp((zm - zm.min()) / np.ptp(zm) * .6 + .25, ["#10204a", "#2f6fae", "#a9d6ee"]))
    s = [quad(*P, col, 0)]
    e = np.vstack([np.hstack([P[j], P[(j + 1) % 4]]) for j in range(4)])
    _, k = np.unique(np.round(e[:, :3] + e[:, 3:], 3), axis=0, return_index=True)         # an edge belongs to two rhombs: drawn once
    s.append(rods(e[k, :3], e[k, 3:], .035, "#f3e3c0", 1))
    return tone(shot(1200, 800, np.vstack(s), [material(rough=.4), material(rough=.3, metal=1)], (0, -19, 17), (0, 1.2, 0), .78,
                     [lamp((-24, 6, 18), 3, 2.6, (1, .92, .8)), lamp((24, 10, 30), 9, .5, (.7, .82, 1))], sky=("#0a0c12", "#7488aa"), back=("#0a1020", "#04060c"), spp=48), 1.6)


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
    n, w = 7, 1000
    q, a, b, c, d = whole(*kites(n, view=20))
    k, half = 3, 11.2
    from PIL import ImageDraw
    im = Image.new("RGB", (w * k, w * k)); dr = ImageDraw.Draw(im)
    f = lambda z: np.stack([(z.real / half + 1) * w * k / 2, (1 - z.imag / half) * w * k / 2], -1)
    pts = f(np.stack([a, b, c, d], 1))
    tint = {True: (14, 27, 66), False: (44, 52, 104)}
    for j in range(len(q)):
        o = [tuple(x) for x in pts[j]]
        dr.polygon(o, fill=tint[bool(q[j])]); dr.line(o + o[:1], fill=(5, 8, 22), width=4)
    base = shrink(linear(np.asarray(im) / 255), k)
    img = base
    for first, core, r in ((False, ("#4fa8ff", "#e6f4ff"), 3.0), (True, ("#ff9a14", "#fff0c4"), 5.0)):
        dist = np.full((w, w), 99., np.float32)
        for o, radius, m, g in zip(*arc_shapes(q, a, b, c, first)):                       # exact distance of each pixel to the nearest arc
            x, y, R = (o.real / half + 1) * w / 2, (1 - o.imag / half) * w / 2, radius / half * w / 2
            i0, i1, j0, j1 = (int(np.clip(v, 0, w)) for v in (x - R - 40, x + R + 40, y - R - 40, y + R + 40))
            if i0 >= i1 or j0 >= j1:
                continue
            z = (np.arange(i0, i1) + .5 - x) - 1j * (np.arange(j0, j1)[:, None] + .5 - y)
            in_ = np.abs(np.angle(z / m)) <= g; e = R * m * np.exp(1j * np.array([-g, g]))
            v = np.where(in_, np.abs(np.abs(z) - R), np.minimum(np.abs(z - e[0]), np.abs(z - e[1])))
            dist[j0:j1, i0:i1] = np.minimum(dist[j0:j1, i0:i1], v)
        cover = np.clip(r + .5 - dist, 0, 1)[..., None]; glow = np.exp(-dist / 7)[..., None]
        body = ramp(np.clip(1 - dist / r, 0, 1) ** .8, core)
        img = img * (1 - cover) * (1 - .55 * np.exp(-np.maximum(dist - r, 0) / 2.5)[..., None]) + body * cover + glow * linear(core[0]) * .16
    return srgb(img)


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
    i = spectrum2()
    spot = i ** .30                                                                       # weak spots lifted, as on an overexposed plate
    spot = np.where(i > 4e-5, spot, 0)
    bloom = shrink(6 * ndimage.gaussian_filter(spot, 3.2) + 70 * ndimage.gaussian_filter(spot * i ** .12, 8.) + 60 * ndimage.gaussian_filter(spot * i ** .2, 24), 2)
    return srgb(ramp(1 - np.exp(-2.3 * bloom), ["#050a18", "#12306e", "#3b86d0", "#b9e4f7", "#ffffff"], [0, .25, .5, .75, 1]))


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
    """Exponent of 2 in the binomial coefficients: the carries when k and n - k are added in base two (Kummer)."""
    rows, w, h, k = 128, 1080, 960, 3
    W, H = w * k, h * k
    pitch = W * .985 / rows; top = (H - rows * pitch * math.sqrt(3) / 2) * .62
    y, x = np.meshgrid(np.arange(H, dtype=np.float32) + .5, np.arange(W, dtype=np.float32) + .5, indexing="ij")
    dy = pitch * math.sqrt(3) / 2
    best, val = np.full((H, W), 1e9, np.float32), np.full((H, W), -1, np.int16)
    n0 = np.floor((y - top) / dy).astype(np.int32)
    table = np.full((rows + 4, rows + 4), -1, np.int16)
    for n in range(rows):
        table[n, :n + 1] = [bin(j).count("1") + bin(n - j).count("1") - bin(n).count("1") for j in range(n + 1)]
    for e in (-1, 0, 1):                                                                  # centres of the cells: x = W/2 + (j - n/2) pitch, y = top + (n + 2/3) dy
        n = n0 + e; j = np.round((x - W / 2) / pitch + n / 2).astype(np.int32)
        d = np.hypot(x - W / 2 - (j - n / 2) * pitch, y - top - (n + .6667) * dy)
        ok = d < best
        best = np.where(ok, d, best)
        val = np.where(ok, np.where((n >= 0) & (n < rows) & (j >= 0) & (j <= n), table[np.clip(n, 0, rows), np.clip(j, 0, rows)], -1), val)
    shade = ramp(np.array([1, .60, .49, .39, .30, .22, .15, .1]), ["#0a1330", "#17306e", "#2b62a8", "#58a4cf", "#fff3d2"], [0, .2, .4, .62, 1]).astype(np.float32)
    back = ramp(np.clip(1 - np.hypot(x / W - .5, y / H - .55)[::k, ::k] * 1.4, 0, 1), ["#05070f", "#0d1730"]).astype(np.float32).repeat(k, 0).repeat(k, 1)
    cell = np.where((best < .46 * pitch)[..., None] & (val >= 0)[..., None], shade[np.clip(val, 0, 7)], back)
    return srgb(shrink(cell, k))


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


@picture("tetraedre-de-sierpinski")
def tetrahedron():
    n = 6
    o, v = tetrix(n); g = v.mean(0) * [1, 1, 0]; s = 1 / 2 ** n
    a = math.radians(-14); R = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    p = [((o + s * x) - g) @ R.T for x in v]
    mid = sum(p) / 4; t = mid[:, 2] / math.sqrt(2 / 3)
    col = ramp(.1 + .95 * t, ["#c2451e", "#ee8f2c", "#ffd98a", "#fff6df"])
    S = [tri(p[i], p[j], p[k], col, 0) for i, j, k in ((0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3))]
    S.append(quad([-9, -9, -.001], [9, -9, -.001], [9, 9, -.001], [-9, 9, -.001], "#1a2438", 1))
    return tone(shot(1080, 960, np.vstack(S), [material(rough=.45), material(rough=.28, f0=.05, floor=1)], (.0, -3.3, 1.35), (0, 0, .335), .378,
                     [lamp((-2.6, -2.2, 3.4), .35, 3.0, (1, .93, .84)), lamp((3.2, -.8, 1.6), .5, .7, (.6, .75, 1))], sky=("#0c1018", "#6b7fa3"),
                     back=("#1b2a47", "#05070e"), halo=(.5, .55, .8), fade=(.8, 3.2), spp=48), 1.6)


@check("tetraedre-de-sierpinski")
def check_tetrix():
    o, v = tetrix(9)
    n = [len(np.unique(np.floor((o + v.mean(0) / 2 ** 9) @ np.linalg.inv(v[1:]) * 2 ** k), axis=0)) for k in (3, 8)]
    yield "box dimension minus 2", math.log2(n[1] / n[0]) / 5 - 2, .02


# ---------------------------------------------------------------- cardioids
@picture("cardioide-de-revolution")
def cardioid():
    """r = k (1 - cos t), t the angle from the vertical axis, for five values of k; a sector of the turn is taken away."""
    ks, S = (1, .8, .6, .4, .2), []
    f0, f1 = math.radians(-90 + 62), math.radians(270 - 62)
    t = np.pi * (1 - (1 - np.linspace(0, 1, 121)) ** 1.0); f = np.linspace(f0, f1, 181)
    T, F = np.meshgrid(t, f, indexing="ij")
    for i, k in enumerate(ks):
        r, dr = k * (1 - np.cos(T)), k * np.sin(T)
        rho, z = r * np.sin(T), r * np.cos(T)
        p = np.stack([rho * np.cos(F), rho * np.sin(F), z], -1)
        a, b = dr * np.cos(T) - r * np.sin(T), dr * np.sin(T) + r * np.cos(T)            # dz/dt, drho/dt
        l = np.hypot(a, b) + 1e-12
        n = np.stack([-a / l * np.cos(F), -a / l * np.sin(F), b / l], -1)
        col = ramp(np.array([.30, .47, .62, .78, .95])[i], ["#3a0d2e", "#8e1b3f", "#dd4a2f", "#f7a13a", "#ffe9a6"])
        S.append(grid(p, n, col, 0))
        for g in (f0, f1):
            c = np.stack([rho[:, 0] * math.cos(g), rho[:, 0] * math.sin(g), z[:, 0]], -1)
            S.append(rods(c[:-1], c[1:], .009, "#fff0c8", 1))
    S.append(quad([-30, -30, -2.02], [30, -30, -2.02], [30, 30, -2.02], [-30, 30, -2.02], "#1c3350", 2))
    return tone(shot(1080, 900, np.vstack(S), [material(rough=.32, f0=.05), material(rough=.3, metal=1), material(rough=.3, f0=.05, floor=1)],
                     (0, -9.4, 4.2), (0, 0, -.94), .325, [lamp((-5, -7, 9), 1.1, 2.7, (1, .94, .86)), lamp((8, -3, 4), 1.6, .8, (.65, .78, 1))],
                     sky=("#0d1119", "#6f83a6"), back=("#1c3350", "#050a12"), fade=(2.6, 8), spp=48), 1.6)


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


VIEW = np.ones(3) / math.sqrt(3)              # towards the viewer: the diagonal of the cube, so p and p + t (1, 1, 1) are seen at one place


def tribar(L=5):
    """Three bars at right angles, open: the last cube, at (L, L, L), is seen exactly on the first one. What would hide the first bar
    is cut away from that cube and from the third bar, along the line of sight."""
    end = lambda s: ((s[0], s[1], s[2]), L * (s[0] + s[1] + s[2]))
    a, b = (L, L, L), (L + 1, L + 1, L + 1)
    return [box((0, 0, 0), (L + 1, 1, 1)), box((L, 1, 0), (L + 1, L + 1, 1)), box((L, L, 1), (L + 1, L + 1, L), ((1, -1, 0), 0)), box((L, L, 1), (L + 1, L + 1, L), ((-1, 1, 0), 0), ((0, -1, 1), -1)),
            box(a, b, end((1, 0, -1)), end((0, 1, -1))), box(a, b, end((1, -1, 0)), end((0, -1, 1)))]       # y or z the largest coordinate in the cube


@picture("triangle-de-penrose")
def penrose_triangle():
    L = 5
    right = np.cross(-VIEW, (0, 0, 1)); right /= np.linalg.norm(right); up = np.cross(right, -VIEW)
    parts = tribar(L); pts = np.concatenate([f for q in parts for f in q])
    x, y = pts @ right, pts @ up; o = right * (x.max() + x.min()) / 2 + up * (y.max() + y.min()) / 2
    o = o + VIEW * ((pts @ VIEW).max() + (pts @ VIEW).min()) / 2
    S = [solid([f - o for f in q], c) for q, c in zip(parts, ("#e2723a", "#efe3c8", "#3f86c6", "#3f86c6", "#e2723a", "#e2723a"))]
    # the mirror holds the vertical of the picture: its image is the solid turned about that vertical
    psi = math.radians(58); m = math.cos(psi) * VIEW - math.sin(psi) * right
    dist = .25 - ((pts - o) @ m).min(); along = np.cross(up, m)
    at = lambda sx, sy: (lambda k: -dist * m + along * k + up * sy)((sx - (-dist * m) @ right) / (along @ right))
    image = (pts - o) @ right - 2 * ((pts - o) @ m + dist) * (m @ right)                  # where the reflection falls, across
    x0, x1, y1 = image.min() - .55, image.max() + .55, (y.max() - y.min()) / 2 + .75
    c = [at(x0, -y1), at(x1, -y1), at(x1, y1), at(x0, y1)]
    S.append(quad(*c, "#ccd8e8", 1))
    S.append(rods(np.array(c), np.roll(c, -1, 0), .1, "#d8ad5c", 0))
    left = (x.min() - x.max()) / 2 - .55; look = right * (left + x1 + .35) / 2; field = x1 + .35 - left
    print(f"    object {x.max() - x.min():.2f} wide, reflection from {image.min():.2f} to {image.max():.2f}, field {field:.2f} x {2 * y1:.2f}")
    # far lamps, one of them behind the eye: no shadow is seen on the solid and each face keeps one tone, or the join would show
    return tone(shot(1200, 660, np.vstack(S), [material(rough=.38, f0=.05), material(mirror=1)], look + VIEW * 60, look, field,
                     [lamp(right * -2600 + up * 4000 + VIEW * 3000, 500, 2.5, (1, .95, .88)), lamp(VIEW * 6000, 12, 1.4, (.92, .96, 1))],
                     ortho=True, sky=("#161b28", "#5a6888"), back=("#2b4069", "#0a1020"), halo=(.3, .5, .9), spp=48), 1.65)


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
    p, h, N = stairs(); base = -3.4; S = []
    for k in range(N):
        x, y = p[k]; z = k * h
        S.append(solid(box((x, y, base), (x + 1, y + 1, z - .07)), "#c9744a"))
        S.append(solid(box((x, y, z - .07), (x + 1, y + 1, z)), "#f6ead0"))
        if k in (0, 2, 5, 7, 9, 11):                                                     # pawns, all going up
            o = np.array([x + .5, y + .5, z]); c = "#1f5fa8"
            S += [rods(o + [0, 0, .13], o + [0, 0, .15], .15, c, 1), rods(o + [0, 0, .2], o + [0, 0, .42], .09, c, 1), rods(o + [0, 0, .62], o + [0, 0, .62], .145, c, 1)]
    S.append(quad([-90, -90, base], [90, -90, base], [90, 90, base], [-90, 90, base], "#22335a", 2))
    look = np.array([3.42, 2.08, .42]); right = np.cross(-VIEW, (0, 0, 1)); right /= np.linalg.norm(right); up = np.cross(right, -VIEW)
    return tone(shot(1080, 800, np.vstack(S), [material(rough=.5), material(rough=.25, f0=.05), material(rough=.6, floor=1)], look + VIEW * 60, look, 8.3,
                     [lamp(np.array([30, 9, 38]), 3, 2.5, (1, .94, .85)), lamp(np.array([4, 50, 20]), 9, .55, (.7, .82, 1))],
                     ortho=True, sky=("#11151f", "#7f93b8"), back=("#22335a", "#0a0f1e"), fade=(5, 14), spp=48), 1.6)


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
        c = "#e2843c" if a == 0 else "#f3e2bd" if l[0] > 0 else "#d9652f"
        if i == cut[0]:                                                                   # the front bar is sawn along the line of sight of the back bar
            S += [solid(box(l, u, (cut[4], cut[2])), c), solid(box(l, u, (-cut[4], -cut[3])), c)]
        else:
            S.append(solid(box(l, u), c))
    for k in range(8):
        m = np.array([(1 if k >> i & 1 else -1) * .425 for i in range(3)])
        S.append(solid(box(m - .075, m + .075), "#f3e2bd" if m[0] > 0 else "#d9652f"))
    z = -.5
    S.append(quad([-9, -9, z], [9, -9, z], [9, 9, z], [-9, 9, z], "#1d4d55", 1))
    look = np.array([-.10, .06, -.09])
    return tone(shot(1080, 1000, np.vstack(S), [material(rough=.42, f0=.05), material(rough=.45, floor=1)], look + CUBE_VIEW * 20, look, 1.95,
                     [lamp(np.array([5., -7., 9.]), .28, 2.7, (1, .95, .87)), lamp(np.array([6, 7, 3]), 2, .5, (.7, .82, 1))],
                     ortho=True, sky=("#11151f", "#8094b8"), back=("#1d4d55", "#06100f"), fade=(.9, 3.0), spp=48), 1.6)


@check("cube-impossible")
def check_cube():
    c = crossed()
    yield "crossings between the front face and the back face, minus 2", len(c) - 2, 0
    yield "width of the gap seen minus width of the back bar", (c[0][3] - c[0][2]) - .15 * np.abs(np.delete(c[0][4], cube_bars()[c[0][1]][0])).sum(), 1e-9


# ---------------------------------------------------------------- a collision, simulated
FIELD, YOKE = 4.0, -1.9                       # tesla: inside the coil (radius 3 m), and in the iron outside
R_TRACK, R_ECAL, R_HCAL, R_COIL, Z_TRACK = 1.20, 1.30, 1.80, 3.0, 2.8     # metres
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


def path(part, stop=9., step=.006):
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
        B = FIELD if r < R_COIL else YOKE
        f -= .5 * .299792 * q * B / pt * step                                             # a positive charge turns clockwise, field towards the viewer
        x += math.cos(f) * step; y += math.sin(f) * step; z += slope * step
        f -= .5 * .299792 * q * B / pt * step
        if q and r < R_TRACK:
            pt = pt - LOSS * step
            if pt < .04:
                break
        out.append((x, y, z))
    return np.array(out)


def towers(parts):
    """Energy received by the cells of the two calorimeters, 72 sectors x cells of 0.087 in pseudorapidity: {(which, eta, phi): GeV}."""
    e = {}
    for p in parts:
        if p[0] == 3:
            continue
        t = path(p, step=.02) if p[1] else None
        if t is not None and (math.hypot(*t[-1][:2]) < R_TRACK - .03):
            continue                                                                      # the curlers never reach the calorimeters
        d = np.array(p[2:5]); f = math.atan2(d[1], d[0]); r = R_ECAL
        if t is not None:
            s = t[-1] - t[-2]; f = math.atan2(*(t[-1] + s / np.hypot(*s[:2]) * .1)[1::-1])
        eta = math.asinh(d[2] / math.hypot(d[0], d[1]))
        if abs(eta) > 1.4:
            continue
        E = float(np.linalg.norm(d)); key = (int(math.floor(eta / .087)), int(math.floor(f / (2 * np.pi) * 72)))
        share = {0: (.3, .7), 1: (1, 0), 2: (.2, .8)}[p[0]]
        for w in (0, 1):
            if share[w]:
                e[(w, *key)] = e.get((w, *key), 0) + share[w] * E
    return e


def lights(w, h, k, curves):
    """Curves drawn by added light on a w x h picture, k times finer: (points in pixels, linear colour, weight)."""
    m = np.zeros((h * k, w * k, 3), np.float32)
    for p, c, g in curves:
        d = np.hypot(*np.diff(p, axis=0).T) * k; n = np.maximum(1, np.ceil(d / .6)).astype(int); i = np.repeat(np.arange(len(d)), n)
        t = (np.arange(len(i)) - np.repeat(np.cumsum(n) - n, n) + .5) / n[i]
        x = (p[i] + (p[i + 1] - p[i]) * t[:, None]) * k
        g = np.broadcast_to(g, (len(p),))[i] * d[i] / n[i]
        call("splat", ("l", len(x)), np.ascontiguousarray(x, np.float32), (g[:, None] * np.asarray(c)).astype(np.float32), w * k, h * k, m)
    return m


def halo(m, k, core, glow):
    """Lines given the width core (standard deviation, pixels of the final picture), with a wide and weak halo."""
    a = shrink(np.stack([ndimage.gaussian_filter(m[..., c], core * k) for c in range(3)], -1), k)
    for s, g in glow:
        a = a + g * np.stack([ndimage.gaussian_filter(a[..., c], s) for c in range(3)], -1)
    return a


GOLD, VIOLET, WHITE, SKY, EMBER = (linear(c) for c in ("#ffc24a", "#8a5cff", "#e8fbff", "#4fc3ff", "#ff6a2a"))


@picture("collision-de-protons")
def collision():
    """Transverse view: the beams are perpendicular to the picture."""
    w, h, k, R = 1080, 1080, 2, 2.4
    parts, _ = event(); at = lambda p: np.stack([w / 2 + p[:, 0] / R * w / 2, h / 2 - p[:, 1] / R * w / 2], -1)
    C, ring = [], np.exp(1j * np.linspace(0, 2 * np.pi, 1500))
    for r in (.08, .28, .48, .68, .88, 1.08):
        C.append((at(np.stack([ring.real, ring.imag], -1) * r), linear("#2f5aa8"), .10))
    for r, g in ((R_TRACK, .3), (R_ECAL, .35), (R_HCAL, .28)):
        C.append((at(np.stack([ring.real, ring.imag], -1) * r), linear("#4a7fd0"), g))
    for p in parts:
        if p[0] == 0:
            pt = math.hypot(p[2], p[3]); t = min(1, max(0, math.log(pt / .25) / math.log(24)))
            c = np.exp((1 - t) * np.log(VIOLET + .01) + t * np.log(GOLD + .01))
            C.append((at(path(p)), c, .55 + 1.5 * t))
    m = lights(w, h, k, C)
    img = 2.2 * halo(m, k, .62, ((4, .5), (18, .4)))
    mu = lights(w, h, k, [(at(path(p, stop=4.)), WHITE, 1.) for p in parts if p[0] == 3])
    img += 4.5 * halo(mu, k, 1.25, ((3.5, .5), (12, .35))) * linear("#d5f5ff")
    e = {}
    for (which, eta, f), E in towers(parts).items():
        e[(which, f)] = e.get((which, f), 0) + E
    y, x = np.meshgrid((np.arange(h * k) + .5) / k, (np.arange(w * k) + .5) / k, indexing="ij")
    x, y = (x - w / 2) / (w / 2) * R, (h / 2 - y) / (w / 2) * R
    r, a = np.hypot(x, y), np.arctan2(y, x) / (2 * np.pi) * 72
    s = np.floor(a).astype(int); inside = np.abs(a - s - .5) < .43
    for which, r0, room, c in ((0, R_ECAL, .45, SKY), (1, R_HCAL, .85, EMBER)):
        L = np.zeros(72); E = np.array([e.get((which, f), 0) for f in range(-36, 36)])
        L[:] = room * np.log1p(E / 1.5) / math.log1p(150 / 1.5)
        l = L[np.clip(s + 36, 0, 71)]; on = inside & (r > r0 + .015) & (r < r0 + .015 + l)
        img += shrink((on * (.35 + .65 * (r - r0) / (l + 1e-6))).astype(np.float32), k)[..., None] * c * 1.1
    yy, xx = (np.mgrid[:h, :w] + .5) / h - .5
    img += linear("#0b1836") * np.exp(-(xx ** 2 + yy ** 2) * 5)[..., None] + linear("#04060d")
    return tone(img, 1.25)


@picture("collision-vue-de-biais")
def collision_oblique():
    """The same collision in perspective: towers path traced, tracks added as light."""
    w, h, k = 1200, 800, 2
    parts, _ = event(); eye, look, up = np.array([3.6, 2.5, 5.0]), np.array([.12, -.12, .1]), np.array([0, 1., 0]); field = .92
    front = look - eye; front /= np.linalg.norm(front); right = np.cross(front, up); right /= np.linalg.norm(right); top = np.cross(right, front)

    def at(p):
        d = p - eye; z = np.maximum(d @ front, .3)
        return np.stack([w / 2 + d @ right / z / field * w, h / 2 - d @ top / z / field * w], -1)
    C, a = [], np.linspace(0, 2 * np.pi, 700)
    for z in np.linspace(-2.8, 2.8, 9):
        C.append((at(np.stack([R_TRACK * np.cos(a), R_TRACK * np.sin(a), 0 * a + z], -1)), linear("#3a6cc0"), .30))
    for f in np.arange(24) * np.pi / 12:
        C.append((at(np.stack([R_TRACK * np.cos(f) + 0 * a, R_TRACK * np.sin(f) + 0 * a, np.linspace(-2.8, 2.8, 700)], -1)), linear("#3a6cc0"), .16))
    C.append((at(np.stack([0 * a, 0 * a, np.linspace(-9, 3.6, 700)], -1)), linear("#9fc8ff"), .7))
    for p in parts:
        if p[0] == 0:
            pt = math.hypot(p[2], p[3]); t = min(1, max(0, math.log(pt / .25) / math.log(24)))
            c = np.exp((1 - t) * np.log(VIOLET + .01) + t * np.log(GOLD + .01))
            C.append((at(path(p)), c, .55 + 1.5 * t))
    img = 2.2 * halo(lights(w, h, k, C), k, .62, ((4, .5), (18, .4)))
    mu = lights(w, h, k, [(at(path(p, stop=7.)), WHITE, 1.) for p in parts if p[0] == 3])
    img += 4.5 * halo(mu, k, 1.4, ((3.5, .5), (12, .35))) * linear("#d5f5ff")
    S = []
    for (which, eta, f), E in towers(parts).items():
        r0, room, c = ((R_ECAL, .45, "#3fb4f5"), (R_HCAL, 1.05, "#ff7a35"))[which]; L = room * math.log1p(E / 1.5) / math.log1p(150 / 1.5)
        if E < 2.5:
            continue
        c8 = np.array([[r * math.cos(q), r * math.sin(q), r * math.sinh(e)] for r in (r0, r0 + L) for q in ((f + .08) / 72 * 2 * np.pi, (f + .92) / 72 * 2 * np.pi)
                       for e in ((eta + .06) * .087, (eta + .94) * .087)])
        S.append(solid([c8[list(i)] for i in ((0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5))], c))
    solids = shot(w, h, np.vstack(S), [material(rough=.4, opacity=.55)], eye, look, field, [lamp((-6, 9, 9), 1, 2.6), lamp((9, 3, 2), 2, .8, (.7, .8, 1))], up=up,
                sky=("#101a30", "#5a76a8"), back=("#0b1836", "#03050b"), halo=(.5, .52, .85), spp=48)
    return tone(img + (solids.repeat(2, 0).repeat(2, 1) if FAST else solids), 1.25)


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
    x, y = pts @ R[0], pts @ R[1]; k = 2; W, H = w * k, h * k
    s = min(W / np.ptp(x), H / np.ptp(y)) * fill
    m = np.array([*(s * R[0]), W / 2 - s * (x.max() + x.min()) / 2, *(-s * R[1]), H / 2 + s * (y.max() + y.min()) / 2])
    if FAST:
        n //= 5
    hist = np.zeros((H, W, 2), np.float32)
    call("light", kind, p, q, float(dt), ("l", 20000), ("l", n), m, W, H, hist)
    d = shrink(hist, k); d = np.stack([ndimage.gaussian_filter(d[..., c], blur) for c in (0, 1)], -1)
    a = d[..., 0]; v = d[..., 1] / (a + 1e-9); ok = a > np.percentile(a[a > 0], 5)
    lo, hi = np.percentile(v[ok], [4, 96]); u = np.clip((v - lo) / (hi - lo), 0, 1)[..., None]
    a = a / np.percentile(a[a > 0], 99.7); t = np.clip(np.log1p(gain * a) / math.log1p(gain), 0, 1) ** power
    return srgb((1 - u) * ramp(t, palettes[0]) + u * ramp(t, palettes[1]))


COLD, WARM = ["#060814", "#1c2c78", "#3f7fd6", "#a8dcf5", "#ffffff"], ["#060814", "#5c1550", "#d8483a", "#ffb04a", "#fffbe6"]


@picture("attracteur-de-thomas")
def thomas():
    return attractor("attracteur-de-thomas", 1080, 1080, (135, 35.26), (WARM, COLD), gain=160.)


@picture("attracteur-de-halvorsen")
def halvorsen():
    return attractor("attracteur-de-halvorsen", 1080, 1000, (135, 35.26), (COLD, WARM))


@picture("attracteur-d-aizawa")
def aizawa():
    return attractor("attracteur-d-aizawa", 1080, 1000, (30, 18), (COLD, WARM))


JONG = (1.4, -2.3, 2.4, -2.1)


@picture("attracteur-de-de-jong")
def dejong():
    w, h, k = 1080, 1080, 2; p = np.array(JONG, float); W = w * k
    hist = np.zeros((W, W, 2), np.float32); s = 4.12 / W
    call("dejong", p, ("l", 40_000_000 if FAST else 250_000_000), W, W, -2.06, 2.06, s, hist)
    d = shrink(hist, k); a = d[..., 0]; u = np.clip((d[..., 1] / (a + 1e-9) - .6) / 2.4, 0, 1)[..., None]
    a = a / np.percentile(a[a > 0], 99.6); t = np.clip(np.log1p(30 * a) / math.log1p(30), 0, 1)
    return srgb((1 - u) * ramp(t, COLD) + u * ramp(t, WARM))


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
def studio(light, dark):
    return dict(sky=("#0f1219", "#8496b6"), back=(light, dark))


@picture("paraboloide-hyperbolique")
def saddle():
    """z = x y on the square |x|, |y| <= 1: two families of threads stretched between the sides of a skew quadrilateral."""
    n = 31; u = np.linspace(-1, 1, n); one = np.ones(n); hgt = .95
    S = [rods(np.stack([u, -one, -hgt * u], -1), np.stack([u, one, hgt * u], -1), .0085, "#ffc55c", 0, cut=14),
         rods(np.stack([-one, u, -hgt * u], -1), np.stack([one, u, hgt * u], -1), .0085, "#3f93e6", 0, cut=14)]
    c = np.array([[-1, -1, hgt], [1, -1, -hgt], [1, 1, hgt], [-1, 1, -hgt]])
    S += [rods(c, np.roll(c, -1, 0), .035, "#f4ead2", 1), rods(c, c, .07, "#f4ead2", 1)]
    z = -hgt - .07
    S.append(quad([-30, -30, z], [30, -30, z], [30, 30, z], [-30, 30, z], "#17464a", 2))
    return tone(shot(1200, 900, np.vstack(S), [material(rough=.3, f0=.06), material(rough=.25, f0=.05), material(rough=.3, f0=.05, floor=1)],
                     (.9, -6.6, 3.3), (-.05, 0, -.10), .55, [lamp((-5, -4, 8), .5, 3.0, (1, .94, .86)), lamp((7, -3, 4), 1.4, .9, (.65, .78, 1))],
                     fade=(2.2, 7.5), spp=48, **studio("#17464a", "#050d10")), 1.65)


@picture("conoide-de-plucker")
def conoid():
    """z = sin 2t: a horizontal thread turns about the axis while it goes up and down twice a turn."""
    n = 120; t = np.arange(n) * np.pi / n; h = .62
    d = np.stack([np.cos(t), np.sin(t), 0 * t], -1); z = np.stack([0 * t, 0 * t, h * np.sin(2 * t)], -1)
    c = ramp(.5 + .5 * np.sin(2 * t), ["#1d3f92", "#3f8fd8", "#ffc862", "#fff0c4"])
    S = [rods(z - d, z + d, .0085, c, 0, cut=20)]
    f = np.linspace(0, 2 * np.pi, 721); e = np.stack([np.cos(f), np.sin(f), h * np.sin(2 * f)], -1)
    S += [rods(e[:-1], e[1:], .022, "#f6ecd6", 1), rods([0, 0, -h - .28], [0, 0, h + .28], .016, "#f6ecd6", 1)]
    g = -h - .28
    S.append(quad([-30, -30, g], [30, -30, g], [30, 30, g], [-30, 30, g], "#41203f", 2))
    return tone(shot(1200, 900, np.vstack(S), [material(rough=.3, f0=.06), material(rough=.25, metal=1), material(rough=.3, f0=.05, floor=1)],
                     (-1.2, -6.4, 3.4), (0, 0, .02), .385, [lamp((-5, -4, 8), .5, 3.0, (1, .94, .86)), lamp((7, -3, 4), 1.4, .9, (.65, .78, 1))],
                     fade=(1.8, 7), spp=48, **studio("#41203f", "#0c060e")), 1.65)


@picture("tangentes-d-une-helice")
def developable():
    """The tangents of a circular helix, one side only, all cut at the same length."""
    n = 200; turns = 2.1; t = (np.arange(n) / (n - 1) - .5) * 2 * np.pi * turns; r, p, l = .55, .165, 1.75
    a = np.stack([r * np.cos(t), r * np.sin(t), p * t], -1); d = np.stack([-r * np.sin(t), r * np.cos(t), p + 0 * t], -1); d /= np.linalg.norm(d, axis=1)[:, None]
    c = ramp(np.arange(n) / (n - 1), ["#1f4fa8", "#4fa6e6", "#ffd98c", "#ff9a3c"])
    S = [rods(a, a + l * d, .0085, "#fff0cc", 0, c, cut=14)]
    f = np.linspace(t[0], t[-1], 900); e = np.stack([r * np.cos(f), r * np.sin(f), p * f], -1); S.append(rods(e[:-1], e[1:], .03, "#ffe2a0", 1))
    q = np.stack([-r * np.sin(f), r * np.cos(f), p + 0 * f], -1); q = e + l * q / np.linalg.norm(q, axis=1)[:, None]; S.append(rods(q[:-1], q[1:], .014, "#f4ead2", 1))
    z = min(e[:, 2].min(), q[:, 2].min()) - .06
    S.append(quad([-30, -30, z], [30, -30, z], [30, 30, z], [-30, 30, z], "#1f3157", 2))
    return tone(shot(1080, 1000, np.vstack(S), [material(rough=.3, f0=.06), material(rough=.25, metal=1), material(rough=.3, f0=.05, floor=1)],
                     (0, -8.2, 5.2), (0, 0, .3), .50, [lamp((-5, -4, 8), .5, 3.0, (1, .94, .86)), lamp((7, -3, 4), 1.4, .9, (.65, .78, 1))],
                     fade=(2.6, 8), spp=48, **studio("#1f3157", "#060912")), 1.65)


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
    sad = lambda x, y: np.array([x, y, .95 * x * y])
    yield "curvature of the tangent surface", max(abs(curvature(helix, t, s)) for t in (0, 1, 2) for s in (.5, 1, 2)), 1e-5
    yield "curvature of the saddle not negative", float(max(curvature(sad, x, y) for x in (-.5, 0, .7) for y in (-.3, 0, .9)) >= 0), 0
    yield "curvature of the conoid not negative", float(max(curvature(cone, t, s) for t in (0, .3, 1) for s in (.3, .7, 1)) >= 0), 0


@picture("limacons-de-pascal")
def limacons():
    """r = b + cos t, one curve for each height, from b = 0 at the top to b = 2.4 on the ground; the cardioid is b = 1."""
    S, t = [], np.linspace(0, 2 * np.pi, 361)
    for b in np.linspace(0, 2.4, 25):
        r = b + np.cos(t); p = np.stack([r * np.cos(t), r * np.sin(t), 0 * t + 1.35 * (2.4 - b)], -1); gold = abs(b - 1) < 1e-9
        c = "#ffcf5a" if gold else ramp(np.array([.95 - .75 * b / 2.4])[0], ["#3457c8", "#56a0e4", "#a6dcf0", "#ffffff"])
        S.append(rods(p[:-1], p[1:], .055 if gold else .024, c, 0))
    z = -.03
    S.append(quad([-60, -60, z], [60, -60, z], [60, 60, z], [-60, 60, z], "#15233f", 2))
    return tone(shot(1080, 960, np.vstack(S), [material(rough=.3, f0=.06), material(rough=.22, metal=1), material(rough=.3, f0=.05, floor=1)],
                     (-6.5, -11.5, 11.0), (.35, 0, .95), .385, [lamp((-9, -8, 16), 1, 3.0, (1, .94, .86)), lamp((14, -6, 8), 2.8, .9, (.65, .78, 1))],
                     fade=(5, 16), spp=48, **studio("#15233f", "#04060c")), 1.65)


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
    out.mkdir(parents=True, exist_ok=True)
    for name in a or PICTURES:
        t = time.time(); save(name, PICTURES[name](), out=out); print(f"    {time.time() - t:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
