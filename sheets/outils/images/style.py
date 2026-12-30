"""The common look of the pictures of the day: light on pure black.

The house style, 30 December 2026: a pure black ground up to the corners; no shiny plastic; never blue with yellow or orange; one
continuous gradient. Models: light behind a slit, twin photons, a Brownian path coloured by time.

  glow(t, name)            a value in [0, 1] to linear light, by a gradient that starts at pure black (PALETTES)
  signed(t, name)          a value in [-1, 1]: black at zero, two gradients of equal lightness (SIGNED)
  camera(eye, look, field) a point of view; .see(p) gives pixels and depth
  Canvas(w, h, k)          light that adds up: .veil(points, colour) for a surface seen as a luminous film, brighter where it is
                           seen edge on; .threads(points, colour, width) for curves; .picture() for the sRGB result
  bloom(light, ...)        a soft halo, as in an eye or a lens
  finish(rgb)              the darkest values brought to exactly 0
  save(name, rgb, ...)     the WebP, refused when its ground is not black
  large(name, draw)        the same picture on twice the points each way, in Images/grand/
  python3 -B outils/images/style.py [id ...]    the ground of the pictures written: one line for each fault

The C text KERNELS is compiled once into a temporary folder. Two threads at most: a small computer runs hot."""
# SPDX-License-Identifier: Apache-2.0
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
import ctypes, io, math, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage

OUT = Path(__file__).resolve().parent.parent.parent / "Images"
PALETTES = {   # lightness always rises; every one starts at #000000
    "feu": "#000000 #160b39 #420a68 #6a176e #932667 #bc3754 #dd513a #f37819 #fca50a #f6d746 #fcffa4",
    "aube": "#000000 #140e36 #3b0f70 #641a80 #8c2981 #b73779 #de4968 #f7705c #fe9f6d #fecf92 #fcfdbf",
    "glace": "#000000 #05122b #0b2a55 #124a82 #2170a8 #4497c4 #7bbcd8 #b8deea #f4fcff",
    "lagon": "#000000 #031d1c #063b38 #0a5e55 #178372 #42a88e #82ccae #c1ead2 #f4fff7",
    "orchidee": "#000000 #180a30 #3a1262 #6a1c86 #9c2f93 #cb4d97 #ea7ba0 #f9b3bd #fff1ef",
    "cuivre": "#000000 #1c0906 #43150c #772713 #ab451f #d47442 #eca67a #f8d5b8 #fff6ec",
    "aurore": "#000000 #0b1140 #2a1a74 #5b2496 #93339d #c44d94 #e87686 #f9a98a #fee9d2",
    "perle": "#000000 #17161b #35333b #58555e #7f7b83 #a7a3a8 #cfcbcd #f7f5f3",
}
SIGNED = {   # negative, positive: same lightness on both sides, black between them; rose against green is not here on purpose, a colour-blind eye merges them
    "rose-lilas": ("#000000 #101a4a #24347f #4a56b4 #7f86d8 #b9bdf0 #f0f1ff", "#000000 #3a0c24 #741a45 #b03064 #dd6186 #f5a5b4 #fff0f0"),
}
# Pictures whose subject reaches a corner: only their darkest part has to be black. tests/check-pictures.cjs reads these two lists.
FULL = """
    anneaux-fabry-perot-sodium application-standard arbre-du-hasard arc-en-ciel automate-regle-30 carreaux-de-truchet cellules-de-voronoi chevrons-de-rabi
    choc-optique coupleur-de-guides cristal-photonique deux-galaxies-se-croisent lignes-de-champ-electrique chambre-a-bulles
    diffraction-dans-le-temps diffraction-discrete diffraction-quasicristal double-prisme-tunnel eventail-de-landau-zener fente-de-fresnel-a-fraunhofer
    figure-conoscopique-aragonite figure-conoscopique-calcite foule-qui-se-synchronise fronce-de-pearcey laser-injecte-regimes
    modele-d-ising motifs-de-turing navire-en-feu nuages-qui-s-enroulent toile-cosmique peigne-de-kerr pendule-double racines-de-polynomes sillage-de-kelvin
    solitons-de-korteweg spirales-de-ginzburg-landau turbulence-a-deux-dimensions zeta-de-riemann
""".split()
# Pictures that light covers from edge to edge, with the colours of the experiment itself: no ground at all.
COVER = """
    anneaux-de-newton-lumiere-blanche caustiques-piscine film-de-savon tache-de-poisson tapis-de-talbot teintes-de-newton
    trous-d-young-lumiere-blanche
""".split()
KERNELS = r"""
#include <math.h>
/* A luminous film: each triangle adds its light to the pixels whose centre it covers. A row is filled from the ceiling of one edge to the
   ceiling of the other, and an edge is always followed downwards, so two neighbours never share nor miss a pixel. */
static double cross_(const float *a, const float *b, double y) { return a[0] + (y - a[1]) * ((double)b[0] - a[0]) / ((double)b[1] - a[1]); }
void film(long n, const int *t, const float *q, const float *c, int w, int h, float *im) {
#pragma omp parallel for schedule(static) num_threads(2)
    for (int half = 0; half < 2; half++) for (long k = 0; k < n; k++) {
        int v[3] = {t[3 * k], t[3 * k + 1], t[3 * k + 2]};
        for (int i = 0; i < 2; i++) for (int j = 0; j < 2 - i; j++) if (q[2 * v[j] + 1] > q[2 * v[j + 1] + 1] || (q[2 * v[j] + 1] == q[2 * v[j + 1] + 1] && v[j] > v[j + 1])) { int s = v[j]; v[j] = v[j + 1]; v[j + 1] = s; }
        const float *a = q + 2 * v[0], *b = q + 2 * v[1], *d = q + 2 * v[2];
        if (!(d[1] - a[1] > 0) || !(a[0] == a[0]) || !(b[0] == b[0]) || !(d[0] == d[0])) continue;
        double area = ((double)b[0] - a[0]) * ((double)d[1] - a[1]) - ((double)d[0] - a[0]) * ((double)b[1] - a[1]); if (fabs(area) < 1e-12) continue;
        int j0 = (int)fmax(half ? h / 2 : 0, ceil(a[1] - .5)), j1 = (int)fmin(half ? h : h / 2, ceil(d[1] - .5));
        for (int j = j0; j < j1; j++) {
            double y = j + .5, x0 = cross_(a, d, y), x1 = y < b[1] ? cross_(a, b, y) : cross_(b, d, y); if (x0 > x1) { double s = x0; x0 = x1; x1 = s; }
            int i0 = (int)fmax(0, ceil(x0 - .5)), i1 = (int)fmin(w, ceil(x1 - .5)); float *p = im + 3 * ((long)j * w + i0);
            for (int i = i0; i < i1; i++, p += 3) {
                double x = i + .5, u = ((x - a[0]) * ((double)d[1] - a[1]) - ((double)d[0] - a[0]) * (y - a[1])) / area, s = (((double)b[0] - a[0]) * (y - a[1]) - (x - a[0]) * ((double)b[1] - a[1])) / area, r = 1 - u - s;
                for (int m = 0; m < 3; m++) p[m] += r * c[3 * v[0] + m] + u * c[3 * v[1] + m] + s * c[3 * v[2] + m];
            }
        }
    }
}
/* Curves: a round line of light, colour and half width at both ends; joints count once */
void lines(long n, const float *a, const float *b, const float *ca, const float *cb, const float *ra, const float *rb, int w, int h, float *im) {
#pragma omp parallel for schedule(static) num_threads(2)
    for (int half = 0; half < 2; half++) for (long k = 0; k < n; k++) {
        double ax = a[2 * k], ay = a[2 * k + 1], bx = b[2 * k], by = b[2 * k + 1], dx = bx - ax, dy = by - ay, l = sqrt(dx * dx + dy * dy); if (!(l > 1e-9) || l > 1e5) continue;
        dx /= l; dy /= l; double m = fmax(ra[k], rb[k]) * 2.6 + 1;
        int j0 = (int)fmax(half ? h / 2 : 0, floor(fmin(ay, by) - m)), j1 = (int)fmin(half ? h : h / 2, ceil(fmax(ay, by) + m)), i0 = (int)fmax(0, floor(fmin(ax, bx) - m)), i1 = (int)fmin(w, ceil(fmax(ax, bx) + m));
        for (int j = j0; j < j1; j++) for (int i = i0; i < i1; i++) {
            double px = i + .5 - ax, py = j + .5 - ay, u = px * dx + py * dy, v = px * dy - py * dx, e = fmin(1, fmax(0, u + .5)) * fmin(1, fmax(0, l - u + .5)); if (e <= 0) continue;
            double s = fmin(1, fmax(0, u / l)), r = fmax(.35, ra[k] + s * (rb[k] - ra[k])), g = e * exp(-v * v / (r * r)) * fmin(1, (ra[k] + s * (rb[k] - ra[k])) / .35);
            float *p = im + 3 * ((long)j * w + i); for (int c = 0; c < 3; c++) p[c] += g * (ca[3 * k + c] + s * (cb[3 * k + c] - ca[3 * k + c]));
        }
    }
}
"""
_LIB = None
SCALE = 1   # 2: the same picture on twice the points each way, for the full screen (large)


def lib():
    global _LIB
    if _LIB is None:
        with tempfile.TemporaryDirectory(prefix="mordicus-style-") as d:
            (Path(d) / "k.c").write_text(KERNELS)
            subprocess.run(["cc", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", "-o", f"{d}/k.so", f"{d}/k.c", "-lm"], check=True)
            _LIB = ctypes.CDLL(f"{d}/k.so")
    return _LIB


def f32(a):
    return np.ascontiguousarray(a, np.float32)


def at(a):
    return a.ctypes.data_as(ctypes.c_void_p)


def linear(c):
    """sRGB, '#rrggbb' or floats, to linear light."""
    if isinstance(c, str):
        c = [int(c[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    c = np.asarray(c, np.float64)
    return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)


def srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= .0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - .055)


def shade(t, name="feu"):
    """[0, 1] to sRGB floats, straight between the stops."""
    s = np.array([[int(c[i:i + 2], 16) / 255 for i in (1, 3, 5)] for c in PALETTES.get(name, name).split()], np.float32)
    x = np.clip(np.nan_to_num(np.asarray(t, np.float32)), 0, 1) * (len(s) - 1)
    i = np.minimum(x.astype(np.int32), len(s) - 2); f = (x - i)[..., None]
    return s[i] * (1 - f) + s[i + 1] * f


def glow(t, name="feu"):
    return linear(shade(t, name))


def signed(t, name="rose-lilas"):
    """[-1, 1] to sRGB floats: black at zero."""
    t = np.asarray(t, np.float32); low, high = SIGNED[name]
    return np.where((t < 0)[..., None], shade(-t, low), shade(t, high))


class camera:
    """A point of view. field: width of view in degrees, 0 for a parallel view of width `wide`."""
    def __init__(self, eye, look=(0, 0, 0), field=35, w=1080, h=1080, up=(0, 0, 1), wide=None, shift=(0, 0)):
        eye, look, up = (np.asarray(a, float) for a in (eye, look, up)); w, h = w * SCALE, h * SCALE
        self.f = look - eye; self.d = np.linalg.norm(self.f); self.f /= self.d
        self.r = np.cross(self.f, up); self.r /= np.linalg.norm(self.r); self.u = np.cross(self.r, self.f)
        self.eye, self.w, self.h, self.wide, self.shift = eye, w, h, wide, shift
        self.s = w / 2 / (wide / 2 if wide else math.tan(math.radians(field / 2)))

    def see(self, p):
        """Points to pixels (x, y), and their depth along the line of sight."""
        q = np.asarray(p, float) - self.eye; z = q @ self.f; k = self.s / (1 if self.wide else np.maximum(z, 1e-6))
        return np.stack([self.w * (.5 + self.shift[0]) + q @ self.r * k, self.h * (.5 + self.shift[1]) - q @ self.u * k], -1), z

    def rays(self, p):
        """Unit vectors from the points to the eye."""
        v = np.broadcast_to(-self.f, np.shape(p)) if self.wide else self.eye - np.asarray(p, float)
        return v / np.linalg.norm(v, axis=-1, keepdims=True)


def fade(z, near, far, least=.25):
    """1 for the nearest points, `least` for the farthest: the eye reads the depth."""
    t = np.clip((np.asarray(z) - near) / (far - near + 1e-9), 0, 1)
    return 1 - (1 - least) * t * t * (3 - 2 * t)


class Canvas:
    """Light added up on w x h pixels, computed k times finer. Colours are linear light (glow)."""
    def __init__(self, cam, k=2):
        self.cam, self.k = cam, k
        self.light = np.zeros((cam.h * k, cam.w * k, 3), np.float32)

    def film(self, points, normals, colour, triangles, gain=.25, edge=5., power=1.):
        """A luminous film. The light grows as 1 / cos of the angle of sight, the thickness crossed, up to `edge` times."""
        p = np.asarray(points, float).reshape(-1, 3); n = np.asarray(normals, float).reshape(-1, 3)
        q, _ = self.cam.see(p); c = np.abs(np.sum(n * self.cam.rays(p), -1))
        a = gain * np.minimum(1 / np.maximum(c, 1e-6), edge) ** power
        col = f32(np.broadcast_to(colour, np.shape(points)).reshape(-1, 3) * a[:, None])
        q, t = f32(q * self.k), np.ascontiguousarray(triangles, np.int32)
        lib().film(ctypes.c_long(len(t)), at(t), at(q), at(col), self.light.shape[1], self.light.shape[0], at(self.light))
        return self

    def veil(self, p, colour, gain=.25, edge=5., loop=(False, False), power=1., keep=None):
        """The film of a grid of points p[i, j]; loop: which direction closes on itself; keep: a mask of the cells drawn."""
        p = np.asarray(p, float); nu, nv = p.shape[:2]
        def slope(axis):
            q = np.moveaxis(p, axis, 0); d = np.empty_like(q); d[1:-1] = q[2:] - q[:-2]
            d[0], d[-1] = (q[1] - q[-1], q[0] - q[-2]) if loop[axis] else (q[1] - q[0], q[-1] - q[-2])
            return np.moveaxis(d, 0, axis)
        n = np.cross(slope(0), slope(1)); n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-300
        i, j = np.meshgrid(np.arange(nu if loop[0] else nu - 1), np.arange(nv if loop[1] else nv - 1), indexing="ij")
        if keep is not None:
            i, j = i[keep[:i.shape[0], :i.shape[1]]], j[keep[:j.shape[0], :j.shape[1]]]
        a, b, e, d = i * nv + j, (i + 1) % nu * nv + j, (i + 1) % nu * nv + (j + 1) % nv, i * nv + (j + 1) % nv
        return self.film(p, n, colour, np.stack([a, b, e, a, e, d], -1).reshape(-1, 3), gain, edge, power)

    def threads(self, p, colour, width=1., closed=False, near=None, far=None, least=.25, perspective=True):
        """One curve p[i], or many p[curve, i]: width in pixels of the picture; near, far: depths between which the light fades."""
        p = np.asarray(p, float); p = p[None] if p.ndim == 2 else p
        if closed:
            p = np.concatenate([p, p[:, :1]], 1)
        c = np.broadcast_to(np.asarray(colour, float), (p.shape[0], p.shape[1] - bool(closed), 3)) if np.ndim(colour) < 3 or closed else np.asarray(colour, float)
        if closed:
            c = np.concatenate([c, c[:, :1]], 1)
        q, z = self.cam.see(p); r = np.broadcast_to(np.asarray(width, float), z.shape) * SCALE * self.k * (self.cam.d / np.maximum(z, 1e-6) if perspective and not self.cam.wide else 1)
        if near is not None:
            c = c * fade(z, near, far, least)[..., None]
        q = q * self.k; cut = lambda a, lo: f32(a[:, :-1] if lo else a[:, 1:]).reshape(-1, *a.shape[2:])
        A, B, ca, cb, ra, rb = cut(q, 1), cut(q, 0), cut(c, 1), cut(c, 0), cut(r, 1), cut(r, 0)
        A, B, ca, cb, ra, rb = map(np.ascontiguousarray, (A, B, ca, cb, ra, rb))
        lib().lines(ctypes.c_long(len(A)), at(A), at(B), at(ca), at(cb), at(ra), at(rb), self.light.shape[1], self.light.shape[0], at(self.light))
        return self

    def small(self):
        k = self.k; h, w = self.light.shape[0] // k, self.light.shape[1] // k
        return self.light.reshape(h, k, w, k, 3).mean((1, 3))

    def picture(self, exposure=1., halo=.12, wide=9.):
        return film_response(bloom(self.small(), halo, wide * SCALE), exposure)


def bloom(light, amount=.12, wide=9.):
    """A halo of two widths, taken from the light itself."""
    if not amount:
        return light
    b = lambda s: np.stack([ndimage.gaussian_filter(light[..., c], s, mode="constant") for c in range(3)], -1)
    return light + amount * (.6 * b(wide) + .4 * b(wide * 3.5))


def film_response(light, exposure=1.):
    """Light to sRGB as a film takes it: 1 - exp(-light); where it adds up, the colour turns to white, never to a flat patch."""
    return srgb(1 - np.exp(-np.maximum(light, 0) * exposure))


def finish(rgb, floor=2.5 / 255):
    """The darkest values to exactly 0, without a step."""
    rgb = np.clip(np.asarray(rgb, np.float64), 0, 1); m = rgb.max(-1, keepdims=True); t = np.clip((m - floor) / (3 * floor), 0, 1)
    return rgb * np.where(m < 4 * floor, t, 1)


def ground(rgb):
    """The lightest of the darkest: the 2nd percentile of the brightest channel, and the four corners."""
    a = np.asarray(rgb)[..., :3].max(-1); h, w = a.shape; e = max(3, w // 200)
    return float(np.percentile(a, 2)), [float(np.median(a[y:y + e, x:x + e])) for y in (1, h - e - 1) for x in (1, w - e - 1)]


def large(name, draw):
    """Images/grand/<name>.webp: draw() again with SCALE = 2. Only for a function whose sizes all follow SCALE."""
    global SCALE
    SCALE = 2
    try:
        rgb = draw()
    finally:
        SCALE = 1
    (OUT / "grand").mkdir(exist_ok=True)
    return save(name, rgb, 400_000, OUT / "grand", True)


def save(name, rgb, limit=130_000, out=None, full=False):
    """The WebP at the best quality under `limit` bytes. The darkest part must be black, or the picture is refused; full: a
    picture whose subject covers the corners, where only the darkest part is judged."""
    rgb = np.asarray(rgb); rgb = finish(rgb / 255. if rgb.dtype == np.uint8 else rgb); low, corners = ground(rgb)
    assert low <= 1 / 255, f"{name}: the darkest part is not black ({low * 255:.0f}/255)"
    assert full or name in FULL or max(corners) <= 2 / 255, f"{name}: the corners are not black {[round(c * 255) for c in corners]}"
    img = Image.fromarray((rgb * 255 + .5).astype(np.uint8)); lo, hi, best = 50, 94, None
    while lo <= hi:
        q = (lo + hi) // 2; b = io.BytesIO(); img.save(b, "WEBP", quality=q, method=6)
        if b.tell() <= limit:
            best, lo = (q, b.getvalue()), q + 1
        else:
            hi = q - 1
    if not best:
        raise SystemExit(f"{name}: over {limit} bytes at quality 50")
    path = Path(out or OUT) / f"{name}.webp"; path.write_bytes(best[1])
    return f"{img.width} x {img.height}, quality {best[0]}, {len(best[1]) / 1000:.0f} kB"


def main():
    names = sys.argv[1:] or sorted(p.stem for p in OUT.glob("*.webp")); bad = 0
    for n in names:
        low, corners = ground(np.asarray(Image.open(OUT / f"{n}.webp").convert("RGB")) / 255.)
        if n not in COVER and (low > 5 / 255 or n not in FULL and max(corners) > 4 / 255):
            bad += 1; print(f"{n}: darkest part {low * 255:.0f}, corners {[round(c * 255) for c in corners]}")
    print(f"{len(names)} pictures, {bad} not on black")


if __name__ == "__main__":
    main()
