#!/usr/bin/env python3
"""Compute the optics pictures of the day, one function per picture.

    python3 -B outils/images/optique.py                    every picture, written to Images/<id>.webp
    python3 -B outils/images/optique.py tapis-de-talbot    one or several pictures
    python3 -B outils/images/optique.py --check            convergence and conservation of the numerical schemes
    python3 -B outils/images/optique.py --out DIR [id...]  write elsewhere, to try
    python3 -B outils/images/optique.py --large [id...]    on twice the points each way, in Images/grand/

Colours of light: from the spectrum to sRGB through the CIE 1931 colour-matching functions, white being illuminant D65.
Other maps: palettes of monotonic lightness, of matplotlib or of style.py; grounds are pure black. Lengths in metres unless the name says otherwise.
Needs numpy, scipy, Pillow, matplotlib. Nothing is read from the network or from a file.
"""
# SPDX-License-Identifier: Apache-2.0
import io
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
import numpy as np
from scipy import fft as sfft
from scipy import special as sp
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter
from PIL import Image
import style

OUT = Path(__file__).resolve().parents[2] / "Images"
PICTURES, CHECKS = {}, {}
C0 = 299792458.0


def picture(name):
    """Register a function that returns an (h, w, 3) array of uint8."""
    def keep(f):
        PICTURES[name] = f
        return f
    return keep


def check(name):
    """Register a function that returns a list of (what, value, tolerance)."""
    def keep(f):
        CHECKS[name] = f
        return f
    return keep


# ---------------------------------------------------------------- colour

_NM = np.arange(380, 781, 10)
_X = [.0014, .0042, .0143, .0435, .1344, .2839, .3483, .3362, .2908, .1954, .0956, .0320, .0049, .0093, .0633, .1655, .2904, .4334, .5945,
      .7621, .9163, 1.0263, 1.0622, 1.0026, .8544, .6424, .4479, .2835, .1649, .0874, .0468, .0227, .0114, .0058, .0029, .0014, .0007, .0003,
      .0002, .0001, .0000]
_Y = [.0000, .0001, .0004, .0012, .0040, .0116, .0230, .0380, .0600, .0910, .1390, .2080, .3230, .5030, .7100, .8620, .9540, .9950, .9950,
      .9520, .8700, .7570, .6310, .5030, .3810, .2650, .1750, .1070, .0610, .0320, .0170, .0082, .0041, .0021, .0010, .0005, .0002, .0001,
      .0001, .0000, .0000]
_Z = [.0065, .0201, .0679, .2074, .6456, 1.3856, 1.7471, 1.7721, 1.6692, 1.2876, .8130, .4652, .2720, .1582, .0782, .0422, .0203, .0087,
      .0039, .0021, .0017, .0011, .0008, .0003, .0002] + [0.0] * 16
_D65 = [49.98, 54.65, 82.75, 91.49, 93.43, 86.68, 104.86, 117.01, 117.81, 114.86, 115.92, 108.81, 109.35, 107.80, 104.79, 107.69, 104.41,
        104.05, 100.00, 96.33, 95.79, 88.69, 90.01, 89.60, 87.70, 83.29, 83.70, 80.03, 80.21, 82.28, 78.28, 69.72, 71.61, 74.35, 61.60,
        69.89, 75.09, 63.59, 46.42, 66.81, 63.38]
_CMF = PchipInterpolator(_NM, np.array([_X, _Y, _Z]).T)
_WHITE = PchipInterpolator(_NM, _D65)
XYZ_TO_RGB = np.array([[3.2406, -1.5372, -.4986], [-.9689, 1.8758, .0415], [.0557, -.2040, 1.0570]])


def white_light(step=5.0, lo=390.0, hi=720.0):
    """Yield (wavelength in nm, XYZ weight): a constant spectrum of 1 sums to the white of the screen."""
    nm = np.arange(lo, hi + step / 2, step)
    w = _CMF(nm) * _WHITE(nm)[:, None]
    w /= w[:, 1].sum()
    # The band is cut at both ends and sampled: bring the sum back to D65 exactly.
    w *= np.array([.9505, 1.0, 1.0890]) / w.sum(0)
    return list(zip(nm, w))


def add_colours(intensity, step=5.0, lo=390.0, hi=720.0):
    """XYZ picture of white light after a system of transmission intensity(wavelength in nm)."""
    total = 0.0
    for nm, w in white_light(step, lo, hi):
        total = total + np.asarray(intensity(nm), dtype=np.float32)[..., None] * w.astype(np.float32)
    return total


def line_xyz(nm):
    """XYZ of a monochromatic line, luminance 1."""
    v = _CMF(nm)
    return v / v[1]


def light(xyz, exposure=1.0, power=1.0):
    """XYZ to sRGB. `power` < 1 lifts the dark parts, hue kept. Out of gamut: mixed with the grey of the same luminance.
    Over-exposed: drifts to white, as on a sensor, so that lightness always follows the intensity."""
    rgb = np.asarray(xyz, dtype=np.float64) @ XYZ_TO_RGB.T * exposure
    y = np.maximum(rgb @ np.array([.2126, .7152, .0722]), 0)
    if power != 1.0:
        k = np.where(y > 1e-12, np.maximum(y, 1e-12) ** (power - 1), 0)
        rgb, y = rgb * k[..., None], y * k
    low = rgb.min(-1)
    t = np.where(low < 0, y / np.maximum(y - low, 1e-12), 1.0)
    rgb = y[..., None] + t[..., None] * (rgb - y[..., None])
    top = rgb.max(-1)
    t = np.where(top > 1, np.clip((1 - y) / np.maximum(top - y, 1e-12), 0, 1), 1.0)
    rgb = np.clip(y[..., None] + t[..., None] * (rgb - y[..., None]), 0, 1)
    return encode(rgb)


def encode(rgb):
    rgb = np.where(rgb <= .0031308, 12.92 * rgb, 1.055 * np.maximum(rgb, 1e-12) ** (1 / 2.4) - .055)
    return (np.clip(rgb, 0, 1) * 255 + .5).astype(np.uint8)


def mapped(values, palette="inferno", power=1.0, top=None, bottom=0.0):
    """Palette of monotonic lightness, of style.py, of matplotlib or as a list of '#rrggbb'. `top`: value drawn brightest, the maximum by default."""
    import matplotlib
    v = np.asarray(values, dtype=np.float64)
    top = v.max() if top is None else top
    v = np.clip((v - bottom) / (top - bottom), 0, 1) ** power
    return ((style.shade(v, palette) if palette in style.PALETTES or palette[0] == "#" else matplotlib.colormaps[palette](v)[..., :3]) * 255 + .5).astype(np.uint8)


def _oklab(l, a, b):
    """Linear sRGB of an OKLab colour (Bjorn Ottosson, 2020)."""
    p, q, r = (l + .3963377774 * a + .2158037573 * b) ** 3, (l - .1055613458 * a - .0638541728 * b) ** 3, (l - .0894841775 * a - 1.291485548 * b) ** 3
    return np.stack([4.0767416621 * p - 3.3077115913 * q + .2309699292 * r, -1.2684380046 * p + 2.6097574011 * q - .3413193965 * r,
                     -.0041960863 * p - .7034186147 * q + 1.707614701 * r], -1)


def complex_colours(f, power=.8, top=None):
    """A complex field: the hue is the phase, the lightness the modulus, as in the lecture notes of Manuel Joffre.
    Orange 0, green pi/2, blue pi, pink 3 pi/2: opposite phases differ for a colour-blind eye too."""
    m = np.abs(f)
    s = np.clip(m / (m.max() if top is None else top), 0, 1) ** power
    hue = np.angle(f) + np.radians(62)
    return encode(np.clip(_oklab(.77 * s, .14 * s * np.cos(hue), .14 * s * np.sin(hue)), 0, 1))


def signed(f, power=.8, top=None):
    """A real field: orange where positive, blue where negative, black at zero; the lightness is the modulus. Same colours as phases 0 and pi above."""
    return complex_colours(np.asarray(f, dtype=complex), power, top)


def shrink(a, w, h):
    """Average a supersampled picture down to w x h."""
    return np.asarray(Image.fromarray(a).resize((w, h), Image.LANCZOS))


def grid(w, h, width):
    """x to the right, y upwards, square pixels, centred, total width `width`."""
    d = width / w
    return np.meshgrid((np.arange(w) - (w - 1) / 2) * d, ((h - 1) / 2 - np.arange(h)) * d)


def gauss(lo, hi, n, order=20):
    """Nodes and weights of a composite Gauss-Legendre rule: n nodes at least, by panels of 20."""
    x, w = np.polynomial.legendre.leggauss(order)
    e = np.linspace(lo, hi, -(-n // order) + 1)
    half = (e[1:] - e[:-1])[:, None] / 2
    return (e[:-1, None] + half * (x + 1)).ravel(), (half * w).ravel()


def tiles(pictures, columns, gap=6, ink=0):
    """Assemble pictures of the same size, row by row."""
    h, w, _ = pictures[0].shape
    rows = -(-len(pictures) // columns)
    out = np.full((rows * h + (rows - 1) * gap, columns * w + (columns - 1) * gap, 3), ink, np.uint8)
    for i, p in enumerate(pictures):
        r, c = divmod(i, columns)
        out[r * (h + gap):r * (h + gap) + h, c * (w + gap):c * (w + gap) + w] = p
    return out


@check("colour tables")
def _colour_check():
    s = np.array([_X, _Y, _Z]).sum(1)
    d = (np.array([_X, _Y, _Z]) * np.array(_D65)).sum(1)
    d /= d[1]
    return [("equal-energy white, x and z sums against y", max(abs(s[0] / s[1] - 1), abs(s[2] / s[1] - 1)), 2e-3),
            ("D65 white point X = 0.9505", abs(d[0] - .9505), 2e-3), ("D65 white point Z = 1.0890", abs(d[2] - 1.0890), 3e-3)]


# ---------------------------------------------------------------- interference and white light

@picture("trous-d-young-lumiere-blanche")
def young_white(w=1080, h=720):
    """Two holes of 0.1 mm, 0.4 mm apart, white light, focal plane of a 1 m lens."""
    x, y = grid(w, h, 14.5e-3)
    r = np.hypot(x, y) + 1e-12
    def one(nm):
        lam = nm * 1e-9
        u = np.pi * .1e-3 * r / lam
        # Same white source for every wavelength: the irradiance on the axis goes as 1 / wavelength squared.
        return (550 / nm) ** 2 * (2 * sp.j1(u) / u) ** 2 * (1 + np.cos(2 * np.pi * .4e-3 * x / lam)) / 2
    return light(add_colours(one, 4), 1.35, .6)


@picture("anneaux-de-newton-lumiere-blanche")
def newton_rings(w=1080, h=720):
    """Plano-convex lens, radius 1 m, on a glass plate, seen by reflection in white light."""
    x, y = grid(w, h, 3.9e-3)
    e = (x ** 2 + y ** 2) / 2
    r2 = .04
    def one(nm):
        s = np.sin(2 * np.pi * e / (nm * 1e-9)) ** 2
        return 4 * r2 * s / ((1 - r2) ** 2 + 4 * r2 * s) / (4 * r2 / (1 + r2) ** 2)
    return light(add_colours(one, 3), 1.0)


def film_reflection(e, nm, n=1.33):
    """Reflectance at normal incidence of a film of index n in air, over that of its brightest thickness."""
    r2 = ((n - 1) / (n + 1)) ** 2
    s = np.sin(2 * np.pi * n * e / (nm * 1e-9)) ** 2
    return 4 * r2 * s / ((1 - r2) ** 2 + 4 * r2 * s) * (1 + r2) ** 2 / (4 * r2)


def soap_flow(nx=384, ny=256, end=9.0, seed=7, cfl=1.2):
    """Two-dimensional flow of a stirred vertical film (Boussinesq, thick is heavy), periodic box 1.5 x 1, pseudo-spectral, RK4.
    Returns the relative departure of thickness from its vertical mean profile, and the box average of its square."""
    rng = np.random.default_rng(seed)
    kx = 2 * np.pi * np.fft.rfftfreq(nx, 1.5 / nx)[None, :]
    ky = 2 * np.pi * np.fft.fftfreq(ny, 1.0 / ny)[:, None]
    k2 = kx ** 2 + ky ** 2
    inv = np.where(k2 > 0, 1 / np.where(k2 > 0, k2, 1), 0)
    keep = (kx < 2 / 3 * kx.max()) & (np.abs(ky) < 2 / 3 * np.abs(ky).max())
    nu, slope, buoy = 5e-5, 1.0, .6
    # Forty stirring vortices drawn on a coarse spectral grid, so that any resolution starts from the same field.
    amp = np.zeros((ny, nx // 2 + 1), complex)
    for i in range(1, 13):
        for j in range(-8, 9):
            q = np.hypot(i / 1.5, j)
            a = rng.normal() + 1j * rng.normal()
            if q < 6.5:
                amp[j % ny, i] = a * q ** 2 * np.exp(-(q / 3.2) ** 2)
    f = lambda a: sfft.rfft2(a, workers=2)
    g = lambda a: sfft.irfft2(a, s=(ny, nx), workers=2)
    amp *= nx * ny
    vel = np.sqrt((g(1j * ky * inv * amp) ** 2 + g(1j * kx * inv * amp) ** 2).mean())
    om, th = amp * .16 / vel, np.zeros_like(amp)
    t, steps = 0.0, 0
    def rate(om, th):
        u, v = g(1j * ky * inv * om), g(-1j * kx * inv * om)
        do = -f(u * g(1j * kx * om) + v * g(1j * ky * om)) - buoy * 1j * kx * th - nu * k2 * om
        dt = -f(u * g(1j * kx * th) + v * g(1j * ky * th)) + slope * f(v) - nu * k2 * th
        return do * keep, dt * keep, max(np.abs(u).max(), np.abs(v).max())
    while t < end - 1e-9:
        a1, b1, um = rate(om, th)
        dt = min(cfl / (nx / 1.5) / um * 1.0, end - t)
        a2, b2, _ = rate(om + dt / 2 * a1, th + dt / 2 * b1)
        a3, b3, _ = rate(om + dt / 2 * a2, th + dt / 2 * b2)
        a4, b4, _ = rate(om + dt * a3, th + dt * b3)
        om, th = om + dt / 6 * (a1 + 2 * a2 + 2 * a3 + a4), th + dt / 6 * (b1 + 2 * b2 + 2 * b3 + b4)
        t, steps = t + dt, steps + 1
    return g(th), steps, th


@picture("film-de-savon")
def soap_film(w=1080, h=720):
    """Thickness of a vertical film after stirring, then its interference colours."""
    th, _, spec = soap_flow()
    # Trigonometric interpolation to the size of the picture.
    ny, m = spec.shape
    nx = 2 * (m - 1)
    big = np.zeros((h, w // 2 + 1), complex)
    a = ny // 2
    big[:a, :m - 1], big[h - a:, :m - 1] = spec[:a, :m - 1], spec[ny - a:, :m - 1]
    th = sfft.irfft2(big, s=(h, w)) * (w * h) / (nx * ny)
    y = (np.arange(h)[:, None] + .5) / h            # 0 at the bottom of the box, 1 at the top
    rel = 1 - y + th                                 # mean profile linear with height, plus the departure carried by the flow
    e = 30e-9 + 700e-9 * (rel - rel.min())
    return light(add_colours(lambda nm: film_reflection(e[::-1], nm), 5), 1.05)


@check("film-de-savon")
def _soap_check():
    a = soap_flow(288, 192, 4.0)[0]
    b = soap_flow(288, 192, 4.0, cfl=.6)[0]
    c = soap_flow(576, 384, 4.0)[0][::2, ::2]
    s = np.sqrt((c ** 2).mean())
    return [("time step halved, relative rms change", np.sqrt(((a - b) ** 2).mean()) / s, 1e-3),
            ("mesh halved, relative rms change", np.sqrt(((a - c) ** 2).mean()) / s, 5e-2)]


# ---------------------------------------------------------------- crossed polarisers

@picture("teintes-de-newton")
def interference_colours(w=1080, h=720):
    """Plate between crossed polarisers at 45 degrees: thickness 0 to 60 um to the right, birefringence 0 to 0.05 upwards."""
    e = (np.arange(w) + .5) / w * 60e-6
    dn = (h - .5 - np.arange(h)) / h * .05
    ret = e[None, :] * dn[:, None]
    return light(add_colours(lambda nm: np.sin(np.pi * ret / (nm * 1e-9)) ** 2, 4), 1.0)


@picture("figure-conoscopique-calcite")
def conoscopic_calcite(w=1080, h=720):
    """Calcite plate cut across its axis, 0.3 mm, converging white light, crossed polarisers. Picture: sine of the angle, 1.05 wide."""
    x, y = grid(w, h, 1.05)
    s2 = x ** 2 + y ** 2
    no, ne, e = 1.658, 1.486, .3e-3
    ret = e * (np.sqrt(no ** 2 - s2) - no * np.sqrt(1 - s2 / ne ** 2))
    cross = (2 * x * y / np.maximum(s2, 1e-12)) ** 2
    return light(add_colours(lambda nm: cross * np.sin(np.pi * ret / (nm * 1e-9)) ** 2, 3), 1.1)


@picture("figure-conoscopique-aragonite")
def conoscopic_aragonite(w=1080, h=720):
    """Biaxial crystal cut across the acute bisectrix, 0.35 mm, plane of the axes at 45 degrees from the crossed polarisers.
    The two index sheets come from Fresnel's equation, quadratic in the square of the normal component."""
    x, y = grid(w, h, 1.12)
    na, nb, ng, e = 1.530, 1.681, 1.686, .35e-3          # z along n_alpha, x along n_gamma (plane of the optic axes)
    ex, ey, ez = ng ** 2, nb ** 2, na ** 2
    x2, y2 = x ** 2, y ** 2
    a = ez
    b = -(ex * ez + ey * ez) + x2 * (ex + ez) + y2 * (ey + ez)
    c = ex * ey * ez - x2 * ex * (ey + ez) - y2 * ey * (ex + ez) + (x2 + y2) * (ex * x2 + ey * y2)
    d = np.sqrt(np.maximum(b * b - 4 * a * c, 0))
    k1, k2 = np.sqrt((-b + d) / 2 / a), np.sqrt((-b - d) / 2 / a)
    ret = e * (k1 - k2)
    # Directions of vibration: axes of the inverse permittivity seen along the mean ray, in the meridional frame that the lens carries over.
    s = np.sqrt(x2 + y2) + 1e-9
    kz = (k1 + k2) / 2
    n = np.hypot(s, kz)
    cp, sn, ct, st = x / s, y / s, kz / n, s / n
    t = np.stack([ct * cp, ct * sn, -st])
    p = np.stack([-sn, cp, 0 * cp])
    inv = np.array([1 / ex, 1 / ey, 1 / ez])[:, None, None]
    tt, pp, tp = (t * t * inv).sum(0), (p * p * inv).sum(0), (t * p * inv).sum(0)
    psi = .5 * np.arctan2(2 * tp, tt - pp)               # in the meridional frame
    pol = np.pi / 4 - np.arctan2(y, x)
    cross = np.sin(2 * (psi - pol)) ** 2
    return light(add_colours(lambda nm: cross * np.sin(np.pi * ret / (nm * 1e-9)) ** 2, 3), 1.1)


@picture("disque-comprime")
def squeezed_disc(w=1080, h=800):
    """Epoxy disc, 60 mm across, 6 mm thick, squeezed by 450 N between left and right, dark-field circular polariscope, white light."""
    s = 2
    x, y = grid(w * s, h * s, .064 * w / h)
    r, thick, load, c = .030, 6e-3, 450.0, 5.5e-11
    a, b = (r - x), (r + x)                              # distances along the load to the two contact points
    r1, r2 = a ** 2 + y ** 2, b ** 2 + y ** 2
    k = 2 * load / (np.pi * thick)
    along = -k * (a ** 3 / r1 ** 2 + b ** 3 / r2 ** 2 - 1 / (2 * r))
    cross = -k * (a * y ** 2 / r1 ** 2 + b * y ** 2 / r2 ** 2 - 1 / (2 * r))
    shear = k * (a ** 2 * y / r1 ** 2 - b ** 2 * y / r2 ** 2)
    ret = c * thick * np.sqrt((along - cross) ** 2 + 4 * shear ** 2)
    ret = np.where(x ** 2 + y ** 2 < r ** 2, np.minimum(ret, 3e-5), 0)
    xyz = add_colours(lambda nm: np.sin(np.pi * ret / (nm * 1e-9)) ** 2, 4)
    return light(xyz.reshape(h, s, w, s, 3).mean((1, 3)), 1.0)


# ---------------------------------------------------------------- diffraction

def laser(intensity, nm, exposure=1.0, power=1.0):
    """Irradiance of a laser line in its own colour, drifting to white where the picture is over-exposed."""
    return light(np.asarray(intensity)[..., None] * line_xyz(nm), exposure, power)


@picture("deux-etoiles-rayleigh")
def two_stars(w=1080, h=640):
    """Three double stars in the same field of a circular aperture, 0.6, 1 and 2 times the Rayleigh separation: equal incoherent stars, each
    pair over its own maximum."""
    x, y = grid(w, h, 11.2)                              # unit: first zero of the Airy pattern
    total = 0
    def airy(x, y):
        u = 3.8317 * np.hypot(x, y) + 1e-9
        return (2 * sp.j1(u) / u) ** 2
    for d, side in ((.6, -3.74), (1.0, 0), (2.0, 3.74)):
        pair = airy(x - side, y - d / 2) + airy(x - side, y + d / 2)
        total = total + pair / pair.max()
    return mapped(total, "feu", .7)


def hexagon(x, y, side):
    """Regular hexagon with two horizontal edges, True inside."""
    a = side * np.sqrt(3) / 2
    return (np.abs(y) < a) & (np.abs(y) / 2 + np.abs(x) * np.sqrt(3) / 2 < a)


def segmented_pupil(n=850):
    """Eighteen hexagonal segments, 1.32 m flat to flat, 8 mm gaps, and three struts, over 6.8 m. n x n samples."""
    s = 4
    u = ((np.arange(n * s) + .5) / (n * s) - .5) * 6.8
    x, y = np.meshgrid(u, u)
    pitch, side = 1.328, 1.32 / np.sqrt(3)
    p = np.zeros_like(x, dtype=np.float32)
    for q in range(-2, 3):
        for r in range(-2, 3):
            if 0 < max(abs(q), abs(r), abs(q + r)) <= 2:
                p[hexagon(x - pitch * np.sqrt(3) / 2 * q, y - pitch * (r + q / 2), side)] = 1
    for angle in (90, 240, 300):                         # one vertical strut and two oblique ones, 0.1 m wide
        c, d = np.cos(np.radians(angle)), np.sin(np.radians(angle))
        p[(np.abs(x * d - y * c) < .05) & (x * c + y * d > 0)] = 0
    return p.reshape(n, s, n, s).mean((1, 3)), 6.8 / n


@picture("etoile-miroir-segmente")
def segmented_star(w=1080, h=900):
    """Star seen by a segmented mirror, white light, logarithmic scale over four decades."""
    p, d = segmented_pupil()
    n = p.shape[0]
    u = (np.arange(n) - (n - 1) / 2) * d
    pix = 2.5e-6 / w                                     # field 2.5 microradians, 0.52 arcsecond
    ax, ay = (np.arange(w) - (w - 1) / 2) * pix, ((h - 1) / 2 - np.arange(h)) * pix
    xyz = 0
    for nm, weight in white_light(5):
        k = 2 * np.pi / (nm * 1e-9)
        f = np.exp(-1j * k * np.outer(ay, u)) @ p[::-1] @ np.exp(-1j * k * np.outer(u, ax))
        psf = np.abs(f) ** 2 / p.sum() ** 2 * (550 / nm) ** 2
        xyz = xyz + psf[..., None] * weight
    y = xyz[..., 1]
    scale = np.clip(np.log10(np.maximum(y, 1e-12) / 4e-5) / 3.55, 0, 1.25) ** 1.9
    return light(xyz * (scale / np.maximum(y, 1e-12))[..., None], 1.0)


def disc_shadow(r, a, z, lam, n=6000):
    """Fresnel field behind an opaque disc of radius a, plane wave, by quadrature of the wave the disc stops (Babinet)."""
    rho, wt = gauss(0, a, n)
    k = 2 * np.pi / lam
    f = np.exp(1j * k * rho ** 2 / (2 * z)) * rho * wt
    return 1 - k / (1j * z) * np.exp(1j * k * r ** 2 / (2 * z)) * (sp.j0(np.outer(r, k * rho / z)) @ f)


@picture("tache-de-poisson")
def poisson_spot(w=1080, h=720):
    """Shadow of a ball of 2 mm at 0.6 m, 633 nm: Fresnel number 2.6."""
    x, y = grid(w, h, 4.4e-3)
    r = np.linspace(0, np.hypot(x, y).max() * 1.001, 2600)
    i = np.abs(disc_shadow(r, 1e-3, .6, 633e-9, 1500)) ** 2
    return mapped(np.interp(np.hypot(x, y), r, i), "gray", .75, 1.9)


@check("tache-de-poisson")
def _poisson_check():
    r = np.linspace(0, 3e-3, 400)
    a, b = disc_shadow(r, 1e-3, .25, 633e-9, 1500), disc_shadow(r, 1e-3, .25, 633e-9, 3000)
    return [("irradiance on the axis, 1 expected", abs(a[0]) ** 2 - 1, 1e-9), ("twice the nodes, largest change", np.abs(a - b).max(), 1e-9)]


def straight_edge(x, lam, z):
    """Fresnel amplitude at x behind a half-plane open for positive x, incident wave of unit amplitude."""
    s, c = sp.fresnel(x * np.sqrt(2 / (lam * z)))
    return ((c + .5) + 1j * (s + .5)) / (1 + 1j)


@picture("ouverture-carree")
def square_aperture(w=1080, h=900):
    """Square hole of 2 mm, 633 nm, screen at 0.1 m: Fresnel number 15.8."""
    x, y = grid(w, h, 2.9e-3)
    f = lambda u: straight_edge(u + 1e-3, 633e-9, .1) - straight_edge(u - 1e-3, 633e-9, .1)
    i = np.abs(f(y[:, 0])) ** 2
    j = np.abs(f(x[0])) ** 2
    return mapped(np.outer(i, j), "inferno", .75, 2.3)


@picture("fente-de-fresnel-a-fraunhofer")
def slit_wave(w=1080, h=720):
    """Behind a 0.2 mm slit, 633 nm, from 0 to 60 mm to the right (Fresnel number down to 0.26), 0.8 mm high."""
    z = (np.arange(w) + .5) / w * 60e-3
    x = ((h - 1) / 2 - np.arange(h)) / h * .8e-3
    x, z = x[:, None], z[None, :]
    i = np.abs(straight_edge(x + .1e-3, 633e-9, z) - straight_edge(x - .1e-3, 633e-9, z)) ** 2
    return mapped(i, "inferno", .6, 1.9)


@picture("tapis-de-talbot")
def talbot_carpet(w=1080, h=720):
    """Grating of period 0.1 mm, slits of 10 um, 633 nm: one Talbot distance (31.6 mm) to the right, two periods upwards."""
    n = np.arange(-60, 61)
    c = .1 * np.sinc(.1 * n) * np.exp(-(n / 38) ** 4)    # orders beyond 38 fade: slit edges softened over 1 um
    x = ((h - 1) / 2 - np.arange(h)) / h * 2
    z = (np.arange(w) + .5) / w
    f = (np.exp(2j * np.pi * np.outer(x, n)) * c) @ np.exp(-2j * np.pi * np.outer(n ** 2, z))
    return mapped(np.abs(f) ** 2, "magma", .5, .8)


# ---------------------------------------------------------------- drops, spheres and rays

def water_index(nm):
    """Refractive index of water at 20 C, dispersion formula of Daimon and Masumura (2007), wavelength in nm."""
    l2 = (np.asarray(nm, dtype=float) * 1e-3) ** 2
    return np.sqrt(1 + 5.684027565e-1 * l2 / (l2 - 5.101829712e-3) + 1.726177391e-1 * l2 / (l2 - 1.821153936e-2)
                   + 2.086189578e-2 * l2 / (l2 - 2.620722293e-2) + 1.130748688e-1 * l2 / (l2 - 1.069792721e1))


def mie_coefficients(x, m):
    """a_n and b_n of a dielectric sphere of real index m, size parameter x. Logarithmic derivative by downward recurrence."""
    nmax = int(x + 4.05 * x ** (1 / 3) + 3)
    y = m * x
    start = int(max(nmax, y) + 16 + 4 * y ** (1 / 3))
    d = np.zeros(start + 1)
    for n in range(start, 0, -1):
        d[n - 1] = n / y - 1 / (d[n] + n / y)
    n = np.arange(1, nmax + 1)
    j = np.sqrt(np.pi * x / 2)
    psi, psi1 = j * sp.jv(n + .5, x), j * sp.jv(n - .5, x)
    chi, chi1 = -j * sp.yv(n + .5, x), -j * sp.yv(n - .5, x)
    xi, xi1 = psi - 1j * chi, psi1 - 1j * chi1
    p, q = d[1:nmax + 1] / m + n / x, m * d[1:nmax + 1] + n / x
    return (p * psi - psi1) / (p * xi - xi1), (q * psi - psi1) / (q * xi - xi1)


def mie_angles(mu, nmax):
    """Angular functions pi_n and tau_n, n = 1 to nmax, one row per angle."""
    pi, tau = np.zeros((nmax + 1, mu.size)), np.zeros((nmax + 1, mu.size))
    pi[1], tau[1] = 1, mu
    for n in range(2, nmax + 1):
        pi[n] = (2 * n - 1) / (n - 1) * mu * pi[n - 1] - n / (n - 1) * pi[n - 2]
        tau[n] = n * mu * pi[n] - (n + 1) * pi[n - 1]
    return pi[1:].T, tau[1:].T


def mie_spectra(angles, radii, lams):
    """Irradiance against the scattering angle (radians) and the wavelength (nm), incident light 1, unpolarised, average over the radii."""
    top = max(radii) * 2 * np.pi / (min(lams) * 1e-9)
    pi, tau = mie_angles(np.cos(angles), int(top * 1.01 + 4.05 * top ** (1 / 3) + 6))
    out = np.zeros((angles.size, len(lams)))
    for j, nm in enumerate(lams):
        for a in radii:
            x = 2 * np.pi * a / (nm * 1e-9)
            an, bn = mie_coefficients(x, float(water_index(nm)))
            n = np.arange(1, an.size + 1)
            c = (2 * n + 1) / (n * (n + 1))
            p, t = pi[:, :an.size], tau[:, :an.size]
            s1 = p @ (c * an).real + t @ (c * bn).real + 1j * (p @ (c * an).imag + t @ (c * bn).imag)
            s2 = t @ (c * an).real + p @ (c * bn).real + 1j * (t @ (c * an).imag + p @ (c * bn).imag)
            out[:, j] += (np.abs(s1) ** 2 + np.abs(s2) ** 2) / x ** 2 / len(radii)
    return out


def sun_blur(profile, step, radius=np.radians(.2665)):
    """Average over the disc of the Sun, for a pattern that varies little along the bow over half a degree. `step` in radians."""
    n = int(radius / step)
    chord = np.sqrt(np.maximum(radius ** 2 - (np.arange(-n, n + 1) * step) ** 2, 0))
    return np.apply_along_axis(lambda v: np.convolve(np.pad(v, n, "edge"), chord / chord.sum(), "valid"), 0, profile)


@picture("arc-en-ciel")
def rainbow(w=1080, h=620):
    """Both bows, Mie theory: drops 0.4 mm in radius (within 8 %), solar disc included, black sky. Camera field 90 x 60 degrees. What is drawn
    is the coloured part: in each direction, as much of the white light found inside the bow (25 to 36 degrees) as every wavelength allows is
    taken away. Lightness: power 1.25."""
    step = np.radians(.03)
    dev = np.arange(np.radians(.5), np.radians(76), step)             # angle from the antisolar point
    band = white_light(10, 400, 690)
    prof = sun_blur(mie_spectra(np.pi - dev, .4e-3 * (1 + .05 * np.linspace(-1.6, 1.6, 9)), [b[0] for b in band]), step)
    white = prof[(dev > np.radians(25)) & (dev < np.radians(36))].mean(0)
    prof = (prof - white * (prof / white).min(1, keepdims=True)) @ np.array([b[1] for b in band])
    x, y = grid(w, h, 2)
    # Camera aimed 34 degrees above the antisolar point.
    up = np.radians(34)
    n = np.sqrt(1 + x ** 2 + y ** 2)
    ang = np.arccos((np.cos(up) - y * np.sin(up)) / n)
    xyz = np.stack([np.interp(ang, dev, prof[:, i]) for i in range(3)], -1)
    return light(xyz, .8 ** .8 / prof[:, 1].max(), 1.25)


@check("arc-en-ciel")
def _mie_check():
    # Energy: extinction equals scattering for a transparent sphere; and the efficiency tends to 2 for a large one.
    x = 2000.0
    a, b = mie_coefficients(x, 1.333)
    n = np.arange(1, a.size + 1)
    ext = 2 / x ** 2 * ((2 * n + 1) * (a + b).real).sum()
    sca = 2 / x ** 2 * ((2 * n + 1) * (np.abs(a) ** 2 + np.abs(b) ** 2)).sum()
    # Small sphere: Rayleigh's law, Q = 8/3 x^4 ((m2-1)/(m2+2))^2.
    a, b = mie_coefficients(.01, 1.333)
    n = np.arange(1, a.size + 1)
    small = 2 / .01 ** 2 * ((2 * n + 1) * (np.abs(a) ** 2 + np.abs(b) ** 2)).sum()
    ray = 8 / 3 * .01 ** 4 * ((1.333 ** 2 - 1) / (1.333 ** 2 + 2)) ** 2
    return [("extinction = scattering, x = 2000", ext / sca - 1, 1e-10), ("efficiency near 2, x = 2000", ext - 2, 2e-2),
            ("Rayleigh limit, x = 0.01", small / ray - 1, 1e-3), ("index of water at 589.3 nm, 1.3334", float(water_index(589.3)) - 1.3334, 2e-4)]


def cylinder_field(r, radius, lam, n):
    """Radial parts of the field of a dielectric cylinder lit by a plane wave polarised along its axis: list over the order m >= 0."""
    k = 2 * np.pi / lam
    x = k * radius
    top = int(x + 4.05 * x ** (1 / 3) + 6)
    out = []
    for m in range(top + 1):
        j, jp, h, hp = sp.jv(m, x), sp.jvp(m, x), sp.hankel1(m, x), sp.h1vp(m, x)
        ji, jip = sp.jv(m, n * x), sp.jvp(m, n * x)
        b = (n * jip * j - ji * jp) / (ji * hp - n * jip * h)
        c = (j + b * h) / ji
        inside = r <= radius
        v = np.empty(r.size, complex)
        v[inside] = c * sp.jv(m, n * k * r[inside])
        v[~inside] = sp.jv(m, k * r[~inside]) + b * sp.hankel1(m, k * r[~inside])
        out.append((1 if m == 0 else 2) * 1j ** m * v)
    return out


@picture("cylindre-de-verre")
def glass_cylinder(w=1080, h=720):
    """Glass fibre 10 um across, index 1.46, plane wave at 633 nm from the left, exact series. Picture 27 um wide; thin circle: the surface.
    Drawn: the irradiance above that of the incident wave, black where there is less."""
    lam, radius = 633e-9, 5e-6
    x, y = grid(w, h, 27e-6)
    x = x + 6e-6
    r = np.linspace(0, np.hypot(x, y).max() * 1.001, 5000)
    rho = np.hypot(x, y)
    c = np.where(rho > 0, x / np.maximum(rho, 1e-15), 1)
    pos = rho / r[1]
    i0 = np.minimum(pos.astype(int), r.size - 2)
    f = pos - i0
    # cos(m theta) by Chebyshev's recurrence.
    t0, t1 = np.ones_like(c), c
    field = np.zeros(x.shape, complex)
    for m, v in enumerate(cylinder_field(r, radius, lam, 1.46)):
        t = t0 if m == 0 else t1
        if m > 1:
            t0, t1 = t1, 2 * c * t1 - t0
            t = t1
        field += (v[i0] * (1 - f) + v[i0 + 1] * f) * t
    v = mapped(np.abs(field) ** 2 - 1, "feu", .6, 12).astype(float)
    edge = np.clip(1.2 - np.abs(rho - radius) / (27e-6 / 1080), 0, 1)[..., None]
    return (v + edge * 60 * (1 - v / 255)).astype(np.uint8)


@check("cylindre-de-verre")
def _cylinder_check():
    lam, radius, n = 633e-9, 5e-6, 1.46
    e = radius * 1e-7
    a = cylinder_field(np.array([radius - e, radius, radius * (1 + 1e-7)]), radius, lam, n)
    jump = max(abs(v[2] - v[0]) for v in a) / max(abs(v).max() for v in a)
    k = 2 * np.pi / lam
    x = k * radius
    b = []
    for m in range(80):
        j, jp, h, hp = sp.jv(m, x), sp.jvp(m, x), sp.hankel1(m, x), sp.h1vp(m, x)
        ji, jip = sp.jv(m, n * x), sp.jvp(m, n * x)
        b.append((n * jip * j - ji * jp) / (ji * hp - n * jip * h))
    b = np.array(b)
    w = np.r_[1, 2 * np.ones(79)]
    return [("field continuous at the surface", jump, 1e-4), ("optical theorem: extinction = scattering", -(w * b.real).sum() / (w * np.abs(b) ** 2).sum() - 1, 1e-10)]


def splat(px, py, w, h, weight=None):
    """Light received by each pixel, each ray shared between its four neighbours. Coordinates in pixels, from the top left."""
    px, py = np.ravel(px), np.ravel(py)
    ix, iy = np.floor(px - .5), np.floor(py - .5)
    fx, fy = px - .5 - ix, py - .5 - iy
    ix, iy = ix.astype(np.int32), iy.astype(np.int32)
    out = np.zeros(w * h)
    for dx in (0, 1):
        for dy in (0, 1):
            a, b = ix + dx, iy + dy
            ok = (a >= 0) & (a < w) & (b >= 0) & (b < h)
            v = (fx if dx else 1 - fx) * (fy if dy else 1 - fy)
            out += np.bincount(a[ok] + w * b[ok], (v if weight is None else v * weight)[ok], w * h)
    return out.reshape(h, w)


EMBER = "#000000 #21060f #4d0d25 #86203a #bc3754 #dd513a #f37819 #fca50a #f6d746 #fcffa4"      # "feu" without the blue of its darkest part


@picture("caustique-de-la-tasse")
def cup_caustic(w=1080, h=1080, rays=36, deep=20.0, straight=.25):
    """Bottom of a cylindrical cup, 40 mm in radius and 20 mm deep, lit by the Sun 45 degrees above the horizon: light returned by the wall, 80 %
    each time, and a quarter (`straight`) of the light that comes straight from the Sun, so that the floor stays dark. The window is centred on the
    lit part. Quasi-random rays, `rays` million (twice as many for the large picture), solar disc included."""
    rad, pix, rays, cx = 40.0, 83.0 / h, rays * h // 1080, deep / 2
    total, size = np.zeros((h, w)), 1_000_000
    g = 1.16730397826141868                              # root of g^5 = g + 1: four coordinates that fill space evenly
    for c in range(rays):
        n = np.arange(c * size, (c + 1) * size, dtype=np.float64) + .5
        q, a, s, t = ((n / g ** k) % 1 for k in (1, 2, 3, 4))
        q, a, s, t = rad * np.sqrt(q), 2 * np.pi * a, np.radians(.2665) * np.sqrt(s), 2 * np.pi * t
        x, y, r2 = q * np.cos(a), q * np.sin(a), np.sqrt(.5)
        dx, dy, dz = r2 + s * np.cos(t) * r2, s * np.sin(t), r2 - s * np.cos(t) * r2
        flat = np.hypot(dx, dy)                          # the shadow of a ray on the floor is a broken line of length deep / tan(elevation)
        dx, dy, left, v = dx / flat, dy / flat, deep * flat / dz, straight
        while x.size:
            b = x * dx + y * dy
            wall = np.sqrt(np.maximum(b * b - x * x - y * y + rad * rad, 0)) - b
            end = left <= wall
            total += v * splat(w / 2 + (x + left * dx - cx)[end] / pix, h / 2 - (y + left * dy)[end] / pix, w, h)
            x, y, dx, dy, left, wall = (u[~end] for u in (x, y, dx, dy, left, wall))
            x, y, left = x + wall * dx, y + wall * dy, left - wall
            p = 2 * (dx * x + dy * y) / rad ** 2
            dx, dy, v = dx - p * x, dy - p * y, .8 if v == straight else v * .8
    total = (total + total[::-1]) / 2                    # the problem is symmetrical
    return mapped(total * np.pi * rad ** 2 / (rays * size * pix ** 2), EMBER, .85, 6.0)


def refracted_shift(gx, gy, n, deep):
    """Horizontal shift at depth `deep` of a vertical ray that enters water through a surface of slope (gx, gy). Snell-Descartes, vector form."""
    norm = np.sqrt(1 + gx ** 2 + gy ** 2)
    cosi = 1 / norm
    g = np.sqrt(1 - (1 - cosi ** 2) / n ** 2) - cosi / n
    dz = -1 / n - g / norm
    return -deep * g * gx / norm / dz, -deep * g * gy / norm / dz


@picture("caustiques-piscine")
def pool_caustics(w=1080, h=720, over=3, seed=11):
    """White bottom of a pool, 3 m under ripples, Sun at the zenith, solar disc included: refraction by a random surface, colour by the
    absorption of water.
    Periodic field, 3 m wide."""
    rng = np.random.default_rng(seed)
    side, deep = 3.0, 3.0
    nx, ny = w * over, h * over
    kx = 2 * np.pi * np.fft.rfftfreq(nx, side / nx)[None, :]
    ky = 2 * np.pi * np.fft.fftfreq(ny, side / nx)[:, None]
    k = np.hypot(kx, ky)
    # Drawn mode by mode, so that the resolution does not change the surface.
    amp = np.zeros((ny, nx // 2 + 1), complex)
    for i in range(0, 40):
        for j in range(-40, 41):
            a = rng.normal() + 1j * rng.normal()
            q = k[j % ny, i]
            if 0 < q < 80:
                amp[j % ny, i] = a * q ** -1.5 * np.exp(-(q / 34) ** 2 - (7 / q) ** 2)
    sx, sy = sfft.irfft2(1j * kx * amp, s=(ny, nx)), sfft.irfft2(1j * ky * amp, s=(ny, nx))
    m = np.sqrt((sx ** 2 + sy ** 2).mean())
    sx, sy = sx / m * .046, sy / m * .046                # rms slope 0.046
    # Pure water, absorption in 1/m, Pope and Fry (1997), rounded.
    nmt = [400, 420, 440, 460, 480, 500, 520, 540, 560, 580, 600, 620, 640, 660, 680, 700]
    alpha = [.0066, .0045, .0064, .0098, .0127, .0204, .0409, .0474, .0619, .0896, .2224, .2755, .3108, .410, .465, .624]
    xyz = np.zeros((h, w, 3))
    band = white_light(5, 400, 700)
    for lo in range(0, len(band), 8):                    # eight slices of the spectrum, each with its own index
        part = band[lo:lo + 8]
        mid = np.mean([b[0] for b in part])
        n = float(water_index(mid))
        i = np.zeros((h, w))
        for row in range(0, ny, 432):                    # by bands, to spare the memory
            gx, gy = sx[row:row + 432], sy[row:row + 432]
            x, y = np.meshgrid((np.arange(nx) + .5) / over, (np.arange(row, row + gx.shape[0]) + .5) / over)
            dx, dy = refracted_shift(gx, gy, n, deep)
            px, py = (x + dx * w / side) % w, (y + dy * w / side) % h
            i += splat(px, py, w, h)
            for ox, oy in ((w, 0), (-w, 0), (0, h), (0, -h)):       # rays that straddle the edge of the periodic cell
                near = (np.abs(px + ox - w / 2) < w / 2 + 1) & (np.abs(py + oy - h / 2) < h / 2 + 1)
                i += splat(px[near] + ox, py[near] + oy, w, h)
        # The Sun is a disc: every bright line spreads over a disc of this radius, in pixels.
        q = 2 * np.pi * np.hypot(np.fft.rfftfreq(w)[None, :], np.fft.fftfreq(h)[:, None]) * deep * np.tan(np.radians(.2665)) / n * w / side
        q[0, 0] = 1e-9
        i = np.maximum(sfft.irfft2(sfft.rfft2(i) * 2 * sp.j1(q) / q, s=(h, w)), 0)
        weight = sum(b[1] * np.exp(-np.interp(b[0], nmt, alpha) * 2 * deep) for b in part)
        xyz += i[..., None] / over ** 2 * weight
    return light(xyz, .62)


def ice_index(nm):
    """Refractive index of ice, table of Warren and Brandt (2008), rounded."""
    return np.interp(nm, [390, 400, 450, 500, 550, 600, 650, 700, 750], [1.3203, 1.3194, 1.3157, 1.3130, 1.3110, 1.3094, 1.3080, 1.3069, 1.3059])


def random_rotations(n, rng):
    q = rng.normal(size=(n, 4))
    a, b, c, d = (q / np.linalg.norm(q, axis=1)[:, None]).T
    return np.moveaxis(np.array([[a*a+b*b-c*c-d*d, 2*(b*c-a*d), 2*(b*d+a*c)], [2*(b*c+a*d), a*a-b*b+c*c-d*d, 2*(c*d-a*b)],
                                 [2*(b*d-a*c), 2*(c*d+a*b), a*a-b*b-c*c+d*d]]), 2, 0)


def ice_halo(rays, flat, tilt, ratio, seed, low, high, sun, hits=6):
    """Rays through hexagonal prisms of ice (side 1, height `ratio`). `flat`: axis vertical within a Gaussian `tilt` (radians), otherwise any
    orientation. Yields (wavelength in nm, weight, direction of travel) of the light that leaves, one array per hit on a face."""
    rng = np.random.default_rng(seed)
    a = np.arange(6) * np.pi / 3
    normals = np.r_[np.c_[np.cos(a), np.sin(a), 0 * a], [[0, 0, 1], [0, 0, -1]]]
    dist = np.r_[np.full(6, np.sqrt(3) / 2), ratio / 2, ratio / 2]
    area = np.r_[np.full(6, ratio), np.full(2, 1.5 * np.sqrt(3))]
    if flat:
        t, p, q = np.abs(rng.normal(0, tilt, rays)), 2 * np.pi * rng.random(rays), 2 * np.pi * rng.random(rays)
        ct, st, cp, spp, cq, sq = np.cos(t), np.sin(t), np.cos(p), np.sin(p), np.cos(q), np.sin(q)
        rot = np.stack([np.stack([cp * ct * cq - spp * sq, -cp * ct * sq - spp * cq, cp * st], 1),
                        np.stack([spp * ct * cq + cp * sq, -spp * ct * sq + cp * cq, spp * st], 1), np.stack([-st * cq, st * sq, ct], 1)], 1)
    else:
        rot = random_rotations(rays, rng)
    nm = low + (high - low) * rng.random(rays)
    n = ice_index(nm)
    s = np.array([np.cos(sun), 0, -np.sin(sun)])         # direction of travel of sunlight, the Sun being towards -x
    d = np.einsum("j,ijk->ik", s, rot)                   # in the frame of the crystal
    face = -(d @ normals.T) * area
    face = np.maximum(face, 0)
    total = face.sum(1)
    f = (np.cumsum(face, 1) < (rng.random(rays) * total)[:, None]).sum(1)
    f = np.minimum(f, 7)
    nf = normals[f]
    # A point drawn uniformly on that face.
    u, v = rng.random(rays) - .5, rng.random(rays) - .5
    side = np.stack([-nf[:, 1], nf[:, 0], 0 * u], 1)
    point = nf * dist[f][:, None] + side * u[:, None] + np.array([0, 0, 1.0]) * (v * ratio)[:, None]
    k = np.flatnonzero(f >= 6)
    # On a hexagonal face: two sides of one of its three rhombi.
    c = rng.integers(0, 3, k.size) * 2 * np.pi / 3 + np.pi / 6
    r1, r2 = rng.random(k.size), rng.random(k.size)
    point[k] = np.stack([r1 * np.cos(c) + r2 * np.cos(c + 2 * np.pi / 3), r1 * np.sin(c) + r2 * np.sin(c + 2 * np.pi / 3), nf[k, 2] * ratio / 2], 1)
    ci = -(d * nf).sum(1)
    def fresnel(ci, n1, n2):
        ct2 = 1 - (n1 / n2) ** 2 * (1 - ci ** 2)
        ct = np.sqrt(np.maximum(ct2, 0))
        rs, rp = (n1 * ci - n2 * ct) / (n1 * ci + n2 * ct), (n2 * ci - n1 * ct) / (n2 * ci + n1 * ct)
        return np.where(ct2 <= 0, 1.0, (rs ** 2 + rp ** 2) / 2), ct
    refl, ct = fresnel(ci, 1.0, n)
    weight = total / total.mean() * (1 - refl)
    d = d / n[:, None] + (ci / n - ct)[:, None] * nf
    for _ in range(hits):
        dn = d @ normals.T
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(dn > 1e-9, (dist - point @ normals.T) / dn, np.inf)
        f = t.argmin(1)
        point = point + d * t[np.arange(t.shape[0]), f][:, None]
        nf = normals[f]
        ci = np.minimum((d * nf).sum(1), 1)
        refl, ct = fresnel(ci, n, 1.0)
        out = refl < 1
        e = d[out] * n[out][:, None] + (ct[out] - n[out] * ci[out])[:, None] * nf[out]
        e = np.einsum("ik,ijk->ij", e, rot[out])
        yield nm[out], weight[out] * (1 - refl[out]), e
        weight = weight * refl
        d = d - 2 * ci[:, None] * nf


@picture("halo-solaire")
def solar_halo(w=1080, h=720, rays=4_500_000):
    """Halo of 22 degrees and its two sun dogs: rays through ice prisms, 95 % of the light on crystals of any orientation, 5 % on flat plates
    that fall level (tilt 1.2 degrees). Sun 18 degrees high, camera on it, field 68 x 48 degrees, black sky, solar disc at full scale.
    Lightness: irradiance to the power 2.2."""
    half = np.tan(np.radians(34))
    sun = np.radians(18)
    fwd = np.array([-np.cos(sun), 0, np.sin(sun)])       # from the eye to the Sun
    up = np.array([np.sin(sun), 0, np.cos(sun)])
    size = 750_000
    band = white_light(5, 400, 700)
    lam, wei = np.array([b[0] for b in band]), np.array([b[1] for b in band])
    bins = np.radians(np.arange(0, 45.05, .1))
    ring, plates = np.zeros((bins.size - 1, 3)), np.zeros((h, w, 3))
    for c in range(rays // size):
        for flat in (False, True):
            for nm, weight, e in ice_halo(size, flat, np.radians(1.2), .3 if flat else 1.6, 2 * c + flat, 400, 700, sun):
                z = -e @ fwd
                bent = (z > .65) & (z < np.cos(np.radians(.6)))
                to, z = -e[bent], z[bent]
                col = np.stack([np.interp(nm[bent], lam, wei[:, i]) for i in range(3)], 1) * weight[bent][:, None]
                if flat:
                    px, py = to[:, 1] / z / half * w / 2, (to @ up) / z / half * w / 2
                    for i in range(3):
                        plates[..., i] += splat(w / 2 + px, h / 2 - py, w, h, col[:, i])
                else:                                    # any orientation: the pattern only depends on the distance to the Sun
                    for i in range(3):
                        ring[:, i] += np.histogram(np.arccos(z), bins, weights=col[:, i])[0]
    ring /= (np.cos(bins[:-1]) - np.cos(bins[1:]))[:, None]                    # per unit of solid angle
    x, y = grid(w, h, 2 * half)
    r2 = x ** 2 + y ** 2
    plates = (plates + plates[:, ::-1]) / 2 / ((2 * half / w) ** 2 / (1 + r2) ** 1.5)[..., None]
    ang = np.arctan(np.sqrt(r2))
    xyz = .75 * np.stack([np.interp(ang, (bins[1:] + bins[:-1]) / 2, ring[:, i]) for i in range(3)], -1) + .25 * plates
    # The Sun is a disc, not a point: average over 0.53 degree.
    disc = np.clip((np.tan(np.radians(.2665)) - np.sqrt(r2)) / (x[0, 1] - x[0, 0]) + .5, 0, 1)
    ker = np.fft.rfft2(np.fft.ifftshift(disc / disc.sum()))
    xyz = np.stack([np.fft.irfft2(np.fft.rfft2(xyz[..., i]) * ker, s=(h, w)) for i in range(3)], -1)
    xyz = np.maximum(xyz, 0) / (.75 * ring[:, 1].max())
    return light(xyz + 6 * disc[..., None] * np.array([.9505, 1, 1.089]), .95, 2.2)


@check("halo-solaire")
def _halo_check():
    # Least deviation through two faces at 60 degrees, and the energy that leaves the crystal.
    n = float(ice_index(600))
    dmin = np.degrees(2 * np.arcsin(n / 2) - np.pi / 3)
    bins = np.arange(0, 45, .1)
    hist, out = 0, 0
    for nm, weight, e in ice_halo(400_000, False, 0, 1.6, 99, 599, 601, 0.0, 12):
        out += weight.sum()
        hist = hist + np.histogram(np.degrees(np.arccos(np.clip(e[:, 0], -1, 1))), bins, weights=weight)[0]
    hist = hist / np.sin(np.radians(bins[:-1] + .05))
    jump = bins[50:300][np.diff(hist)[50:300].argmax()]
    return [("inner edge of the halo against the least deviation, degrees", jump + .1 - dmin, .2),
            ("least deviation in red, 21.8 degrees", dmin - 21.8, .1)]


@picture("fronce-de-pearcey")
def pearcey(w=1080, h=720):
    """Wave at the cusp of a caustic: Pearcey's integral of exp(i(t^4 + x t^2 + y t)), x from 3 to -11 to the right, y over 18.7."""
    a = np.exp(1j * np.pi / 8)
    u = np.linspace(-5.2, 5.2, 1601)
    x, y = 3 - 14 * (np.arange(w) + .5) / w, ((h - 1) / 2 - np.arange(h)) / h * 14 * h / w * 2
    f = (np.exp(1j * np.outer(y, u * a) - u ** 4 / 2) * a * (u[1] - u[0])) @ np.exp(1j * np.outer((u * a) ** 2, x) - u[:, None] ** 4 / 2)
    return mapped(np.abs(f) ** 2, "aube", 1.25)


@check("fronce-de-pearcey")
def _pearcey_check():
    a = np.exp(1j * np.pi / 8)
    u = np.linspace(-5.2, 5.2, 1601)
    p = (np.exp(-u ** 4) * a).sum() * (u[1] - u[0])
    v = np.linspace(-6.0, 6.0, 5001)
    q = lambda u, x, y: (np.exp(-u ** 4 + 1j * x * (u * a) ** 2 + 1j * y * u * a) * a).sum() * (u[1] - u[0])
    return [("value at the cusp, Gamma(1/4)/2 expected", abs(p) - sp.gamma(.25) / 2, 1e-10),
            ("other nodes, far corner", abs(q(u, -11, 9) - q(v, -11, 9)), 1e-6)]


def star_field(wave, ax, ay, n=512):
    """Field at the angles ax, ay (wavelengths over the pupil diameter) behind a circular pupil whose wave departs by 0.25 wavelength rms along
    the Zernike polynomial wave(r, t): Fraunhofer diffraction, 1 at the centre without the defect."""
    u = (np.arange(n) - (n - 1) / 2) / (n / 2)
    x, y = np.meshgrid(u, u)
    r = np.hypot(x, y)
    p = np.clip((1 - r) * n / 2 + .5, 0, 1) * np.exp(2j * np.pi * .25 * wave(r, np.arctan2(y, x)))
    return np.exp(-1j * np.pi * np.outer(ay, u)) @ p @ np.exp(-1j * np.pi * np.outer(u, ax)) * 4 / (np.pi * n * n)


def aberrant_star(wave, palette, w, h, power=1.4):
    """Image of a star with one defect, 15 wavelengths over the pupil diameter wide: modulus of the field to the power `power`."""
    return mapped(np.abs(star_field(wave, np.linspace(-7.5, 7.5, w), np.linspace(7.5, -7.5, h) * h / w)), palette, power)


@check("aberration-defocalisation")
def _star_check():
    # Centre of the defocused star: sin(pi W) / (pi W), W = 0.25 x 2 sqrt 3 wavelengths from the centre to the edge of the pupil.
    f = lambda n: star_field(lambda r, t: np.sqrt(3) * (2 * r ** 2 - 1), np.zeros(1), np.zeros(1), n)[0, 0]
    return [("field at the centre against its exact value", np.abs(f(512)) - np.sinc(np.sqrt(3) / 2), 1e-3), ("pupil twice finer", np.abs(f(1024)) - np.abs(f(512)), 1e-3)]


@picture("aberration-defocalisation")
def star_defocus(w=1080, h=1080):
    """Star out of focus: Z = sqrt 3 (2 r^2 - 1), a quarter wave rms."""
    return aberrant_star(lambda r, t: np.sqrt(3) * (2 * r ** 2 - 1), "feu", w, h)


@picture("aberration-astigmatisme")
def star_astigmatism(w=1080, h=1080):
    """Star through an astigmatic mirror: Z = sqrt 6 r^2 cos 2t, a quarter wave rms."""
    return aberrant_star(lambda r, t: np.sqrt(6) * r ** 2 * np.cos(2 * t), "aube", w, h)


@picture("aberration-coma")
def star_coma(w=1080, h=1080):
    """Star with coma: Z = sqrt 8 (3 r^3 - 2 r) sin t, a quarter wave rms."""
    return aberrant_star(lambda r, t: np.sqrt(8) * (3 * r ** 3 - 2 * r) * np.sin(t), "glace", w, h)


@picture("aberration-trefle")
def star_trefoil(w=1080, h=1080):
    """Star through a mirror pinched at three points: Z = sqrt 8 r^3 sin 3t, a quarter wave rms."""
    return aberrant_star(lambda r, t: np.sqrt(8) * r ** 3 * np.sin(3 * t), "orchidee", w, h)


@picture("aberration-spherique")
def star_spherical(w=1080, h=1080):
    """Star with spherical aberration: Z = sqrt 5 (6 r^4 - 6 r^2 + 1), a quarter wave rms."""
    return aberrant_star(lambda r, t: np.sqrt(5) * (6 * r ** 4 - 6 * r ** 2 + 1), "lagon", w, h)


@picture("aberration-quatre-feuilles")
def star_tetrafoil(w=1080, h=1080):
    """Star through a mirror pinched at four points: Z = sqrt 10 r^4 cos 4t, a quarter wave rms."""
    return aberrant_star(lambda r, t: np.sqrt(10) * r ** 4 * np.cos(4 * t), "cuivre", w, h, 1.0)


# ---------------------------------------------------------------- beams and modes

@picture("faisceau-gaussien-col")
def gaussian_waist(w=1080, h=600):
    """Beam focused to a waist of 1.2 wavelengths, angular spectrum without the paraxial approximation, picture 45 x 25 wavelengths:
    square of the field at one instant, each column over its own maximum."""
    x, z = grid(w, h, 45.0)
    x, z = z[:, 0], x[0]
    k, wt = gauss(-2 * np.pi, 2 * np.pi, 1600)
    k = np.sin(k / 4)                                    # sine of the angle: no singularity at grazing incidence
    a = np.exp(-(2 * np.pi * k * 1.2 / 2) ** 2)
    f = (np.exp(2j * np.pi * np.outer(x, k)) * (a * wt)) @ np.exp(2j * np.pi * np.outer(np.sqrt(1 - k ** 2), z))
    f = f / np.sqrt((np.abs(f) ** 2).max(0))             # each column over its own maximum: the fronts show far from the waist too
    return mapped(f.real ** 2, "inferno", .7)


def hermite_gauss(n, u):
    return sp.eval_hermite(n, np.sqrt(2) * u) * np.exp(-u ** 2) / np.sqrt(2.0 ** n * sp.factorial(n)) * (2 / np.pi) ** .25


@picture("modes-hermite-gauss")
def hermite_family(w=1080, h=714):
    """Modes 0 to 3 to the right and 0 to 2 upwards, modulus of the field, same waist, each over its maximum."""
    pw, ph = (w - 18) // 4, (h - 12) // 3
    x, y = grid(pw, ph, 5.6)
    return tiles([mapped(np.abs(hermite_gauss(n, x) * hermite_gauss(m, y)), "inferno") for m in (2, 1, 0) for n in range(4)], 4)


@picture("modes-laguerre-gauss")
def laguerre_family(w=1080, h=714):
    """Azimuthal order 0, 1, 2, 4 to the right, radial order 0 to 2 upwards, cosine family, modulus of the field, same waist."""
    pw, ph = (w - 18) // 4, (h - 12) // 3
    x, y = grid(pw, ph, 7.7)
    r, t = np.hypot(x, y), np.arctan2(y, x)
    out = []
    for p in (2, 1, 0):
        for m in (0, 1, 2, 4):
            f = (np.sqrt(2) * r) ** m * sp.eval_genlaguerre(p, m, 2 * r ** 2) * np.exp(-r ** 2) * np.cos(m * t)
            out.append(mapped(np.abs(f), "magma"))
    return tiles(out, 4)


@picture("modes-hermite-gauss--champ")
def hermite_family_field(w=1080, h=714):
    """The same twelve modes at the waist, the real field with its sign."""
    pw, ph = (w - 18) // 4, (h - 12) // 3
    x, y = grid(pw, ph, 5.6)
    return tiles([signed(hermite_gauss(n, x) * hermite_gauss(m, y)) for m in (2, 1, 0) for n in range(4)], 4)


@picture("modes-hermite-gauss--phase")
def hermite_family_phase(w=1080, h=714):
    """The same twelve modes three Rayleigh lengths after the waist, drawn at the scale of the beam there: the fronts are spheres, so the phase
    k r^2 / 2R = (z / zR) r^2 / w^2 grows outwards; phase counted from the axis, Gouy phase left out."""
    pw, ph = (w - 18) // 4, (h - 12) // 3
    x, y = grid(pw, ph, 5.6)
    front = np.exp(-1j * 3.0 * (x ** 2 + y ** 2))        # convention exp(j(wt - kz)); x and y in units of w(z)
    return tiles([complex_colours(hermite_gauss(n, x) * hermite_gauss(m, y) * front) for m in (2, 1, 0) for n in range(4)], 4)


def laguerre_gauss(p, m, r):
    return (np.sqrt(2) * r) ** m * sp.eval_genlaguerre(p, m, 2 * r ** 2) * np.exp(-r ** 2)


@picture("modes-laguerre-gauss--champ")
def laguerre_family_field(w=1080, h=714):
    """The same twelve modes, cosine family, the real field with its sign."""
    pw, ph = (w - 18) // 4, (h - 12) // 3
    x, y = grid(pw, ph, 7.7)
    r, t = np.hypot(x, y), np.arctan2(y, x)
    return tiles([signed(laguerre_gauss(p, m, r) * np.cos(m * t)) for p in (2, 1, 0) for m in (0, 1, 2, 4)], 4)


@picture("modes-laguerre-gauss--phase")
def laguerre_family_phase(w=1080, h=714):
    """The same indices, family in exp(i l theta): the petals become rings, the phase turns l times around the axis."""
    pw, ph = (w - 18) // 4, (h - 12) // 3
    x, y = grid(pw, ph, 7.7)
    r, t = np.hypot(x, y), np.arctan2(y, x)
    return tiles([complex_colours(laguerre_gauss(p, m, r) * np.exp(1j * m * t)) for p in (2, 1, 0) for m in (0, 1, 2, 4)], 4)


@check("modes-laguerre-gauss--phase")
def _twist_check():
    a = np.linspace(-np.pi, np.pi, 2001)
    return [(f"turns of the phase around the axis, l = {m}", np.unwrap(np.angle(laguerre_gauss(0, m, 1.0) * np.exp(1j * m * a)))[[0, -1]] @ [-1, 1] / (2 * np.pi) - m, 1e-9) for m in (0, 1, 2, 4)]


@picture("faisceau-gaussien-col--phase")
def gaussian_waist_phase(w=1080, h=600):
    """The beam of faisceau-gaussien-col, complex field: hue the phase, lightness the modulus, each column over its own maximum."""
    x, z = grid(w, h, 45.0)
    x, z = z[:, 0], x[0]
    k, wt = gauss(-2 * np.pi, 2 * np.pi, 1600)
    k = np.sin(k / 4)
    a = np.exp(-(2 * np.pi * k * 1.2 / 2) ** 2)
    f = (np.exp(2j * np.pi * np.outer(x, k)) * (a * wt)) @ np.exp(-2j * np.pi * np.outer(np.sqrt(1 - k ** 2), z))
    return complex_colours(f / np.abs(f).max(0), 1.0)


def vortex_and(phase, w, h):
    """Beam whose phase turns three times around its axis, added to a wide beam of phase `phase`(x, r): irradiance. Lengths in beam radii, 5.6 wide."""
    x, y = grid(w, h, 5.6)
    r, t = np.hypot(x, y), np.arctan2(y, x)
    f = r ** 3 * np.exp(-r ** 2) * np.exp(3j * t)
    f /= 1.5 ** 1.5 * np.exp(-1.5)                       # its maximum, at r^2 = 3/2
    return mapped(np.abs(f + .9 * np.exp(-(r / 2.4) ** 2 + 1j * phase(x, r))) ** 2, "magma", .8, 2.6)


@picture("tourbillon-optique")
def optical_vortex(w=1080, h=1080):
    """Beam whose phase turns three times around its axis, added to a spherical wave: a spiral with three arms."""
    return vortex_and(lambda x, r: 4.2 * r ** 2, w, h)


@picture("fourche-de-franges")
def vortex_fork(w=1080, h=1080):
    """Beam whose phase turns three times around its axis, added to a tilted plane wave: straight fringes, three more above than below."""
    return vortex_and(lambda x, r: 17 * x, w, h)


def lp_modes(v):
    """Guided LP modes of a step-index fibre: list of (l, m, u, w)."""
    from scipy.optimize import brentq
    out = []
    for l in range(12):
        def g(u):
            q = np.sqrt(v * v - u * u)
            return u * sp.jv(l + 1, u) * sp.kve(l, q) - q * sp.kve(l + 1, q) * sp.jv(l, u)
        us = np.linspace(1e-6, v * (1 - 1e-9), 4000)
        gs = np.array([g(u) for u in us])
        roots = [brentq(g, a, b, xtol=1e-13) for a, b, c, d in zip(us, us[1:], gs, gs[1:]) if c * d < 0]
        roots = [u for u in roots if u > 1e-3]
        for m, u in enumerate(roots, 1):
            out.append((l, m, u, np.sqrt(v * v - u * u)))
    return sorted(out, key=lambda q: q[2])


def lp_field(l, u, q, r, t):
    core = sp.jv(l, u * np.minimum(r, 1)) / sp.jv(l, u)
    clad = sp.kve(l, q * np.maximum(r, 1)) / sp.kve(l, q) * np.exp(-q * (np.maximum(r, 1) - 1))
    return np.where(r <= 1, core, clad) * np.cos(l * t)


def _fibre_views(colours, w, h):
    """Nine panels, `colours`(l, field of the cosine family, its radial part, angle) for each guided mode; panels 3.8 core radii wide."""
    modes = lp_modes(7.5)
    assert len(modes) == 9, modes
    pw, ph = (w - 12) // 3, (h - 12) // 3
    x, y = grid(pw, ph, 3.8)
    r, t = np.hypot(x, y), np.arctan2(y, x)
    out = []
    for l, m, u, q in modes:
        sign = np.sign(sp.jv(l, u))                     # the lobe nearest to the axis, on the right, is positive
        out.append(colours(l, sign * lp_field(l, u, q, r, t), sign * lp_field(l, u, q, r, 0 * t), t))
    return tiles(out, 3)


@picture("modes-lp-fibre")
def fibre_modes(w=1080, h=1080):
    """The nine LP modes guided by a step-index fibre of normalised frequency 7.5: irradiance to the power 0.75."""
    return _fibre_views(lambda l, f, radial, t: mapped(np.abs(f), "inferno", 1.5), w, h)


@picture("modes-lp-fibre--champ")
def fibre_modes_field(w=1080, h=1080):
    """The same nine modes, the real field with its sign, cosine family."""
    return _fibre_views(lambda l, f, radial, t: signed(f), w, h)


@picture("modes-lp-fibre--phase")
def fibre_modes_phase(w=1080, h=1080):
    """The same nine modes, family in exp(i l theta): what a fibre carries when two orientations of a mode travel in quadrature."""
    return _fibre_views(lambda l, f, radial, t: complex_colours(radial * np.exp(1j * l * t)), w, h)


@check("modes-lp-fibre")
def _lp_check():
    v = 7.5
    worst = 0
    for l, m, u, q in lp_modes(v):
        f = lambda s: float(lp_field(l, u, q, np.array([s]), np.array([0.0]))[0])
        a, b = (f(1) - f(1 - 1e-6)) / 1e-6, (f(1 + 1e-6) - f(1)) / 1e-6
        worst = max(worst, abs(a - b) / max(abs(a), 1))
    return [("slope continuous at the edge of the core, worst mode", worst, 1e-3), ("number of LP modes below V = 7.5, 9 expected", len(lp_modes(v)) - 9, 0)]


def ring_light(l, z=6.0, radius=12.0, lam=1.55, far=36.0, turns=1440):
    """Light that a ring sends out: radial dipoles of amplitude cos(l phi), exact field of each one, lengths in um. Upward energy flux at the
    height z: a cos^2(l phi) + b sin^2(l phi). Returns the distances to the axis, a and b."""
    k, rho, f = 2 * np.pi / lam, np.linspace(0, far, 2400), np.arange(turns) * 2 * np.pi / turns
    def field(angle):                                    # radial and azimuthal parts of E and H on the half-line at this angle
        c, s = np.cos(angle), np.sin(angle)
        x, y = rho[:, None] * c - radius * np.cos(f), rho[:, None] * s - radius * np.sin(f)
        d = np.sqrt(x * x + y * y + z * z)
        px, py, kd = np.cos(l * f) * np.cos(f), np.cos(l * f) * np.sin(f), k * d
        along, g = (x * px + y * py) / d ** 2 * (-1 - 3j / kd + 3 / kd ** 2), np.exp(1j * kd) / d
        ex, ey = (g * ((1 + 1j / kd - 1 / kd ** 2) * px + along * x)).sum(1), (g * ((1 + 1j / kd - 1 / kd ** 2) * py + along * y)).sum(1)
        g = g * (1 + 1j / kd) * z / d
        hx, hy = -(g * py).sum(1), (g * px).sum(1)
        return ex * c + ey * s, ey * c - ex * s, hx * c + hy * s, hy * c - hx * s
    er, _, _, hf = field(0.0)
    _, ef, hr, _ = field(np.pi / 2 / l)
    return rho, (er * hf.conj()).real, -(ef * hr.conj()).real


def petals(l, w, h):
    rho, a, b = ring_light(l)
    x, y = grid(w, h, 46.0)
    r, t = np.hypot(x, y), np.arctan2(y, x)
    return mapped(np.interp(r, rho, a) * np.cos(l * t) ** 2 + np.interp(r, rho, b) * np.sin(l * t) ** 2, "orchidee", .75)


@picture("petales-de-lumiere")
def ten_petals(w=1080, h=1080):
    """Light above a ring 12 um in radius that sends out two twisted waves, l = 5 and -5, 1.55 um: ten petals, 6 um above it, 46 um wide."""
    return petals(5, w, h)


@picture("petales-de-lumiere--l2")
def four_petals(w=1080, h=1080):
    """The same ring, l = 2 and -2: four petals."""
    return petals(2, w, h)


@picture("petales-de-lumiere--l10")
def twenty_petals(w=1080, h=1080):
    """The same ring, l = 10 and -10: twenty petals."""
    return petals(10, w, h)


@picture("petales-de-lumiere--l20")
def forty_petals(w=1080, h=1080):
    """The same ring, l = 20 and -20: forty petals."""
    return petals(20, w, h)


@check("petales-de-lumiere")
def _petal_check():
    # Twice the dipoles; then the energy: the flux through two planes, one above the other, is the same.
    rho, a, b = ring_light(5)
    _, c, d = ring_light(5, turns=2880)
    flux = lambda v: ((v[1] + v[2]) * v[0]).sum()
    near, high = ring_light(5, 3.0, far=400.0), ring_light(5, 6.0, far=400.0)
    return [("twice the dipoles, relative change", max(np.abs(c / 4 - a).max(), np.abs(d / 4 - b).max()) / a.max(), 1e-9),
            ("energy flux through the planes at 3 and 6 um, relative difference", flux(near) / flux(high) - 1, 2e-2)]


# ---------------------------------------------------------------- polarisation

def polarisation_walk(steps=8000, spread=1.5e-4, seed=5):
    """State of polarisation on the Poincare sphere, one row per step: each step turns the sphere by 2 |a| around the vector a, three Gaussian
    components of variance `spread` (Czegledi et al., 2016, equations 9, 13 and 15)."""
    turn = np.random.default_rng(seed).normal(0, np.sqrt(spread), (steps, 3))
    out = np.empty((steps + 1, 3))
    out[0] = p = np.array([0.0, 0.0, 1.0])
    for k, a in enumerate(turn):
        t = np.sqrt(a @ a)
        c = np.cross(a / t, p)
        p = p + np.sin(2 * t) * c + (1 - np.cos(2 * t)) * np.cross(a / t, c)
        out[k + 1] = p
    return out


@picture("marche-de-la-polarisation")
def polarisation_drift(w=1080, h=1080):
    """Polarisation at the end of a long fibre, drifting at random on the Poincare sphere from the north pole: 8 000 steps, colour: time."""
    p = polarisation_walk()
    for _ in range(3):                                   # corners rounded, within a quarter of a step
        p = np.stack([.75 * p[:-1] + .25 * p[1:], .25 * p[:-1] + .75 * p[1:]], 1).reshape(-1, 3)
    cam = style.camera((3.2, 2.2, 1.7), (0, 0, 0), 33, w, h)
    c, d, fine = style.Canvas(cam), cam.d, w / 1080
    f = np.linspace(0, 2 * np.pi, 721)
    net = [np.stack([np.sin(f) * np.cos(a), np.sin(f) * np.sin(a), np.cos(f)], -1) for a in np.arange(9) * np.pi / 9]
    net += [np.stack([np.sin(a) * np.cos(f), np.sin(a) * np.sin(f), 0 * f + np.cos(a)], -1) for a in np.arange(1, 9) * np.pi / 9]
    c.threads(np.array(net), style.glow(.32, "feu") * .22, 1.0 * fine, near=d - 1, far=d + 1, least=.25)
    q, z = cam.see(p)                                    # the walk: Gaussian points .3 apart on the canvas, no joints
    q, r = q * c.k, 1.2 * fine * c.k / 2 ** .5
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
    t = np.arange(0, s[-1], .3)
    x, y, z, age = (np.interp(t, s, v) for v in (*q.T, z, np.linspace(.22, .98, len(p))))
    light = style.glow(age, "feu") * style.fade(z, d - .9, d + .6, .1)[:, None] * .3 * (2 * np.pi) ** .5 * r
    for i in range(3):
        c.light[..., i] += gaussian_filter(splat(x, y, c.k * w, c.k * h, light[:, i]), r)
    return (style.finish(c.picture(1.6, .1, 9 * fine)) * 255 + .5).astype(np.uint8)


@check("marche-de-la-polarisation")
def _walk_check():
    p = polarisation_walk()
    # Mean over many walks of the third coordinate: each step multiplies it by <1 - (1 - cos 2t)(1 - n^2)>, near exp(-4 spread).
    end = np.mean([polarisation_walk(400, 1e-3, k)[-1, 2] for k in range(400)])
    return [("distance to the sphere", np.abs(np.linalg.norm(p, axis=1) - 1).max(), 1e-10), ("mean drift after 400 steps against exp(-4 k s^2)", end - np.exp(-1.6), .08)]


# ---------------------------------------------------------------- guided optics

def propagate(a, x, z, index, n0, lam, steps, keep, edge=.12):
    """Paraxial split-step propagation in one transverse dimension. `index(z)`: departure of the index from n0, on x.
    Returns |A|^2, one column per kept distance, and the power at each of them. Absorbing borders of relative width `edge`."""
    k0 = 2 * np.pi / lam
    kx = 2 * np.pi * np.fft.fftfreq(x.size, x[1] - x[0])
    dz = z / (steps * keep)
    half = np.exp(-1j * kx ** 2 / (2 * k0 * n0) * dz / 2)
    s = (np.abs(x) - np.abs(x).max() * (1 - edge)) / (np.abs(x).max() * edge)
    soft = np.exp(-np.clip(s, 0, 1) ** 2 * dz / z * 400) if edge else 1.0
    out, a = np.empty((x.size, keep)), a.astype(complex)
    for c in range(keep):
        out[:, c] = np.abs(a) ** 2
        for i in range(steps):
            a = np.fft.ifft(np.fft.fft(a) * half)
            a = a * np.exp(1j * k0 * dz * index((c * steps + i + .5) * dz)) * soft
            a = np.fft.ifft(np.fft.fft(a) * half)
    return out, out.sum(0) * (x[1] - x[0])


def slab_mode(x, dn, n0, lam):
    """Fundamental mode of an index profile, finite differences, and its effective index departure."""
    from scipy.linalg import eigh_tridiagonal
    k0, d = 2 * np.pi / lam, x[1] - x[0]
    val, vec = eigh_tridiagonal(k0 * dn - 1 / (k0 * n0 * d ** 2), np.full(x.size - 1, 1 / (2 * k0 * n0 * d ** 2)), select="i",
                                select_range=(x.size - 1, x.size - 1))
    v = vec[:, 0] * np.sign(vec[:, 0].sum())
    return v / np.sqrt((v ** 2).sum() * d), val[0] / k0


def smooth_box(u, width, soft):
    return .5 * (np.tanh((u + width / 2) / soft) - np.tanh((u - width / 2) / soft))


def coupler_index(x, z, length=30e-3, dn=5e-3, core=6e-6, near=11.5e-6, far=36e-6):
    """Two identical guides that come close, run side by side, then part."""
    bend = 6e-3
    t = np.clip(min(z, length - z) / bend, 0, 1)
    gap = far + (near - far) * (t - np.sin(2 * np.pi * t) / (2 * np.pi))
    return dn * (smooth_box(x - gap / 2, core, .5e-6) + smooth_box(x + gap / 2, core, .5e-6))


def coupler(steps=24, nx=1024, keep=540):
    x = (np.arange(nx) - nx / 2) * 130e-6 / nx
    lam, n0 = 1.55e-6, 1.444
    one = 5e-3 * smooth_box(x - 18e-6, 6e-6, .5e-6)
    a, _ = slab_mode(x, one, n0, lam)
    return x, *propagate(a, x, 30e-3, lambda z: coupler_index(x, z), n0, lam, steps, keep)


@picture("coupleur-de-guides")
def waveguide_coupler(w=1080, h=620):
    """Two single-mode guides, 6 um wide, index step 0.005, 1.55 um, 11.5 um apart in the middle: 30 mm to the right, 62 um high."""
    x, i, _ = coupler()
    want = ((h - 1) / 2 - np.arange(h)) / h * 62e-6
    i = np.stack([np.interp(want, x, i[:, c]) for c in range(i.shape[1])], 1)
    return mapped(np.asarray(Image.fromarray(i.astype(np.float32)).resize((w, h), Image.BICUBIC)), "inferno", .6)


@check("coupleur-de-guides")
def _coupler_check():
    x, a, p = coupler(24, 1024, 540)
    _, b, q = coupler(48, 1024, 540)
    _, c, _ = coupler(24, 2048, 540)
    c = c[::2]
    lam, n0 = 1.55e-6, 1.444
    left = a[x < 0].sum(0) / a.sum(0)
    return [("power kept, both guides, relative loss", 1 - p[-1] / p[0], 2e-2), ("step halved, relative change", np.abs(a - b).max() / a.max(), 1e-2),
            ("mesh halved, relative change", np.abs(a - c).max() / a.max(), 2e-2)]


ARRAY = dict(n0=1.45, dn=1.5e-3, core=5e-6, pitch=11e-6, lam=1.0e-6)


def array_run(guides, z, ramp, start, steps, keep, nx):
    """Array of identical guides, index ramp `ramp` per guide, light sent into the guides with the amplitudes `start(n)`."""
    p = ARRAY
    x = (np.arange(nx) - nx / 2) * (guides + 6) * p["pitch"] / nx
    d = x[:, None] - (np.arange(guides) - guides // 2) * p["pitch"]
    dn = (p["dn"] * smooth_box(d, p["core"], .5e-6)).sum(1)
    one, _ = slab_mode(x, p["dn"] * smooth_box(x, p["core"], .5e-6), p["n0"], p["lam"])
    a = sum(start(n) * np.interp(x - n * p["pitch"], x, one, 0, 0) for n in range(-(guides // 2), guides // 2 + 1) if abs(start(n)) > 1e-6)
    tilt = ramp * x / p["pitch"] * (np.abs(x) < guides / 2 * p["pitch"])
    return x, *propagate(a, x, z, lambda s: dn + tilt, p["n0"], p["lam"], steps, keep, .05)


@picture("diffraction-discrete")
def discrete_diffraction(w=1080, h=720):
    """Forty-one coupled guides, 11 um apart, light sent into the middle one alone, 1 um, 15 mm to the right."""
    x, i, _ = array_run(41, 15e-3, 0, lambda n: float(n == 0), 12, 540, 2048)
    want = ((h - 1) / 2 - np.arange(h)) / h * 37 * ARRAY["pitch"]
    i = np.stack([np.interp(want, x, i[:, c]) for c in range(i.shape[1])], 1)
    return mapped(np.asarray(Image.fromarray(i.astype(np.float32)).resize((w, h), Image.BICUBIC)), "inferno", .5, i.max() * .3)


@picture("oscillations-de-bloch-lumiere")
def bloch_oscillations(w=1080, h=720):
    """Same array with an index ramp: the beam swings instead of falling towards the high index. Two and a half periods."""
    x, i, _ = array_run(41, 85e-3, 3.6e-5, lambda n: np.exp(-((n + 6) / 3.0) ** 2), 64, 540, 1024)
    want = ((h - 1) / 2 - np.arange(h)) / h * 33 * ARRAY["pitch"]
    i = np.stack([np.interp(want, x, i[:, c]) for c in range(i.shape[1])], 1)
    return mapped(np.asarray(Image.fromarray(i.astype(np.float32)).resize((w, h), Image.BICUBIC)), "inferno", .6)


@check("diffraction-discrete")
def _array_check():
    from scipy.optimize import least_squares
    x, a, p = array_run(41, 16e-3, 0, lambda n: float(n == 0), 24, 200, 2048)
    _, b, _ = array_run(41, 16e-3, 0, lambda n: float(n == 0), 48, 200, 2048)
    _, c, _ = array_run(41, 16e-3, 0, lambda n: float(n == 0), 24, 200, 4096)
    n = np.arange(-20, 21)
    lab = np.round(x / ARRAY["pitch"])
    share = np.array([a[lab == k].sum(0) for k in n]) / a.sum(0)
    z = np.arange(200) / 200
    fit = least_squares(lambda q: (sp.jv(n[:, None], q[0] * z) ** 2 - share).ravel(), [12.0])
    return [("power kept", 1 - p[-1] / p[0], 1e-2), ("step halved", np.abs(a - b).max() / a.max(), 1e-2), ("mesh halved", np.abs(a - c[::2]).max() / a.max(), 1e-2),
            ("largest gap to the coupled-mode law J_n(2Cz)^2", np.abs(sp.jv(n[:, None], fit.x[0] * z) ** 2 - share)[:, 20:].max(), .08)]


def helmholtz(eps, cell, lam, source, pml=16):
    """Field Ez in a plane: (Laplacian + k0^2 eps) E = source, five-point differences, absorbing layers by complex stretching, direct solver."""
    from scipy.sparse import diags, identity, kron
    from scipy.sparse.linalg import splu
    k0 = 2 * np.pi / lam
    def axis(n):
        def s(pos):
            depth = np.clip(np.maximum(pml - pos, pos - (n - 1 - pml)) / pml, 0, None)
            return 1 + 1j * 12.0 * depth ** 2 * 3 * lam / (2 * np.pi * pml * cell) / 2
        i = np.arange(n)
        mid, up, dn = 1 / s(i), 1 / s(i + .5), 1 / s(i - .5)
        return diags([mid[1:] * dn[1:], -mid * (up + dn), mid[:-1] * up[:-1]], [-1, 0, 1]) / cell ** 2
    ny, nx = eps.shape
    m = kron(identity(ny), axis(nx)) + kron(axis(ny), identity(nx)) + diags(k0 ** 2 * eps.ravel())
    return splu(m.tocsc(), permc_spec="COLAMD", options=dict(SymmetricMode=False)).solve(source.ravel().astype(complex)).reshape(ny, nx)


@picture("double-prisme-tunnel")
def frustrated_reflection(w=1080, h=720, gap=.32):
    """Two glass prisms, index 1.5, parted by a gap of 0.32 wavelength: beam at 45 degrees, beyond the critical angle of 41.8, electric field
    normal to the picture. Exact plane-wave sum, three layers. Square of the field at one instant, picture 36 wavelengths wide."""
    f, _ = tunnel_field(w, h, gap)
    return mapped(f.real ** 2, "inferno", .62, (np.abs(f) ** 2).max() * .62)


def tunnel_field(w, h, gap, waist=3.2, n=1.5, width=36.0):
    x, y = grid(w, h, width)
    x, y = x[0], y[:, 0] + gap / 2                       # gap between y = 0 and y = gap; the beam comes from below
    k = 2 * np.pi * n
    kc = k * np.sin(np.pi / 4)
    q, wt = gauss(-1, 1, 1200)
    span = min(k - kc, 5.0 / waist) * .999
    kx, wt = kc + q * span, wt * span
    kz = np.sqrt(k ** 2 - kx ** 2)
    kg = np.sqrt((2 * np.pi) ** 2 - kx ** 2 + 0j)
    # Gaussian amplitude across the beam: angle measured from the axis at 45 degrees.
    across = (kx - kz) / np.sqrt(2)
    a = np.exp(-(across * waist / 2) ** 2) * (1 + kx / kz) / np.sqrt(2) * wt
    r01, t01, t10 = (kz - kg) / (kz + kg), 2 * kz / (kz + kg), 2 * kg / (kz + kg)
    p = np.exp(1j * kg * gap)
    den = 1 - r01 ** 2 * p ** 2
    refl, trans = r01 * (1 - p ** 2) / den, t01 * t10 * p / den
    up, down = t01 / den, -t01 * r01 * p ** 2 / den
    yy = y[:, None]
    below, above = y <= 0, y >= gap
    mid = ~below & ~above
    f = np.empty((h, w), complex)
    e = np.exp(1j * np.outer(kx, x))
    f[below] = (np.exp(1j * yy[below] * kz) + refl * np.exp(-1j * yy[below] * kz)) * a @ e
    f[above] = trans * np.exp(1j * (yy[above] - gap) * kz) * a @ e
    f[mid] = (up * np.exp(1j * yy[mid] * kg) + down * np.exp(-1j * yy[mid] * kg)) * a @ e
    power = np.abs(a) ** 2 / wt * kz
    return f, (np.abs(refl) ** 2 * power).sum() / power.sum() + 1j * (np.abs(trans) ** 2 * power).sum() / power.sum()


@check("double-prisme-tunnel")
def _tunnel_check():
    f, s = tunnel_field(8, 40001, .32, width=8 * 1e-4)
    j = np.abs(np.diff(f[:, 4]))
    return [("reflected + transmitted power", s.real + s.imag - 1, 1e-12), ("field continuous through both faces, jump over a step", j.max() / np.abs(f).max(), 2e-3),
            ("transmitted share, for the record", s.imag, 1)]


def ring_layout(cell, nx, ny):
    """Permittivity of a ring between two straight guides, index 2 in air, 0.46 um wide."""
    x, y = (np.arange(nx) - (nx - 1) / 2) * cell, ((ny - 1) / 2 - np.arange(ny)) * cell
    x, y = np.meshgrid(x, y)
    wide, rad, slit = .46, 4.2, .2
    yg = -(rad + wide + slit)
    d = np.maximum(wide / 2 - np.abs(np.abs(y) + yg), wide / 2 - np.abs(np.hypot(x, y) - rad))
    fill = np.clip(d / cell + .5, 0, 1)
    return 1 + 3 * fill, x, y, yg, wide


def ring_field(lam, cell=.036):
    nx, ny = int(round(18.6 / cell)), int(round(12.8 / cell))
    eps, x, y, yg, wide = ring_layout(cell, nx, ny)
    # Light launched in the guide by a sheet carrying the transverse profile of its mode.
    col = 22
    src = np.zeros((ny, nx))
    from scipy.linalg import eigh_tridiagonal
    k0 = 2 * np.pi / lam
    near = np.abs(y[:, 0] - yg) < 1.2
    prof = 1 + 3 * np.clip((wide / 2 - np.abs(y[:, 0] - yg)) / cell + .5, 0, 1)
    val, vec = eigh_tridiagonal(k0 ** 2 * prof - 2 / cell ** 2, np.full(ny - 1, 1 / cell ** 2), select="i", select_range=(ny - 1, ny - 1))
    src[:, col] = np.abs(vec[:, 0])
    f = helmholtz(eps, cell, lam, src)
    mode = np.abs(vec[:, 0])
    beta = np.sqrt(val[0])
    # Shares of the incoming power: straight on, and sent back by the ring in the other guide.
    # Forward and backward waves in the entrance guide, separated between two sections.
    c1, c2 = mode @ f[:, col + 40], mode @ f[:, col + 48]
    ph = np.exp(1j * 2 / cell * np.arcsin(beta * cell / 2) * 8 * cell)
    fwd = abs((c2 - c1 / ph) / (ph - 1 / ph))
    return f, eps, abs(mode @ f[:, nx - 24]) / fwd, abs(mode[::-1] @ f[:, col + 4]) / fwd


@picture("anneau-resonant")
def ring_resonator(w=1080, h=744, lam=1.5265):
    """Ring of 4.2 um in radius between two guides, index 2 in air, 0.46 um wide, two-dimensional Helmholtz equation, at resonance."""
    f, eps, *_ = ring_field(lam)
    a = np.asarray(Image.fromarray((np.abs(f) ** 2).astype(np.float32)).resize((w, h), Image.BICUBIC))
    return mapped(a, "inferno", .5)


def crystal_field(freq, res=22):
    """Square lattice of rods (index 3.4, radius 0.18 period) with one row removed, turning a corner. Light at `freq` periods per wavelength.
    Unit of length: the period."""
    cell = 1 / res
    cols, rows = 23, 15
    nx, ny = cols * res, rows * res
    x, y = np.meshgrid((np.arange(nx) + .5) * cell, (np.arange(ny) + .5) * cell)
    i, j = np.floor(x).astype(int), np.floor(y).astype(int)      # column from the left, row from the top
    r = np.hypot(x - i - .5, y - j - .5)
    rod = np.clip((.18 - r) / cell + .5, 0, 1)
    row, col = 11, 15                                            # the guide: along a row, then up a column
    free = ((j == row) & (i <= col)) | ((i == col) & (j <= row))
    eps = 1 + (3.4 ** 2 - 1) * np.where(free, 0, rod)
    src = np.where((j == row) & (np.abs(x - 1.5) < cell * .6), np.cos(np.pi * (y - row - .5)), 0.0)
    f = helmholtz(eps, cell, 1 / freq, src, pml=res)
    return f, eps, res


@picture("cristal-photonique")
def photonic_crystal(w=1080, h=711, freq=.38):
    """Light turning a corner in a photonic crystal. Two-dimensional Helmholtz equation, electric field along the rods, square of the field at
    one instant; rods in grey. Outer period, where the light is absorbed, cut off."""
    f, eps, res = crystal_field(freq)
    c = int(res * 1.6)
    f, eps = f[c // 2:-c // 4 or None, c:-c // 4], eps[c // 2:-c // 4 or None, c:-c // 4]
    f = f * np.exp(-1j * np.angle((f ** 2).sum()) / 2 + .3j)
    big = lambda a: np.asarray(Image.fromarray(a.astype(np.float32)).resize((w, int(round(w * a.shape[0] / a.shape[1]))), Image.BICUBIC))
    v = mapped(big(f.real) ** 2, "inferno", .55).astype(float)
    rods = (big(eps) - 1) / (3.4 ** 2 - 1)
    return np.clip(v + np.clip(rods, 0, 1)[..., None] * np.array([64, 61, 63]) * (1 - v / 255), 0, 255).astype(np.uint8)


def holey_mode(n=300, cell=.2, pitch=9.0, hole=4.4, lam=1.03, rings=3, silica=1.450):
    """Fundamental mode of a silica fibre whose cladding is a triangular lattice of air holes, scalar approximation, lengths in um."""
    from scipy.sparse import diags, identity, kron
    from scipy.sparse.linalg import eigsh
    nx, ny = n, int(n * .75)
    x, y = np.meshgrid((np.arange(nx) - (nx - 1) / 2) * cell, (np.arange(ny) - (ny - 1) / 2) * cell)
    air = np.zeros_like(x)
    for q in range(-rings, rings + 1):
        for r in range(-rings, rings + 1):
            if 0 < max(abs(q), abs(r), abs(q + r)) <= rings:
                air = np.maximum(air, np.clip((hole / 2 - np.hypot(x - pitch * (q + r / 2), y - pitch * np.sqrt(3) / 2 * r)) / cell + .5, 0, 1))
    eps = silica ** 2 + (1 - silica ** 2) * air
    k0 = 2 * np.pi / lam
    lap = lambda m: diags([1, -2, 1], [-1, 0, 1], shape=(m, m)) / cell ** 2
    a = kron(identity(ny), lap(nx)) + kron(lap(ny), identity(nx)) + diags(k0 ** 2 * eps.ravel())
    val, vec = eigsh(a.tocsc(), k=1, sigma=(k0 * silica) ** 2, which="LM")
    return vec[:, 0].reshape(ny, nx), np.sqrt(val[0]) / k0, air


@picture("fibre-microstructuree")
def holey_fibre(w=1080, h=810):
    """Mode of a fibre guided by air holes 4.4 um across, 9 um apart, silica, 1.03 um: irradiance over five and a half decades. Holes ringed."""
    f, _, air = holey_mode()
    big = lambda a: np.asarray(Image.fromarray(a.astype(np.float32)).resize((w, h), Image.BICUBIC))
    i = big(f) ** 2
    v = mapped(np.log10(np.maximum(i / i.max(), 1e-9)), "inferno", 1.0, 0, -5.6).astype(float)
    e = big(air)
    edge = np.clip((np.exp(-((e - .5) / .3) ** 2) - .07) / .93, 0, 1)[..., None]
    return np.clip(v + edge * 130 * (1 - v / 255), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- nonlinear optics

def schroedinger(a, t, sign, z, steps, keep, power=1.0):
    """Normalised equation i A_z = sign/2 A_tt - |A|^2 A, `sign` = -1 where solitons exist. Symmetrical split step, fourth order (Yoshida)."""
    w2 = (2 * np.pi * np.fft.fftfreq(t.size, t[1] - t[0])) ** 2
    dz = z / (steps * (keep - 1))
    c = 1 / (2 - 2 ** (1 / 3))
    out, a = np.empty((keep, t.size), complex), a.astype(complex)
    out[0] = a
    parts = [(q, np.exp(1j * sign / 2 * w2 * q * dz / 2)) for q in (c, 1 - 2 * c, c)]
    for k in range(1, keep):
        for _ in range(steps):
            for q, lin in parts:
                a = np.fft.ifft(np.fft.fft(a) * lin)
                a = a * np.exp(1j * np.abs(a) ** 2 * q * dz)
                a = np.fft.ifft(np.fft.fft(a) * lin)
        out[k] = a
    return out


def frame(values, w, h):
    """Resize a map of floating-point values to w x h."""
    return np.asarray(Image.fromarray(np.asarray(values, np.float32)).resize((w, h), Image.BICUBIC))


@picture("soliton-ordre-trois")
def third_soliton(w=1080, h=720):
    """Input 3 sech(T): one soliton period to the right (z = pi/2 dispersion lengths), time upwards from -2.6 to 2.6 T0."""
    t = (np.arange(2048) - 1024) * 24 / 2048
    a = np.abs(schroedinger(3 / np.cosh(t), t, -1, np.pi / 2, 40, 361)) ** 2
    a = a[:, np.abs(t) < 2.6].T
    return mapped(frame(a, w, h), "orchidee", .75)


@check("soliton-ordre-trois")
def _soliton_check():
    t = (np.arange(2048) - 1024) * 24 / 2048
    a = schroedinger(3 / np.cosh(t), t, -1, np.pi / 2, 40, 91)
    b = schroedinger(3 / np.cosh(t), t, -1, np.pi / 2, 80, 91)
    e = (np.abs(a) ** 2).sum(1)
    two = schroedinger(2 / np.cosh(t), t, -1, np.pi / 4, 40, 91)[-1]
    return [("energy kept", np.abs(e / e[0] - 1).max(), 1e-10), ("step halved", np.abs(a - b).max() / 3, 1e-4),
            ("input found again after one period", np.abs(np.abs(a[-1]) - 3 / np.cosh(t)).max() / 3, 1e-3),
            ("order 2, peak power at half period against 16", (np.abs(two) ** 2).max() / 16 - 1, 1e-3)]


@picture("collision-de-solitons")
def soliton_collision(w=1080, h=720):
    """Three solitons of different heights and speeds: 12 dispersion lengths to the right, time upwards over 30 T0."""
    t = (np.arange(2048) - 1024) * 60 / 2048
    a = sum(q / np.cosh(q * (t - s)) * np.exp(1j * v * t) for q, s, v in ((1.5, -9.0, 1.5), (1.1, 8.0, -1.35), (.8, 0.2, .02)))
    a = np.abs(schroedinger(a, t, -1, 12.0, 12, 541)) ** 2
    return mapped(frame(a[:, np.abs(t) < 15].T[::-1], w, h), "inferno", .5)


@picture("choc-optique")
def dispersive_shock(w=1080, h=720):
    """Normal dispersion: a strong pulse on a weak continuous background steepens, then breaks into a fan of ripples.
    Amplitude sent in 1 + 3 exp(-T^2/9), normalised equation, distance 5 to the right, time upwards over 44. Drawn: the power above that of the
    background, black where there is less."""
    t = (np.arange(4096) - 2048) * 90 / 4096
    a = np.abs(schroedinger(1 + 3.0 * np.exp(-(t / 3.0) ** 2), t, 1, 5.0, 12, 541)) ** 2
    return mapped(frame(a[:, np.abs(t) < 22].T, w, h) - 1, "feu", .5)


@picture("instabilite-de-modulation")
def modulation_instability(w=1080, h=720, seed=3):
    """Continuous wave with 0.001 % of noise in power, anomalous dispersion: 0 to 24 nonlinear lengths to the right, time upwards over 60 units.
    Drawn: the power above that of the wave sent in, black where there is less."""
    rng = np.random.default_rng(seed)
    n, m = 1024, 200
    t = np.arange(n) * 60 / n
    noise = np.zeros(n, complex)
    noise[1:m] = rng.normal(size=m - 1) + 1j * rng.normal(size=m - 1)
    noise[-m + 1:] = rng.normal(size=m - 1) + 1j * rng.normal(size=m - 1)
    noise = np.fft.ifft(noise)
    a = 1 + noise * np.sqrt(1e-5 / (np.abs(noise) ** 2).mean())
    a = np.abs(schroedinger(a, t, -1, 24.0, 16, 541)) ** 2
    return mapped(frame(a.T, w, h) - 1, "glace", .45)


@check("instabilite-de-modulation")
def _instability_check():
    # Growth of a small sideband against the theoretical gain, W sqrt(1 - W^2/4) per unit length in amplitude, at its maximum W = sqrt 2.
    n = 256
    big = 2 * np.pi / np.sqrt(2) * 4
    t = np.arange(n) * big / n
    a = schroedinger(1 + 1e-5 * np.cos(np.sqrt(2) * t), t, -1, 6.0, 40, 61)
    s = np.abs(np.fft.fft(a)[:, 4])
    e = (np.abs(a) ** 2).sum(1)
    return [("gain of the fastest sideband, 1 expected", np.log(s[50] / s[30]) / 2 - 1, 2e-2), ("energy kept", np.abs(e / e[0] - 1).max(), 1e-10)]


SC = dict(lam=835e-9, gamma=.11, peak=1e4, fwhm=50e-15, length=.15, window=12.5e-12, n=8192,
          betas=[-11.830e-27, 8.1038e-41, -9.5205e-56, 2.0737e-70, -5.3943e-85, 1.3486e-99, -2.5495e-114, 3.0524e-129, -1.7140e-144])
_RUNS = {}


def supercontinuum(keep=361, steps=16, n=None):
    """Generalised equation of a photonic-crystal fibre pumped at 835 nm, published parameters (Dudley, Genty and Coen, 2006): dispersion to
    the tenth order, Kerr effect, delayed Raman response, self-steepening. Interaction picture, fourth-order Runge-Kutta, fixed step.
    Returns the time grid, the angular frequencies, and the field at `keep` distances (time domain)."""
    p = SC
    n = n or p["n"]
    if (keep, steps, n) in _RUNS:
        return _RUNS[keep, steps, n]
    dt = p["window"] / n
    t = (np.arange(n) - n // 2) * dt
    w0 = 2 * np.pi * C0 / p["lam"]
    om = 2 * np.pi * np.fft.fftfreq(n, dt)
    t0 = p["fwhm"] / 1.7627
    # Convention exp(-i w t): inverse transform to go to the spectrum.
    spec, back = (lambda a: sfft.ifft(a) * n), (lambda a: sfft.fft(a) / n)
    lin = 1j * sum(b * om ** k / sp.factorial(k) for k, b in enumerate(p["betas"], 2))
    fr, t1, t2 = .18, 12.2e-15, 32e-15
    late = np.where(t >= 0, (t1 ** 2 + t2 ** 2) / (t1 * t2 ** 2) * np.exp(-np.maximum(t, 0) / t2) * np.sin(np.maximum(t, 0) / t1), 0)
    late = spec(np.fft.ifftshift(late)) * dt
    late /= late[0].real
    gain = 1j * p["gamma"] * np.clip(1 + om / w0, 0, None)
    def nonlin(s):
        a = back(s)
        i = np.abs(a) ** 2
        r = back(spec(i) * late).real
        return gain * spec(a * ((1 - fr) * i + fr * r))
    a = np.sqrt(p["peak"]) / np.cosh(t / t0)
    s = spec(a)
    dz = p["length"] / (steps * (keep - 1))
    half = np.exp(lin * dz / 2)
    out = np.empty((keep, n), np.complex64)
    out[0] = a
    for k in range(1, keep):
        for _ in range(steps):
            si = half * s
            k1 = half * nonlin(s) * dz
            k2 = nonlin(si + k1 / 2) * dz
            k3 = nonlin(si + k2 / 2) * dz
            k4 = nonlin(half * (si + k3)) * dz
            s = half * (si + k1 / 6 + k2 / 3 + k3 / 3) + k4 / 6
        out[k] = back(s)
    _RUNS[keep, steps, n] = t, om, out
    return t, om, out


@picture("supercontinuum")
def supercontinuum_map(w=1080, h=720):
    """Spectrum along 15 cm of fibre: 440 to 1300 nm to the right, distance downwards, spectral density over 42 dB."""
    t, om, a = supercontinuum()
    f = np.fft.fftshift(om) / 2 / np.pi + C0 / SC["lam"]
    s = np.abs(np.fft.fftshift(np.fft.ifft(a, axis=1), axes=1)) ** 2
    lam = np.linspace(440, 1300, w) * 1e-9
    s = np.stack([np.interp(C0 / lam, f, r) for r in s]) / lam ** 2
    v = 10 * np.log10(np.maximum(s / s.max(), 1e-9))
    return mapped(frame(v, w, h), "inferno", 1.0, 0, -42)


@picture("spectrogramme-supercontinuum")
def supercontinuum_gated(w=1080, h=720):
    """End of the same fibre, seen through a sliding gate of 60 fs: delay from -0.6 to 4.6 ps to the right, wavelength from 440 nm at the top
    to 1300 nm at the bottom, over 45 dB."""
    t, om, a = supercontinuum()
    a = a[-1].astype(complex)
    f = np.fft.fftshift(om) / 2 / np.pi + C0 / SC["lam"]
    lam = np.linspace(440, 1300, h) * 1e-9
    d = np.linspace(-.6e-12, 4.6e-12, w)
    out = np.empty((h, w))
    for c in range(w):
        g = np.fft.fftshift(np.abs(np.fft.ifft(a * np.exp(-2 * np.log(2) * ((t - d[c]) / 60e-15) ** 2))) ** 2)
        out[:, c] = np.interp(C0 / lam, f, g) / lam ** 2
    v = 10 * np.log10(np.maximum(out / out.max(), 1e-9))
    return mapped(v, "inferno", 1.0, 0, -45)


@check("supercontinuum")
def _supercontinuum_check():
    t, om, a = supercontinuum(31, 192)
    _, _, b = supercontinuum(31, 384)
    s = lambda v: np.abs(np.fft.ifft(v[-1].astype(complex))) ** 2
    w0 = 2 * np.pi * C0 / SC["lam"]
    count = lambda v: (np.abs(np.fft.ifft(v.astype(complex))) ** 2 / (1 + om / w0) * (1 + om / w0 > .1)).sum()
    d = 10 * np.log10(np.maximum(s(a) / s(a).max(), 1e-4) / np.maximum(s(b) / s(b).max(), 1e-4))
    return [("photon number kept, relative", count(a[-1]) / count(a[0]) - 1, 1e-3),
            ("step halved, rms change of the spectrum above -40 dB, in dB", np.sqrt((d ** 2).mean()), .5)]


@picture("cones-photons-jumeaux")
def twin_photon_cones(w=1080, h=720):
    """Parametric fluorescence of a BBO crystal, 1 mm, cut at 50 degrees, pumped at 351 nm: visible light only, in its own colours.
    Directions in air, 34 degrees wide, centred 1.8 degrees off the pump. Type II: one photon ordinary, its twin extraordinary; exact phase mismatch along the axis."""
    x, y = grid(w, h, np.radians(34.0))
    x, y = x[:h // 2] - np.radians(1.8), y[:h // 2]      # top half only: symmetrical about the plane of the optic axis
    r = np.hypot(x, y)
    sx, sy = np.sin(r) * x / np.maximum(r, 1e-12), np.sin(r) * y / np.maximum(r, 1e-12)
    no2 = lambda l: 2.7359 + .01878 / (l ** 2 - .01822) - .01354 * l ** 2       # Kato (1986), wavelength in um
    ne2 = lambda l: 2.3753 + .01224 / (l ** 2 - .01667) - .01516 * l ** 2
    th = np.radians(50.0)
    ax, az = np.sin(th), np.cos(th)                      # optic axis, in the horizontal plane
    lp, length = .351, 1000.0
    kp = 2 * np.pi / lp * (np.cos(th) ** 2 / no2(lp) + np.sin(th) ** 2 / ne2(lp)) ** -.5
    def ordinary(l, kx, ky):
        return np.sqrt(np.maximum((2 * np.pi / l) ** 2 * no2(l) - kx ** 2 - ky ** 2, 0))
    def extraordinary(l, kx, ky):
        # (k.c)^2/no^2 + (k^2 - (k.c)^2)/ne^2 = (2 pi / l)^2, quadratic in kz.
        a, b = 1 / no2(l), 1 / ne2(l)
        p = (a - b) * az ** 2 + b
        q = 2 * (a - b) * ax * az * kx
        c = (a - b) * ax ** 2 * kx ** 2 + b * (kx ** 2 + ky ** 2) - (2 * np.pi / l) ** 2
        return (-q + np.sqrt(np.maximum(q * q - 4 * p * c, 0))) / (2 * p)
    xyz = np.zeros(x.shape + (3,))
    for nm in np.arange(430.0, 731.0, 1.0):
        ls = nm * 1e-3
        li = 1 / (1 / lp - 1 / ls)
        kx, ky = 2 * np.pi / ls * sx, 2 * np.pi / ls * sy
        # Kleinman's weight: signal frequency to the fourth times idler frequency, per unit of signal frequency.
        weight = ls ** -4 / li * ls ** -2 * _CMF(nm)
        for first, second in ((ordinary, extraordinary), (extraordinary, ordinary)):
            dk = kp - first(ls, kx, ky) - second(li, -kx, -ky)
            xyz += np.sinc(dk * length / 2 / np.pi)[..., None] ** 2 * weight
    return light(np.vstack([xyz, xyz[::-1]]), 1.1 / np.percentile(xyz[..., 1], 99.5), .8)


# ---------------------------------------------------------------- spectra, cavities, signals

@picture("anneaux-fabry-perot-sodium")
def fabry_perot_rings(w=1080, h=720):
    """Yellow doublet of sodium (589.00 and 589.59 nm, intensities 2 to 1) through an etalon: mirrors 1.10 mm apart, R = 0.9, 5.6 degrees.
    Irradiance to the power 1.5."""
    x, y = grid(w, h, np.radians(5.6))
    c = np.cos(np.hypot(x, y))
    i = 0
    for lam, a in ((588.995e-9, 1.0), (589.592e-9, .5)):
        i = i + a / (1 + 4 * .9 / .1 ** 2 * np.sin(2 * np.pi * 1.10245e-3 * c / lam) ** 2)
    return laser(i, 589.2, .95, 1.5)


@picture("diagramme-de-l-oeil")
def eye_diagram(w=1080, h=720, symbols=5200, seed=2):
    """Four-level signal, raised-cosine pulses (roll-off 0.35), noise of 2.2 % rms, jitter of 1.5 % rms: traces laid over two symbols."""
    rng = np.random.default_rng(seed)
    lev = rng.integers(0, 4, symbols + 16) / 3.0
    out = np.zeros((h, w))
    t = np.linspace(-1, 1, w)
    def pulse(t, b=.35):
        d = 1 - (2 * b * t) ** 2
        return np.sinc(t) * np.where(np.abs(d) < 1e-9, np.pi / 4, np.cos(np.pi * b * t) / np.where(np.abs(d) < 1e-9, 1, d))
    for lo in range(0, symbols, 400):
        n = np.arange(lo, min(lo + 400, symbols))
        dt = rng.normal(0, .015, n.size)[:, None]
        v = sum(lev[n + 8 + k][:, None] * pulse(t[None, :] + dt - k) for k in range(-7, 8))
        # Noise of the receiver, limited to the band of the signal.
        q = rng.normal(size=(n.size, 24))
        v = v + .022 * sum(q[:, k][:, None] * np.sinc(2 * (t[None, :] - (k - 11.5) / 2 / 1.0)) for k in range(24))
        out += splat(np.broadcast_to(np.arange(w) + .5, v.shape), (1.28 - v) / 1.56 * h, w, h)
    return mapped(out, "inferno", .55, np.percentile(out, 99.7))


@picture("constellation-16-etats")
def constellation(w=1080, h=900, symbols=4_000_000, seed=4):
    """16-QAM signal received with amplifier noise alone, signal to noise 20 dB: number of symbols per pixel, logarithmic scale."""
    rng = np.random.default_rng(seed)
    a = rng.integers(0, 4, symbols) * 2 - 3 + 1j * (rng.integers(0, 4, symbols) * 2 - 3)
    a = a + np.sqrt(10 * 10 ** (-20 / 10) / 2) * (rng.normal(size=symbols) + 1j * rng.normal(size=symbols))
    fine = h / 900                                       # points per point of the published picture
    d = gaussian_filter(splat(w / 2 + a.real * h / 8.6, h / 2 - a.imag * h / 8.6, w, h), 2 * fine) * fine ** 2
    return mapped(np.log10(1 + d * 2), "orchidee")


@check("tapis-de-talbot")
def _talbot_check():
    # Fourier sum against the free-space spectrum computed on a sampled grating.
    m = 2048
    n = np.fft.fftfreq(m, 1 / m)
    c = np.where(np.abs(n) <= 60, .1 * np.sinc(.1 * n) * np.exp(-(n / 38) ** 4), 0)
    f = np.fft.ifft(c * m)
    e = (np.abs(f) ** 2).mean()
    g = np.fft.ifft(c * m * np.exp(-2j * np.pi * n ** 2 * .37))
    half = np.fft.ifft(c * m * np.exp(-2j * np.pi * n ** 2 * .5))
    return [("energy kept", (np.abs(g) ** 2).mean() / e - 1, 1e-12), ("image at half the distance, shifted by half a period", np.abs(half - np.roll(f, m // 2)).max(), 1e-12)]


@check("caustiques-piscine")
def _pool_check():
    # The rays shared between pixels: nothing lost.
    rng = np.random.default_rng(0)
    a = splat(rng.random(10000) * 50 + 5, rng.random(10000) * 50 + 5, 60, 60)
    # A slope of 0.2 against Snell's law in angles; a surface rising to the right sends the ray to the right, so a crest gathers the light.
    i = np.arctan(.2)
    return [("light kept by the sharing between pixels", a.sum() / 10000 - 1, 1e-12),
            ("refracted ray against Snell's law", refracted_shift(.2, 0.0, 1.33, 1.0)[0] - np.tan(i - np.arcsin(np.sin(i) / 1.33)), 1e-12)]


@check("oscillations-de-bloch-lumiere")
def _bloch_check():
    start = lambda n: np.exp(-((n + 6) / 3.0) ** 2)
    x, a, p = array_run(41, 85e-3, 3.6e-5, start, 64, 540, 1024)
    _, b, _ = array_run(41, 85e-3, 3.6e-5, start, 128, 540, 1024)
    _, c, _ = array_run(41, 85e-3, 3.6e-5, start, 64, 540, 2048)
    centre = (x[:, None] * a).sum(0) / a.sum(0) / ARRAY["pitch"]
    z = np.arange(540) / 540 * 85e-3
    s = np.abs(np.fft.rfft((centre - centre.mean()) * np.hanning(540), 1 << 16))
    period = 85e-3 / 540 * (1 << 16) / s.argmax()
    return [("light radiated out of the guides, taken by the borders", 1 - p[-1] / p[0], 1e-2), ("step halved", np.abs(a - b).max() / a.max(), 2e-2),
            ("mesh halved", np.abs(a - c[::2]).max() / a.max(), 2e-2), ("period against lambda / (index step per guide)", period / (ARRAY["lam"] / 3.6e-5) - 1, .03)]


@check("anneau-resonant")
def _ring_check():
    _, _, on, back = ring_field(1.5265)
    _, _, off, _ = ring_field(1.55)
    return [("light straight on + sent back, 1 expected", on ** 2 + back ** 2 - 1, 1e-2), ("light that goes straight on at resonance", on ** 2, 2e-2),
            ("light that does not go straight on, away from resonance", 1 - off ** 2, 3e-2)]


@check("cristal-photonique")
def _crystal_check():
    def through(res):
        a, _, _ = crystal_field(.38, res)
        px = np.imag(np.conj(a[:, 5 * res]) * (a[:, 5 * res + 1] - a[:, 5 * res - 1])).sum()
        r = 3 * res
        return -np.imag(np.conj(a[r]) * (a[r + 1] - a[r - 1])).sum() / px
    a, b = through(16), through(22)
    return [("power lost in the corner and the walls", 1 - b, .05), ("finer mesh, change of the power through", b - a, 2e-2)]


@check("fibre-microstructuree")
def _holey_check():
    _, a, _ = holey_mode()
    _, b, _ = holey_mode(420, .2 * 300 / 420)
    return [("finer mesh, change of the effective index", b - a, 2e-5), ("effective index below silica, difference", 1.45 - a, 2e-3)]


@check("choc-optique")
def _shock_check():
    t = (np.arange(4096) - 2048) * 90 / 4096
    f = 1 + 3.0 * np.exp(-(t / 3.0) ** 2)
    a, b = schroedinger(f, t, 1, 5.0, 60, 109), schroedinger(f, t, 1, 5.0, 120, 109)
    e = (np.abs(a) ** 2).sum(1)
    return [("energy kept", np.abs(e / e[0] - 1).max(), 1e-10), ("step halved", np.abs(a - b).max() / 4, 1e-3)]


# ---------------------------------------------------------------- run

def save(name, a, folder, most=125_000, hard=180_000):
    """WebP, at the best quality that stays under `most` bytes, and never above `hard`. The darkest values are brought to pure black."""
    im = Image.fromarray((style.finish(a / 255) * 255 + .5).astype(np.uint8))
    for q in (92, 88, 84, 80, 76, 72, 68, 64, 60, 55, 50, 45, 40):
        buf = io.BytesIO()
        im.save(buf, "WEBP", quality=q, method=6)
        if buf.tell() <= most or (q <= 60 and buf.tell() <= hard):
            break
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.webp").write_bytes(buf.getvalue())
    return q, buf.tell()


def main():
    import inspect
    import resource
    args = sys.argv[1:]
    folder, large = OUT, "--large" in args
    if large:
        args.remove("--large")
    if "--out" in args:
        i = args.index("--out")
        folder = Path(args[i + 1])
        del args[i:i + 2]
    if "--check" in args:
        args.remove("--check")
        bad = 0
        for name, f in CHECKS.items():
            if args and name not in args:
                continue
            t = time.time()
            for what, value, tol in f():
                ok = abs(value) <= tol
                bad += not ok
                print(f"{'ok ' if ok else 'BAD'} {name} : {what} = {value:.3g} (limit {tol:g})", flush=True)
            print(f"    {time.time() - t:.0f} s", flush=True)
        sys.exit(bool(bad))
    for name in args or PICTURES:
        t = time.time()
        size = {k: 2 * v.default for k, v in inspect.signature(PICTURES[name]).parameters.items() if k in "wh"} if large else {}
        a = PICTURES[name](**size)
        q, size = save(name, a, folder / "grand", 400_000, 430_000) if large else save(name, a, folder)
        print(f"{name} : {a.shape[1]} x {a.shape[0]}, {size / 1000:.0f} kB, quality {q}, {time.time() - t:.0f} s, "
              f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
