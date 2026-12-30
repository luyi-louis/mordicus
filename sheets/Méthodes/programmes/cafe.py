import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

T_PIECE = 21.0      # degrés Celsius, mesurée avant et après
SIGMA = 0.3         # écart-type d'une lecture, degrés Celsius

t, ouverte, couverte, masse = np.loadtxt("cafe.txt", unpack=True)

def refroidissement(t, ecart, tau):
    """Loi de Newton : l'écart à la pièce décroît en exponentielle."""
    return T_PIECE + ecart * np.exp(-t / tau)

plt.rcParams.update({"font.family": "sans-serif", "font.size": 9,
                     "axes.labelweight": "bold", "xtick.direction": "in",
                     "ytick.direction": "in", "pdf.fonttype": 42})
fig, (haut, bas) = plt.subplots(2, 1, sharex=True, figsize=(4.4, 4.0),
    height_ratios=(2.6, 1), layout="constrained")

for y, nom, couleur, trait, point in (
        (ouverte, "sans couvercle", "#0072B2", "-", "o"),
        (couverte, "avec couvercle", "#D55E00", "--", "s")):
    p, cov = curve_fit(refroidissement, t, y, p0=(60, 60),
                       sigma=np.full(t.size, SIGMA), absolute_sigma=True)
    print(f"{nom} : tau = {p[1]:.1f} +/- {np.sqrt(cov[1, 1]):.1f} min")
    x = np.linspace(0, 90, 300)
    haut.plot(x, refroidissement(x, *p), trait, color=couleur, lw=1.2)
    haut.plot(t, y, point, color=couleur, ms=3.5, label=nom,
              clip_on=False, zorder=3)
    bas.errorbar(t, y - refroidissement(t, *p), SIGMA, fmt=point,
                 color=couleur, ms=3.5, lw=0.8, clip_on=False, zorder=3)

bas.axhline(0, color="black", lw=0.8)
haut.set(ylabel="Température [°C]", ylim=(20, 90))
bas.set(ylabel="Écart [°C]", ylim=(-2, 2), xlabel="Temps [min]", xlim=(0, 90),
        xticks=range(0, 91, 15))
haut.legend(framealpha=0.8, edgecolor="0.8", fancybox=False)
for a in (haut, bas):
    a.minorticks_on()
    a.grid(which="major", color="#999999", lw=0.5)
    a.grid(which="minor", color="#d8d8d8", lw=0.3)
    a.set_axisbelow(True)
fig.align_ylabels()
fig.savefig("cafe.pdf")
