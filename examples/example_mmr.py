#!/usr/bin/env python3
import os
import sys

import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

sys.path.append("/Users/giroux/GitHub/pymmr")
sys.path.append("/Users/giroux/GitHub/pymumps")

# Dossier racine du dépôt : parent du dossier examples
racine = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(racine))

# from pymmr.finite_volume import calc_padding, GridFV
from pymmr.finite_element import GridFE
from pymmr.mmr import GridMMR
from pymmr.inversion import Inversion, DataMMR

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT / "examples")

# os.chdir('/Users/giroux/GitHub/pymmr/examples')

# %%


x = np.arange(-60.0 * 16, 60.01 * 16, 960) # 33
y = np.arange(-60.0 * 16, 60.01 * 16, 960) # 33
z = np.arange(-60.0 * 16, 0.01, 960) # 17


print('dim',x.shape, y.shape, z.shape, x[0], x[-1], y[0], y[-1], z[0], z[-1])

# pad = np.cumsum(calc_padding(60.0, 10))

# x = np.r_[x[0] - pad[::-1], x, x[-1] + pad]
# y = np.r_[y[0] - pad[::-1], y, y[-1] + pad]
# z = np.r_[z[0] - pad, z]

c1c2 = np.array(
    [[-600.0, 0.0, 0.0, 600.0, 0.0, 0.0]]
)

g = GridMMR((x, y, z), xs=c1c2)
g.verbose = True
g.set_solver("pardiso")


xo = np.linspace(-400, 400, 26)
yo = np.linspace(-400, 400, 26)
xo = np.c_[
    np.kron(xo.reshape(-1, 1), np.ones((yo.size, 1))),
    np.kron(np.ones((xo.size, 1)), yo.reshape(-1, 1)),
    np.zeros((xo.size * yo.size, 1)),
]

tmp = np.kron(c1c2, np.ones((xo.shape[0], 1)))
xo = np.kron(np.ones((c1c2.shape[0], 1)), xo)
c1c2 = tmp

g.set_survey_mmr(xs=c1c2, xo=xo, cs=1.0)
g.apply_bc = True


sigma = 0.001 + np.zeros((g.fv.nc,))


# ix = np.where(np.logical_and(g.fv.xc > -200, g.fv.xc < 200))[0] # Nous donne les indices gmsh des voxels
# iy = np.where(np.logical_and(g.fv.yc > -200, g.fv.yc < 200))[0]
# iz = np.where(np.logical_and(g.dc.fv.zc < -80, g.dc.fv.zc > -480))[0]

# sigma[np.unique(np.r_[ix, iy, iz])] = 0.1

sigma = np.full(g.fv.nc, 0.001)  # background: 1000 ohm m

inside = (
    (g.fv.xc >= -200) & (g.fv.xc <= 200)
    & (g.fv.yc >= -200) & (g.fv.yc <= 200)
    & (g.fv.zc >= -480) & (g.fv.zc <= -80)
)


sigma[inside] = 0.1  # anomaly: 10 ohm m


g.fv.show_conductivity(sigma, cut_y=0)

# %%

coord, dobs1 = g.fwd_mod(sigma, use_gpu=True)


import pandas as pd
df = pd.DataFrame(np.c_[coord, dobs1], columns=['x', 'y', 'z', 'Bx', 'By', 'Bz'])
df.to_csv(r"C:\Users\obour\OneDrive - Université Laval\Bureau\data_mmr.csv", index=False)

filename = "data_mmr.dat"
header = "c1_x c1_y c1_z c2_x c2_y c2_z obs_x obs_y obs_z Bx By Bz cs"
# np.savetxt(filename, np.c_[c1c2, xo, dobs1, np.ones((dobs1.shape[0],))], header=header, fmt="%g")

# %%

# dobs = dobs1 + np.random.default_rng().normal(0.0, 0.03, dobs1.shape)

# data_mmr = DataMMR(xs=c1c2, xo=xo, data=dobs, wt=np.ones((3*dobs.shape[0],)), cs=1.0, date=None)
data_mmr = DataMMR(xs=c1c2, xo=xo, data=dobs1, wt=np.ones((3*dobs1.shape[0],)), cs=1.0, date=None)

# %%
inv = Inversion()
inv.max_it = 5
inv.alx = 0.5
inv.aly = 0.5
inv.alz = 0.5
inv.beta = 2500
inv.beta_min = 100
inv.show_plots = True

m_ref = 0.001 + np.zeros((g.dc.nc,))

g.set_roi([-400, 400, -400, 400, -960, 0])
g.verbose = False

results = inv.run(g, m0=m_ref, m_ref=m_ref, data_mmr=data_mmr, m_active=g.ind_roi)

sigma_inv, data_inv, rms, misfit, smy = results

x, y, z = g.dc.get_roi_nodes()
g2 = GridFE((x, y, z))

fields = {}
for n, sigma in enumerate(sigma_inv):
    name = 'iteration {0:d}'.format(n+1)
    fields[name] = sigma

g2.toVTK(fields, "example_mmr")


# %%

plt.figure()
plt.bar(np.arange(1, 1+len(rms)), rms)
plt.xlabel('Iteration')
plt.title('Misfit')
plt.show()
