#!/usr/bin/env python
# %%
"""
Movie of the 3D posterior realizations (jointsim, ``/i_use_3d``) at Daugaard:
resistivity (left) and lithology (right), side by side, same camera.

One frame per 3D realization r. For every sounding s the model is prior row
``i_use_3d[s, r]`` of ``/M1`` (resistivity) and ``/M2`` (lithology). The model
is shown on terrain-following Voronoi prisms (as in section 13 of
integrate_rawmaterial_daugaard.py), with a corner cut away so the inside is
visible. The geometry is built once; each frame only swaps the cell values.

Frames: ``movie_3d_realizations/frame_###.png``. Encode afterwards, e.g.
    ffmpeg -framerate 3 -i movie_3d_realizations/frame_%03d.png \
           -c:v libx264 -pix_fmt yuv420p -crf 18 daugaard_3d_realizations.mp4
"""
import os
import h5py
import numpy as np
import pyvista as pv
from matplotlib.colors import ListedColormap
import integrate as ig

# %% Settings
f_post_h5 = 'DAUGAARD_POST_XLS_EM_BH_N2000002_iN2N500_3D.h5'
i_use_key = 'i_use_3d'
N_FRAMES = 50           # number of realizations (frames), max = columns of /i_use_3d
Z_MAX = 60              # maximum depth [m]
R_MAX = 25              # max half-width [m] of a Voronoi cell (limits cells at the survey edge)
ZSCALE = 6              # vertical exaggeration
CUT = 'SE'              # quadrant cut away to show the inside ('SE', 'SW', 'NE', 'NW' or None)
CUT_FRAC = (0.5, 0.5)   # cut corner at this fraction of the x / y extent
FRAME_SIZE = (1920, 1080)   # final frame [pixels]
RENDER_SIZE = (2800, 1300)  # PyVista render size (both views), cropped and scaled into the frame
VIEW_VECTOR = (0.6, -1, 0.8)  # camera direction: from the south-east, obliquely down
OUT_DIR = 'movie_3d_realizations'
SHOW_FIRST = False      # True: open an interactive window for frame 0 (to tune the camera) and stop

# %% Geometry: Voronoi prisms of all soundings, down to Z_MAX
columns = ig.post_to_voronoi_columns(f_post_h5, im=1, key='Median', z_max=Z_MAX, r_max=R_MAX)
grid = ig.voronoi_columns_to_grid(columns)
print('Grid: %d soundings, %d cells' % (len(columns['sounding']), grid.n_cells))

# Cut away one quadrant (in x, y) through the whole depth
if CUT:
    xmin, xmax, ymin, ymax = grid.bounds[:4]
    xc = xmin + CUT_FRAC[0] * (xmax - xmin)
    yc = ymin + CUT_FRAC[1] * (ymax - ymin)
    cc = grid.cell_centers().points
    in_x = cc[:, 0] > xc if 'E' in CUT else cc[:, 0] < xc
    in_y = cc[:, 1] < yc if 'S' in CUT else cc[:, 1] > yc
    grid = grid.extract_cells(~(in_x & in_y))

# Outer surface only (what is visible), remembering the 3D cell each face comes from
surf = grid.extract_surface(pass_cellid=True, algorithm='dataset_surface')
orig = surf.cell_data['vtkOriginalCellIds']
s_face = grid.cell_data['sounding'][orig]   # sounding of each face
iz_face = grid.cell_data['iz'][orig]        # depth index of each face
print('Surface: %d faces' % surf.n_cells)

# %% Realizations: prior rows of the soundings in the grid
with h5py.File(f_post_h5, 'r') as f:
    f_prior_h5 = os.path.join(os.path.dirname(os.path.abspath(f_post_h5)), f.attrs['f5_prior'])
    i_use = f[i_use_key][:]
N_FRAMES = min(N_FRAMES, i_use.shape[1])
s_used = np.unique(s_face)
iz_used = np.unique(iz_face)
idx = i_use[s_used, :N_FRAMES]                     # (n_s, N_FRAMES) prior rows
rows, inv = np.unique(idx, return_inverse=True)
inv = inv.reshape(idx.shape)
row_of_s = np.full(i_use.shape[0], -1)
row_of_s[s_used] = np.arange(len(s_used))
col_of_iz = np.full(iz_used.max() + 1, -1)
col_of_iz[iz_used] = np.arange(len(iz_used))

print('Reading %d prior models from %s' % (len(rows), f_prior_h5))
with h5py.File(f_prior_h5, 'r') as f:
    M1 = f['/M1'][:][rows][:, iz_used].astype(np.float32)   # resistivity [ohm m]
    M2 = f['/M2'][:][rows][:, iz_used].astype(np.int16)     # lithology class id
    a2 = f['/M2'].attrs
    class_id = np.asarray(a2['class_id']).astype(int)
    class_name = [c.decode() if isinstance(c, bytes) else str(c) for c in a2['class_name']]
    lith_rgb = np.asarray(a2['cmap']).T                     # (n_class, 3)
clim1, cmap1 = ig.h5_get_clim_cmap(f_prior_h5, '/M1')
clim1 = np.log10(np.asarray(clim1, dtype=float).flatten()[:2])

# value of face j in realization r: M[inv[row_of_s[s_face[j]], r], col_of_iz[iz_face[j]]]
fs, fz = row_of_s[s_face], col_of_iz[iz_face]
# lithology class id -> 0..n_class-1 for the colour lookup
cls_index = np.full(class_id.max() + 1, -1)
cls_index[class_id] = np.arange(len(class_id))

# %% 3D views: PyVista renders the two models (no annotations), linked cameras
pl = pv.Plotter(shape=(1, 2), off_screen=not SHOW_FIRST, window_size=RENDER_SIZE, border=False)
pl.set_background('white')
surf_res = surf.copy()
surf_lit = surf.copy()
surf_res.cell_data['res'] = np.ones(surf.n_cells, dtype=np.float32)
surf_lit.cell_data['lith'] = np.zeros(surf.n_cells, dtype=np.float32)
n_cls = len(class_id)

pl.subplot(0, 0)
pl.add_mesh(surf_res, scalars='res', cmap=cmap1, clim=10 ** clim1, log_scale=True, show_scalar_bar=False)
pl.set_scale(zscale=ZSCALE)
pl.subplot(0, 1)
pl.add_mesh(surf_lit, scalars='lith', cmap=ListedColormap(lith_rgb), clim=[-0.5, n_cls - 0.5],
            n_colors=n_cls, show_scalar_bar=False)
pl.set_scale(zscale=ZSCALE)
pl.link_views()
pl.view_vector(VIEW_VECTOR, viewup=(0, 0, 1))
pl.reset_camera()
cam = pl.camera_position


def set_frame(r):
    """Put the values of 3D realization r on the surfaces."""
    k = inv[fs, r]
    surf_res.cell_data['res'][:] = M1[k, fz]   # in place, so the mapper keeps the same array
    surf_lit.cell_data['lith'][:] = cls_index[M2[k, fz]]
    surf_res.Modified()
    surf_lit.Modified()


def render(r):
    """(left, right) RGB images of realization r."""
    set_frame(r)
    pl.camera_position = cam
    pl.render()
    img = pl.screenshot(return_img=True)
    w = img.shape[1] // 2
    return img[:, :w], img[:, w:]


if SHOW_FIRST:
    set_frame(0)
    pl.show()   # rotate, then print(pl.camera_position) and use it as cam
    raise SystemExit

# %% Frames: matplotlib layout (titles, log colour bar, lithology legend)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Patch


def crop_box(img, pad=10):
    """Rows/columns of the non-white part of img (fixed for all frames: the geometry is fixed)."""
    nw = np.where((img < 250).any(axis=2))
    r0, r1 = max(nw[0].min() - pad, 0), min(nw[0].max() + pad, img.shape[0])
    c0, c1 = max(nw[1].min() - pad, 0), min(nw[1].max() + pad, img.shape[1])
    return slice(r0, r1), slice(c0, c1)


left, right = render(0)
box = crop_box(np.minimum(left, right))   # same crop for both views

os.makedirs(OUT_DIR, exist_ok=True)
fig = plt.figure(figsize=(FRAME_SIZE[0] / 100, FRAME_SIZE[1] / 100), dpi=100, facecolor='white')
ax_l = fig.add_axes([0.005, 0.15, 0.49, 0.77])
ax_r = fig.add_axes([0.505, 0.15, 0.49, 0.77])
for ax, t in [(ax_l, 'Resistivity'), (ax_r, 'Lithology')]:
    ax.set_axis_off()
    ax.set_title(t, fontsize=22)
im_l = ax_l.imshow(left[box], interpolation='antialiased')
im_r = ax_r.imshow(right[box], interpolation='antialiased')

cax = fig.add_axes([0.1, 0.09, 0.3, 0.03])
sm = plt.cm.ScalarMappable(norm=LogNorm(*(10 ** clim1)), cmap=cmap1)
cb = fig.colorbar(sm, cax=cax, orientation='horizontal')
cb.set_label('Resistivity [$\\Omega$m]', fontsize=16)
cb.ax.tick_params(labelsize=14)
fig.legend(handles=[Patch(facecolor=c, edgecolor='k', label=n) for n, c in zip(class_name, lith_rgb)],
           loc='center', bbox_to_anchor=(0.735, 0.085), ncol=4, fontsize=12, handlelength=1.5, columnspacing=1.2, frameon=False)
title = fig.suptitle('', fontsize=22, y=0.975)
fig.text(0.995, 0.005, 'Daugaard, %s, %s | depth 0-%g m, vertical exaggeration %gx'
         % (os.path.basename(f_post_h5), i_use_key, Z_MAX, ZSCALE), ha='right', va='bottom',
         fontsize=10, color='0.4')

for r in range(N_FRAMES):
    if r > 0:
        left, right = render(r)
    im_l.set_data(left[box])
    im_r.set_data(right[box])
    title.set_text('3D posterior realization %d / %d' % (r + 1, N_FRAMES))
    fig.savefig(os.path.join(OUT_DIR, 'frame_%03d.png' % r), dpi=100)
    print('\rframe %d / %d' % (r + 1, N_FRAMES), end='', flush=True)
pl.close()
plt.close(fig)
print("\nWrote %d frames to %s/" % (N_FRAMES, OUT_DIR))
