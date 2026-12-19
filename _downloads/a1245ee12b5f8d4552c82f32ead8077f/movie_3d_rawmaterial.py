#!/usr/bin/env python
# %%
"""
Movie of the raw material in the 3D posterior realizations (jointsim, ``/i_use_3d``) at Daugaard.

One frame per 3D realization r. Left: raw-material voxels (lithology in ``RAW_CLASSES``) of
realization r on terrain-following Voronoi prisms, coloured by WSP target polygon (Area 1/2/3), the
rest in sand colour, under a faint terrain surface with the polygon outlines. Right: the volume of
the raw material shown, per realization (total and per WSP polygon); the histograms fill up frame by
frame, the red line is the current realization, the dashed line WSP's deterministic number.

What is shown (``--variant``):

- ``all``    : all raw-material voxels, whole survey, full depth
- ``bodies`` : only connected raw-material bodies of at least ``--v-min`` m^3 (default 10,000),
               whole survey, full depth. Voxels are connected vertically (same sounding) and
               laterally (Voronoi neighbours, same depth cell), as in rmu.connected_volume_3d
- ``top30``  : all raw-material voxels, whole survey, depth 0-30 m
- ``wsp``    : all raw-material voxels inside WSP's polygons only, full depth, zoomed in

The volume of a voxel is its Voronoi prism volume (cell area x 1 m). A prism belongs to a WSP
polygon when its centre is inside it.

Run:  python movie_3d_rawmaterial.py --variant bodies [--n-frames 50] [--v-min 10000]
Frames go to ``movie_3d_rawmaterial_<variant>/frame_###.png``, and the MP4 is encoded with ffmpeg
(when installed) to ``daugaard_3d_rawmaterial_<variant>_N<n>_<fps>fps.mp4``.
"""
import os
import glob
import shutil
import argparse
import subprocess
import h5py
import numpy as np
import pyvista as pv
import shapely
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from matplotlib.colors import ListedColormap, to_hex
import integrate as ig
import integrate_rawmaterial_utils as rmu

# %% Settings
parser = argparse.ArgumentParser()
parser.add_argument('--variant', choices=['all', 'bodies', 'top30', 'wsp'], default='bodies')
parser.add_argument('--n-frames', type=int, default=50, help='number of realizations (frames)')
parser.add_argument('--v-min', type=float, default=10_000, help="'bodies': minimum body volume [m^3]")
parser.add_argument('--fps', type=float, default=3)
args, _ = parser.parse_known_args()   # parse_known_args: also runs cell by cell in IPython
VARIANT = args.variant

f_post_h5 = 'DAUGAARD_POST_XLS_EM_BH_N2000002_iN2N500_3D.h5'
i_use_key = 'i_use_3d'
RAW_CLASSES = [5]       # lithology classes counted as raw material (5 = Coarse sand/Gravel/Stone)
N_FRAMES = args.n_frames
Z_MAX = 29 if VARIANT == 'top30' else None   # top of the deepest layer [m]: 29 -> 1 m layers 0-30 m (None: full depth)
V_MIN = args.v_min if VARIANT == 'bodies' else 0
R_MAX = 25              # max half-width [m] of a Voronoi cell (limits cells at the survey edge)
ZSCALE = 6              # vertical exaggeration
FRAME_SIZE = (1920, 1080)        # final frame [pixels]
RENDER_SIZE = (2000, 1400)       # PyVista render size, cropped and scaled into the frame
VIEW_VECTOR = (0.35, -1, 0.9)    # camera direction: from the south(-east), obliquely down
OUT_DIR = 'movie_3d_rawmaterial_%s' % VARIANT
SHOW_FIRST = False      # True: open an interactive window for frame 0 (to tune the camera) and stop

# WSP's target polygons and deterministic raw-material volumes (as in integrate_rawmaterial_daugaard.py)
DAUGAARD_AREA_ID_MAP = {308812.2: 'Area 1', 106727.7: 'Area 2', 196598.0: 'Area 3'}
WSP_RAW = {'Area 1': 4_500_000, 'Area 2': 1_700_000, 'Area 3': 3_300_000}
polygons = rmu.load_target_polygons('Fokusområder_polygon_daugaard.shp', area_id_map=DAUGAARD_AREA_ID_MAP)
AREA_NAMES = sorted(polygons)
AREA_COLORS = [to_hex('C%d' % k) for k in range(len(AREA_NAMES))]   # same colours as the other figures
OUTSIDE_COLOR = '#d8c08c'                                            # raw material outside the polygons

# %% Geometry: Voronoi prisms of all soundings
columns = ig.post_to_voronoi_columns(f_post_h5, im=2, key='Mode', z_max=Z_MAX, r_max=R_MAX)
grid = ig.voronoi_columns_to_grid(columns)
grid = grid.compute_cell_sizes(length=False, area=False, volume=True)
vol = grid.cell_data['Volume']                      # [m^3], true volume (exaggeration is display only)
cc = grid.cell_centers().points
area_id = np.zeros(grid.n_cells, dtype=np.int8)     # 0 outside, k+1 inside AREA_NAMES[k]
for k, name in enumerate(AREA_NAMES):
    area_id[shapely.contains_xy(polygons[name], cc[:, 0], cc[:, 1])] = k + 1
grid.cell_data['area_id'] = area_id
snd = columns['sounding']                           # sounding of each column
n_col, nz = len(snd), len(columns['iz'])
col_of_snd = np.full(snd.max() + 1, -1)
col_of_snd[snd] = np.arange(n_col)
vox = col_of_snd[grid.cell_data['sounding']] * nz + grid.cell_data['iz']   # voxel of each grid cell
vox_vol = np.bincount(vox, weights=vol, minlength=n_col * nz).reshape(n_col, nz)
print('Grid: %d soundings, %d cells, depth 0-%g m' % (n_col, grid.n_cells, columns['z'][-1]))

# Lateral neighbours: Voronoi cells sharing an edge (two vertices)
_, vid = np.unique(np.round(columns['poly_xy'], 3), axis=0, return_inverse=True)
col_of_v = np.repeat(np.arange(n_col), np.diff(columns['poly_offset']))
A = coo_matrix((np.ones(len(vid)), (col_of_v, vid.ravel()))).tocsr()
A.data[:] = 1
C = (A @ A.T).tocoo()
nb = (C.row < C.col) & (C.data >= 2)
pairs = np.column_stack((C.row[nb], C.col[nb]))
print('%d lateral neighbour pairs' % len(pairs))

# Terrain surface (top of the top layer) and polygon outlines at the surface
top = grid.extract_cells(grid.cell_data['iz'] == 0).extract_surface(algorithm='dataset_surface')
top = top.extract_cells(top.cell_normals[:, 2] > 0.5).extract_surface(algorithm='dataset_surface')
tree = cKDTree(columns['xy'])
outlines = []
for name in AREA_NAMES:
    xy = np.array(polygons[name].exterior.coords)
    xy = np.vstack([np.linspace(a, b, 20, endpoint=False) for a, b in zip(xy[:-1], xy[1:])] + [xy[-1:]])
    outlines.append(pv.lines_from_points(np.column_stack((xy, columns['elevation'][tree.query(xy)[1]] + 1.0))))

# %% Realizations: raw-material voxels to show, and their volumes
with h5py.File(f_post_h5, 'r') as f:
    f_prior_h5 = os.path.join(os.path.dirname(os.path.abspath(f_post_h5)), f.attrs['f5_prior'])
    i_use = f[i_use_key][:]
N_FRAMES = min(N_FRAMES, i_use.shape[1])
rows, inv = np.unique(i_use[snd, :N_FRAMES], return_inverse=True)
inv = inv.reshape(n_col, N_FRAMES)
print('Reading %d prior models from %s' % (len(rows), f_prior_h5))
with h5py.File(f_prior_h5, 'r') as f:
    M2 = f['/M2'][:][rows][:, :nz]
    a2 = f['/M2'].attrs
    raw_names = [n.decode() if isinstance(n, bytes) else str(n)
                 for i, n in zip(a2['class_id'], a2['class_name']) if i in RAW_CLASSES]

node = np.arange(n_col * nz).reshape(n_col, nz)


def raw_voxels(r):
    """(n_col, nz) bool: the raw-material voxels shown in realization r."""
    raw = np.isin(M2[inv[:, r]], RAW_CLASSES)
    if V_MIN > 0:   # keep only connected bodies of at least V_MIN m^3
        v = raw[:, :-1] & raw[:, 1:]
        l = raw[pairs[:, 0]] & raw[pairs[:, 1]]
        e = np.vstack((np.column_stack((node[:, :-1][v], node[:, 1:][v])),
                       np.column_stack((node[pairs[:, 0]][l], node[pairs[:, 1]][l]))))
        G = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(node.size, node.size))
        _, label = connected_components(G, directed=False)
        v_body = np.bincount(label, weights=(vox_vol * raw).ravel())
        raw &= (v_body[label] >= V_MIN).reshape(raw.shape)
    return raw


def shown_cells(keep):
    """Grid cells shown, from the voxel mask."""
    cells = keep.ravel()[vox]
    return cells & (area_id > 0) if VARIANT == 'wsp' else cells


KEEP = np.zeros((N_FRAMES, n_col, nz), dtype=bool)
V_total = np.zeros(N_FRAMES)
V_area = np.zeros((len(AREA_NAMES), N_FRAMES))
for r in range(N_FRAMES):
    KEEP[r] = raw_voxels(r)
    cells = shown_cells(KEEP[r])
    V_total[r] = vol[cells].sum()
    for k in range(len(AREA_NAMES)):
        V_area[k, r] = vol[cells & (area_id == k + 1)].sum()
print('Volume shown [million m^3], P5/P50/P95 over %d realizations (%s):' % (N_FRAMES, VARIANT))
for name, V in [('Total', V_total)] + list(zip(AREA_NAMES, V_area)):
    print('  %-8s %s' % (name, np.round(np.percentile(V, [5, 50, 95]) / 1e6, 2)))

# %% 3D view
pl = pv.Plotter(off_screen=not SHOW_FIRST, window_size=RENDER_SIZE)
pl.set_background('white')
pl.enable_depth_peeling()
pl.add_mesh(top, color='gray', opacity=0.25, name='terrain')
for k, line in enumerate(outlines):
    pl.add_mesh(line, color=AREA_COLORS[k], line_width=5)
pl.set_scale(zscale=ZSCALE)
pl.view_vector(VIEW_VECTOR, viewup=(0, 0, 1))
if VARIANT == 'wsp':   # zoom on the polygons
    b = np.array([p.bounds for p in polygons.values()])   # (no union: a WSP polygon is invalid)
    x0, y0, x1, y1 = b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()
    m = 50
    pl.reset_camera(bounds=(x0 - m, x1 + m, y0 - m, y1 + m) + tuple(grid.bounds[4:]))
else:
    pl.reset_camera(bounds=grid.bounds)
cam = pl.camera_position
cmap_raw = ListedColormap([OUTSIDE_COLOR] + AREA_COLORS)


def render(r):
    """RGB image of the raw material shown in realization r."""
    cells = shown_cells(KEEP[r])
    if cells.any():
        body = grid.extract_cells(cells).extract_surface(algorithm='dataset_surface')
        pl.add_mesh(body, scalars='area_id', cmap=cmap_raw, clim=[-0.5, len(AREA_NAMES) + 0.5],
                    show_scalar_bar=False, name='raw')
    else:
        pl.remove_actor('raw')
    pl.camera_position = cam
    pl.render()
    return pl.screenshot(return_img=True)


if SHOW_FIRST:
    render(0)
    pl.show()   # rotate, then print(pl.camera_position) and use it as cam
    raise SystemExit

# %% Frames: matplotlib layout
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D


def crop_box(img, pad=10):
    nw = np.where((img < 250).any(axis=2))
    return (slice(max(nw[0].min() - pad, 0), nw[0].max() + pad),
            slice(max(nw[1].min() - pad, 0), nw[1].max() + pad))


TITLE = {'all': 'All raw material',
         'bodies': 'Connected raw-material bodies $\\geq$ %s m$^3$' % format(int(V_MIN), ','),
         'top30': 'All raw material, 0-30 m depth',
         'wsp': "Raw material inside WSP's polygons"}[VARIANT]

img = render(0)
box = crop_box(img)
for f in glob.glob(os.path.join(OUT_DIR, 'frame_*.png')):   # no stale frames from an earlier run
    os.remove(f)
os.makedirs(OUT_DIR, exist_ok=True)
fig = plt.figure(figsize=(FRAME_SIZE[0] / 100, FRAME_SIZE[1] / 100), dpi=100, facecolor='white')
ax3d = fig.add_axes([0.0, 0.1, 0.64, 0.8])
ax3d.set_axis_off()
im3d = ax3d.imshow(img[box], interpolation='antialiased')
handles = [Patch(facecolor=c, edgecolor='k', label='WSP %s' % n) for n, c in zip(AREA_NAMES, AREA_COLORS)]
if VARIANT != 'wsp':
    handles.append(Patch(facecolor=OUTSIDE_COLOR, edgecolor='k', label='Outside the WSP polygons'))
fig.legend(handles=handles, loc='center', bbox_to_anchor=(0.32, 0.06), ncol=len(handles), fontsize=13,
           frameon=False)
title = fig.suptitle('', fontsize=22, y=0.975)
fig.text(0.995, 0.005, 'Daugaard, %s, %s | raw material = %s | depth 0-%g m, vertical exaggeration %gx'
         % (os.path.basename(f_post_h5), i_use_key, ', '.join(raw_names), columns['z'][-1], ZSCALE),
         ha='right', va='bottom', fontsize=10, color='0.4')

# Histograms: total and per WSP polygon [million m^3]
total_name = 'Total (3 WSP polygons)' if VARIANT == 'wsp' else 'Total (whole survey)'
total_ref = sum(WSP_RAW.values()) / 1e6 if VARIANT == 'wsp' else None
panels = [(total_name, V_total / 1e6, '0.3', total_ref)] + \
         [(n, V_area[k] / 1e6, AREA_COLORS[k], WSP_RAW[n] / 1e6) for k, n in enumerate(AREA_NAMES)]
hist = []
y0, h, gap = 0.08, 0.17, 0.045
for j, (name, V, color, ref) in enumerate(panels):
    ax = fig.add_axes([0.69, y0 + (len(panels) - 1 - j) * (h + gap), 0.29, h])
    lo, hi = min(V.min(), ref if ref else np.inf), max(V.max(), ref if ref else -np.inf)
    pad = 0.08 * (hi - lo) + 1e-3
    bins = np.linspace(lo - pad, hi + pad, 26)
    ax.hist(V, bins=bins, color=color, alpha=0.12)     # all realizations, faint
    ax.set_ylim(0, np.histogram(V, bins=bins)[0].max() * 1.15)
    ax.set_xlim(bins[0], bins[-1])
    if ref is not None:
        ax.axvline(ref, color='k', ls='--', lw=1.5)
    ax.set_title(name, fontsize=14, loc='left')
    ax.tick_params(labelsize=11)
    ax.set_yticks([])
    ax.spines[['top', 'right', 'left']].set_visible(False)
    bars = ax.bar(bins[:-1], np.zeros(len(bins) - 1), width=np.diff(bins), align='edge', color=color,
                  edgecolor='k', lw=0.5)
    cur = ax.axvline(np.nan, color='r', lw=2.5)
    txt = ax.set_title('', loc='right', fontsize=14, color='r')
    hist.append((V, bins, bars, cur, txt))
ax.set_xlabel('Volume shown [million m$^3$]', fontsize=13)
fig.legend(handles=[Line2D([], [], color='r', lw=2.5, label='this realization'),
                    Line2D([], [], color='k', ls='--', lw=1.5, label='WSP (deterministic)')],
           loc='upper right', bbox_to_anchor=(0.99, 0.95), ncol=2, fontsize=12, frameon=False)

for r in range(N_FRAMES):
    if r > 0:
        im3d.set_data(render(r)[box])
    for V, bins, bars, cur, txt in hist:
        counts = np.histogram(V[:r + 1], bins=bins)[0]
        for b, c in zip(bars, counts):
            b.set_height(c)
        cur.set_xdata([V[r], V[r]])
        txt.set_text('%.2f million m$^3$' % V[r])
    title.set_text('%s: 3D posterior realization %d / %d' % (TITLE, r + 1, N_FRAMES))
    fig.savefig(os.path.join(OUT_DIR, 'frame_%03d.png' % r), dpi=100)
    print('\rframe %d / %d' % (r + 1, N_FRAMES), end='', flush=True)
pl.close()
plt.close(fig)
print("\nWrote %d frames to %s/" % (N_FRAMES, OUT_DIR))

# %% MP4
f_mp4 = 'daugaard_3d_rawmaterial_%s_N%d_%gfps.mp4' % (VARIANT, N_FRAMES, args.fps)
if shutil.which('ffmpeg'):
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(args.fps),
                    '-i', os.path.join(OUT_DIR, 'frame_%03d.png'), '-c:v', 'libx264',
                    '-pix_fmt', 'yuv420p', '-crf', '18', f_mp4], check=True)
    print('Wrote %s' % f_mp4)
else:
    print('ffmpeg not found: frames only')
