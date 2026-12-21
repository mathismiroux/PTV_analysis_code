"""Render crossing 8 as an interactive sequence of full-depth Q isosurfaces."""
from pathlib import Path
import argparse
import sys

import h5py
import numpy as np
import plotly.graph_objects as go

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.visualize_q_criterion import surface_mesh

source = Path("E:/binning64voxel50overlap/allvar_invalidnan/SurgeLF_1D.nc")
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--level", type=float, default=60)
parser.add_argument("--panels", action="store_true", help="Save a four-panel PNG")
args = parser.parse_args()
level = args.level
output = Path(__file__).parent / "figures" / f"vortex_crossing_lf_Q{level:g}_3d.html"

with h5py.File(source) as volume:
    axes = [volume[key][:].astype(float)/1000 for key in "xyz"]
    frames = []
    for index in range(489, 539):
        velocity = np.array([volume[key][index].astype(float) for key in "uvw"])
        valid = np.isfinite(velocity).all(axis=0) & np.any(velocity != 0, axis=0)
        velocity[:, ~valid] = np.nan
        gradient = np.stack([
            np.stack(np.gradient(component, *axes[::-1])[::-1], axis=-1)
            for component in velocity
        ], axis=-2)
        q = -.5*np.einsum("...ij,...ji->...", gradient, gradient)*(.3**2)
        q[~valid] = np.nan
        for axis in range(3):
            q.swapaxes(0, axis)[[0, -1]] = np.nan
        vertices, faces = surface_mesh([axis/1.2 for axis in axes], q, level)
        mesh = go.Mesh3d(
            x=vertices[:, 0], y=vertices[:, 2], z=vertices[:, 1],
            i=faces[:, 0], j=faces[:, 2], k=faces[:, 1],
            color="#38add5", flatshading=True, hoverinfo="skip",
        )
        frames.append(go.Frame(data=[mesh], name=f"{volume['t'][index]:.4f}"))

if not all(len(frame.data[0].i) for frame in frames):
    raise ValueError("A snapshot has no valid Q isosurface")
if args.panels:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    figure = plt.figure(figsize=(13, 3.8))
    figure.subplots_adjust(left=.025, right=.97, top=.93, bottom=.14, wspace=.16)
    limits = np.array([(.80, 1.39), (axes[2][0]/1.2, axes[2][-1]/1.2), (.43, .73)])
    for panel, index in enumerate((0, 20, 40, 49), start=1):
        ax = figure.add_subplot(1, 4, panel, projection="3d")
        frame = frames[index]
        mesh = frame.data[0]
        points = np.column_stack((mesh.x, mesh.y, mesh.z))
        faces = np.column_stack((mesh.i, mesh.j, mesh.k))
        triangles = points[faces]
        inside = ((triangles >= limits[:, 0]) & (triangles <= limits[:, 1])).all(axis=(1, 2))
        triangles = triangles[inside]
        normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-14)
        lighting = .38 + .62*np.abs(normals @ np.array([-.28, -.75, .59]))
        ax.add_collection3d(Poly3DCollection(
            triangles, facecolors=lighting[:, None]*np.array([.22, .71, .91]), edgecolors="none",
        ))
        ax.set(xlim=limits[0], ylim=limits[1], zlim=limits[2])
        ax.set_box_aspect([end-start for start, end in limits])
        ax.view_init(elev=23, azim=-75)
        ax.set_xticks([.8, 1, 1.2])
        ax.set_yticks([-.2, 0, .2])
        ax.set_zticks([.45, .55, .65])
        ax.tick_params(labelsize=8, pad=0)
        ax.grid(False)
        ax.text2D(.02, .87, f"({chr(96+panel)})", transform=ax.transAxes,
                  ha="left", va="bottom")
    figure.text(.5, .125, r"Streamwise $x/D$     ·     Spanwise $z/D$     ·     Vertical $y/D$",
                ha="center", va="center")
    panel_output = output.with_name(f"{output.stem}_panels.png")
    figure.savefig(panel_output, dpi=300, bbox_inches="tight", pad_inches=.18)
    print(panel_output.resolve())
    sys.exit(0)

figure = go.Figure(data=frames[0].data, frames=frames)
animation = dict(frame=dict(duration=80, redraw=True), transition=dict(duration=0), fromcurrent=True)
figure.update_layout(
    title=f"LF surge at 1D | Crossing 8 | Q*={level:g}",
    margin=dict(l=0, r=0, b=55, t=55),
    scene=dict(
        xaxis=dict(title="x/D", range=[axes[0][0]/1.2, axes[0][-1]/1.2]),
        yaxis=dict(title="z/D", range=[axes[2][0]/1.2, axes[2][-1]/1.2]),
        zaxis=dict(title="y/D", range=[axes[1][0]/1.2, axes[1][-1]/1.2]),
        aspectmode="data", camera=dict(eye=dict(x=.15, y=-2, z=.65)),
    ),
    updatemenus=[dict(type="buttons", x=.04, y=0, buttons=[
        dict(label="Play", method="animate", args=[None, animation]),
        dict(label="Pause", method="animate", args=[[None], dict(
            mode="immediate", frame=dict(duration=0, redraw=False), transition=dict(duration=0))]),
    ])],
    sliders=[dict(x=.22, len=.75, currentvalue=dict(prefix="Recording time (s) "),
                  steps=[dict(label=frame.name, method="animate", args=[[frame.name], dict(
                      mode="immediate", frame=dict(duration=0, redraw=True), transition=dict(duration=0))])
                         for frame in frames])],
)
figure.write_html(output, include_plotlyjs=True, auto_play=False)
print(output.resolve(), len(frames))
