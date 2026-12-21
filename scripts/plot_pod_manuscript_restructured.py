"""Render the pooled-POD main-text and appendix figures from the audited slide sources."""
import argparse
from pathlib import Path
import json
import h5py
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.finalize_pooled_pod_section import (
    CASES, COLORS, MOVING, STATIONS, Line2D, load_and_audit, np, phase_interpolate, plt, save,
)

LF = ("SurgeLF", "PitchLF")
HF = ("SurgeHF", "PitchHF")
LABEL = {c: ("Static" if c == "Static" else c[:-2] + (r", $St=0.6$" if c.endswith("LF") else r", $St=1.5$")) for c in CASES}


def panel(ax, letter, heading=""):
    ax.set_title(f"({letter})", loc="left")
    ax.set_title(heading)
    ax.set_axisbelow(True)
    ax.grid(alpha=.18)


def case_legend(fig, cases):
    fig.legend([Line2D([], [], color=COLORS[c]) for c in cases], [LABEL[c] for c in cases],
               loc="outside lower center", ncols=len(cases), frameon=False, columnspacing=.9)


def spectrum(ax, d, case, start=0, style="-", strouhal=False):
    sp = d["spectra"]
    scale = 1.2 / 4.0 if strouhal else 1.0  # D/U_inf, in seconds
    ax.semilogy(sp["welch_frequency"]*scale, sp["welch"][:, start:start+2].sum(1)/(2*scale),
                color=COLORS[case], ls=style)
    ax.set(xlim=(0, 8*scale), ylim=(1e-6/scale, 1/scale), xticks=np.array([0,2,5,8])*scale,
           xlabel=r"$St$" if strouhal else "Frequency (Hz)")


def plot_mode_energy(ax, data, station, use_total_energy):
    modes = np.arange(1, 7)
    width = .16
    for i, case in enumerate(CASES):
        case_data = data[station, case]
        energy = case_data["energy"]
        denominator = case_data["full"] if use_total_energy else energy.sum()
        offset = (i - (len(CASES) - 1) / 2) * width
        ax.bar(modes + offset, 100 * energy[:6] / denominator, width, color=COLORS[case], label=LABEL[case])
    ax.set(xlabel="Shared POD mode", xticks=modes)


def retained_mode_energy_figure(data, out, *, use_total_energy=False):
    if use_total_energy:
        fig, axes = reference_size_panels(sharey=True)
    else:
        fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.5), sharey=True, layout="constrained")
    for ax, station, letter in zip(axes.flat, STATIONS, "abcd"):
        plot_mode_energy(ax, data, station, use_total_energy)
        panel(ax, letter, "" if use_total_energy else rf"$x/D={station:g}$")
    if use_total_energy:
        # Match the autoscaled upper limit of the retained-energy figure.
        max_share = max(100 * d["energy"][:6].max() / d["energy"].sum() for d in data.values())
        axes[0, 0].set_ylim(0, max_share * (1 + plt.rcParams["axes.ymargin"]))
    ylabel = "Share of total fluctuation energy (%)" if use_total_energy else "Share of energy in modes 1–100 (%)"
    fig.supylabel(ylabel, fontsize=9)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center",
               ncols=len(CASES), frameon=False, columnspacing=.9)
    name = "appendix_modal_energy_by_mode"
    save(fig, out, name + "_total" if use_total_energy else name)


def reference_size_panels(*, sharey=False):
    # Plotting rectangles in coherent_components_side_by_side.svg, in points.
    panel_width, panel_height = 137.088, 102.816
    left, right, bottom, top = 46, 10, 52, 18
    column_gap, row_gap = 48, 47
    width = left + 2 * panel_width + column_gap + right
    height = bottom + 2 * panel_height + row_gap + top
    fig, axes = plt.subplots(2, 2, figsize=(width / 72, height / 72), sharey=sharey)
    fig.subplots_adjust(left=left / width, right=1 - right / width,
                        bottom=bottom / height, top=1 - top / height,
                        wspace=column_gap / panel_width, hspace=row_gap / panel_height)
    return fig, axes


def modal_concentration_figure(data, out):
    fig, ((energy_ax, a), (b, c)) = reference_size_panels()
    plot_mode_energy(energy_ax, data, 2.25, use_total_energy=True)
    energy_ax.set_ylabel("Share of total fluctuation energy (%)")
    max_share = max(100 * d["energy"][:6].max() / d["energy"].sum() for d in data.values())
    energy_ax.set_ylim(0, max_share * (1 + plt.rcParams["axes.ymargin"]))
    for case in MOVING:
        datasets = [data[s,case] for s in STATIONS]
        coh = [d["coherent"] for d in datasets]
        a.plot(STATIONS,[100*v[:2].sum()/v.sum() for v in coh],"-o",ms=3,color=COLORS[case])
    for case in CASES:
        spectrum(b,data[2.25,case],case,strouhal=True)
    for case in HF:
        for start,style in [(0,"--"),(2,"-")]:
            spectrum(c,data[1,case],case,start,style,strouhal=True)
    b.axvline(.6,color=".5",ls=":",lw=.8)
    b.axvline(1.5,color=".5",ls=":",lw=.8)
    c.axvline(1.5,color=".5",ls=":",lw=.8)
    c.legend([Line2D([],[],color=".25",ls=s) for s in ("--","-")],
             ["Modes 1–2","Modes 3–4"],loc="upper right",frameon=False,fontsize=7)
    a.set(xlabel=r"$x/D$",ylabel=r"$F_{c,2}$ (%)",xticks=STATIONS,ylim=(0,100))
    b.set_ylabel(r"Pair PSD per $St$ ($\mathrm{m^2\,s^{-2}}$)")
    c.tick_params(labelleft=False)
    for ax, letter in zip((energy_ax, a, b, c), "abcd"):
        panel(ax, letter)
    case_legend(fig,CASES)
    save(fig,out,"pod_modal_concentration")


def modal_figures(data, out):
    retained_mode_energy_figure(data, out)
    retained_mode_energy_figure(data, out, use_total_energy=True)
    modal_concentration_figure(data, out)
    fig,axes = plt.subplots(2,4,figsize=(7.1,4.4),layout="constrained")
    for col,s in enumerate(STATIONS):
        for case in CASES:
            d=data[s,case]
            axes[0,col].plot(np.arange(1,101),100*np.cumsum(d["energy"])/d["full"],color=COLORS[case])
            spectrum(axes[1,col],d,case)
        axes[0,col].set(xscale="log",ylim=(0,100),xlabel="Number of modes")
        axes[0,col].set_xticks([1,2,10,100],["1","2","10","100"])
        for hz in (2,5):
            axes[1,col].axvline(hz,color=".5",ls=":",lw=.7)
        for row in (0,1):
            panel(axes[row,col],chr(97+4*row+col),f"{s:g}$D$" if row==0 else "")
    axes[0,0].set_ylabel("Cumulative energy (%)")
    axes[1,0].set_ylabel(r"Pair PSD ($\mathrm{m^2\,s^{-2}\,Hz^{-1}}$)")
    case_legend(fig,CASES)
    save(fig,out,"appendix_modal_spectra")

    fig,(a,b)=plt.subplots(1,2,figsize=(6,2.6),layout="constrained")
    for k,case in enumerate(MOVING):
        ds=[data[s,case] for s in STATIONS]
        a.bar(np.arange(1,7)+(k-1.5)*.18,100*ds[0]["coherent"][:6]/ds[0]["full"],width=.18,color=COLORS[case])
        b.plot(STATIONS,[100*d["coherent"].sum()/d["full"] for d in ds],"-o",ms=3,color=COLORS[case])
    a.set(xlabel="Shared mode",xticks=range(1,7),ylabel="Coherent / total energy (%)")
    b.set(xlabel=r"$x/D$",xticks=STATIONS,ylabel=r"$G_{c,100}$ (%)")
    panel(a,"a","1$D$")
    panel(b,"b")
    case_legend(fig,MOVING)
    save(fig,out,"appendix_modal_energy")


def pair_figure(data,out,station,component,name):
    fig,axs=plt.subplots(3,2,figsize=(5.65,5.9),layout="constrained",height_ratios=[1,.94,.94])
    theta=np.linspace(0,2*np.pi,361)
    maps=[]
    for col,case in enumerate(LF):
        d=data[station,case]
        ax=axs[0,col]
        for j,color in enumerate(("#0072B2","#D55E00")):
            rms=np.sqrt(d["var"][j])
            ax.plot((np.arange(32)+.5)*360/32,d["phase_centered"][:,j]/rms,color=color)
            fit=d["beta"][0,j]-d["a"][:,j].mean()+np.cos(theta)*d["beta"][1,j]+np.sin(theta)*d["beta"][2,j]
            ax.plot(np.degrees(theta),fit/rms,color=color,ls="--")
        panel(ax,chr(97+col),LABEL[case])
        ax.set(xlim=(0,360),xticks=[0,90,180,270,360],ylim=(-1.65,1.65),xlabel="Recording phase (°)")
        d=data[2.25,case]
        iz=np.argmin(abs(d["coords"]["z"]))
        coefficients=phase_interpolate(d["phase_centered"][:,:2],[0.,90.])
        field=np.einsum("pm,myx->pyx",coefficients,d["modes"][component,:,iz])
        maps.append(np.where(d["weights"][iz]>0,field,np.nan))
    vmax=np.ceil(max(np.nanmax(abs(m)) for m in maps)*10)/10
    axs[0,0].set_ylabel("Coefficient / RMS")
    for col,case in enumerate(LF):
        xy=data[2.25,case]["coords"]
        for phase in (0,1):
            ax=axs[phase+1,col]
            im=ax.pcolormesh(xy["x"],xy["y"],maps[col][phase],shading="auto",cmap="RdBu_r",vmin=-vmax,vmax=vmax,rasterized=True)
            ax.set(aspect="equal",ylim=(-.1,.7),facecolor=".9")
            ax.set_title(f"({chr(99+phase*2+col)})",loc="left")
            ax.set_title(f"{phase*90}°")
            if col==0: ax.set_ylabel(r"$y/D$")
            if phase: ax.set_xlabel(r"$x/D$")
    fig.colorbar(im,ax=axs[1:].ravel().tolist(),label=r"$\widetilde{%s}_{1:2}$ (m s$^{-1}$)" % "uv"[component],shrink=.82)
    handles=[Line2D([],[],color=c,ls=s) for c,s in [("#0072B2","-"),("#D55E00","-"),(".25","-"),(".25","--")]]
    fig.legend(handles,["Mode 1","Mode 2","Phase mean","Harmonic fit"],loc="outside lower center",ncols=4,frameon=False)
    save(fig,out,name)


def transverse_pair_figures(data, out):
    phases = (0, 90, 180, 270)
    fields = {}
    for case in LF:
        d = data[2.25, case]
        ix = np.argmin(abs(d["coords"]["x"] - 2.25))
        coefficients = phase_interpolate(d["phase_centered"][:, :2], phases)
        plane = np.einsum("pm,cmzy->pczy", coefficients, d["modes"][..., ix]) / 4.0
        fields[case] = np.where(d["weights"][..., ix] > 0, plane, np.nan)

    vmax = max(np.nanmax(abs(field[:, 0])) for field in fields.values())
    combined_pair_figure(data, out, fields, vmax, "SurgeLF", "pod_lf_pair")
    stress_dir = Path("outputs/figures/transport_valid_gt50/reynolds_shear_stresses")
    if (stress_dir / "aligned_2.25D.h5").is_file():
        combined_pair_figure(data, out, fields, vmax, "SurgeLF",
                             "pod_lf_pair_with_reynolds_stress", stress_dir)
    combined_pair_figure(data, out, fields, vmax, "PitchLF", "pod_lf_pair_pitch_appendix")
    for case, field in fields.items():
        d = data[2.25, case]
        z, y = d["coords"]["z"], d["coords"]["y"]
        zz, yy = np.meshgrid(z, y, indexing="ij")
        arrows = (slice(None, None, 3), slice(None, None, 3))
        fig, axes = plt.subplots(1, 4, figsize=(7.1, 2.65), layout="constrained",
                                 sharex=True, sharey=True)
        for index, (ax, phase, (u, v, w)) in enumerate(zip(axes, phases, field)):
            image = ax.pcolormesh(z, y, u.T, cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                                  shading="auto", rasterized=True)
            q = ax.quiver(zz[arrows], yy[arrows], w[arrows], v[arrows], color=".18",
                          angles="xy", scale_units="xy", scale=2, width=.006, pivot="mid")
            arc = np.linspace(-np.pi/2, np.pi/2, 181)
            ax.plot(.5*np.sin(arc), .5*np.cos(arc), "--", color=".45", lw=.65)
            ax.set(aspect="equal", xlim=(z.min(), z.max()), ylim=(max(0, y.min()), y.max()),
                   xlabel=r"$z/D$", title=f"{phase}°")
            ax.set_title(f"({chr(97+index)})", loc="left")
        axes[0].set_ylabel(r"$y/D$")
        axes[-1].quiverkey(q, .55, -.34, .1, r"$0.10U_\infty$", coordinates="axes",
                          labelpos="E")
        fig.colorbar(image, ax=axes, label=r"$\widetilde{u}_{1:2}/U_\infty$", shrink=.78)
        ix = np.argmin(abs(d["coords"]["x"] - 2.25))
        fig.suptitle(f"{LABEL[case]}, $x/D={d['coords']['x'][ix]:.3f}$")
        save(fig, out, f"pod_lf_pair_transverse_{case.lower()}")


def combined_pair_figure(data, out, fields, vmax, selected_case, filename, stress_dir=None):
    fig = plt.figure(figsize=(7.1, 5.85 if stress_dir else 3.65))
    lower = .46 if stress_dir else .16
    grid = fig.add_gridspec(1, 2, width_ratios=(2, 1), left=.09, right=.985,
                            bottom=lower, top=.96, wspace=.52, hspace=.45)
    theta = np.linspace(0, 360, 361)
    for row, case in enumerate((selected_case,)):
        d = data[2.25, case]
        z, y = d["coords"]["z"], d["coords"]["y"]
        zz, yy = np.meshgrid(z, y, indexing="ij")
        arrows = (slice(None, None, 3), slice(None, None, 3))
        tiles = grid[row, 0].subgridspec(2, 2)
        for i, (u, v, w) in enumerate(fields[case]):
            ax = fig.add_subplot(tiles[i//2, i%2])
            image = ax.pcolormesh(z, y, u.T, cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                                  shading="auto", rasterized=True)
            q = ax.quiver(zz[arrows], yy[arrows], w[arrows], v[arrows], color=".18",
                          angles="xy", scale_units="xy", scale=2, width=.006, pivot="mid")
            arc = np.linspace(-np.pi/2, np.pi/2, 181)
            ax.plot(.5*np.sin(arc), .5*np.cos(arc), "--", color=".45", lw=.65)
            ax.set(aspect="equal", xlim=(z.min(), z.max()), ylim=(max(0, y.min()), y.max()))
            ax.set_title(f"({chr(97+5*row+i)})", loc="left")
            ax.tick_params(labelleft=i%2==0, labelbottom=i>=2)
            if i%2==0:
                ax.set_ylabel(r"$y/D$")
            if i>=2:
                ax.set_xlabel(r"$z/D$")
            if i==3:
                ax.quiverkey(q, .55, -.52, .1, r"$0.10U_\infty$", coordinates="axes",
                             labelpos="E")
        map_bounds = ax.get_position()
        right_bounds = grid[row, 1].get_position(fig)
        width, height = 1.5 * map_bounds.width, 1.5 * map_bounds.height
        ax = fig.add_axes([right_bounds.x0 + .035,
                           right_bounds.y0 + (right_bounds.height - height)/2,
                           width, height])
        for j, color in enumerate(("#0072B2", "#D55E00")):
            rms = np.sqrt(d["var"][j])
            ax.plot((np.arange(32)+.5)*360/32, d["phase_centered"][:, j]/rms, color=color)
            phase = np.deg2rad(theta)
            fit = (d["beta"][0,j]-d["a"][:,j].mean()
                   + np.cos(phase)*d["beta"][1,j]+np.sin(phase)*d["beta"][2,j])
            ax.plot(theta, fit/rms, "--", color=color)
        panel(ax, chr(101+5*row))
        ax.set(xlim=(0,360), xticks=[0,90,180,270,360], ylim=(-1.65,1.65),
               ylabel="Coefficient / RMS", xlabel="Recording phase (°)")
    fig.colorbar(image, cax=fig.add_axes([map_bounds.x1 + .023,
                 lower + .15*(.96-lower), .014, .69*(.96-lower)]),
                 label=r"$\widetilde{u}_{1:2}/U_\infty$")
    handles = [Line2D([], [], color=c, ls=s) for c,s in
               [("#0072B2","-"),("#D55E00","-"),(".25","-"),(".25","--")]]
    ax.legend(handles, ["Mode 1","Mode 2","Phase mean","Harmonic fit"],
              loc="upper center", bbox_to_anchor=(.5,-.31), ncols=2, frameon=False)
    if stress_dir:
        stress_panels(fig, stress_dir, selected_case, d)
    save(fig, out, filename)


def stress_panels(fig, directory, case, pod, first_letter="f"):
    u_inf = json.loads((directory / "manifest.json").read_text())["u_inf"]
    target = min(pod["coords"]["x"], key=lambda x: abs(x - 2.25))
    with h5py.File(directory / "aligned_2.25D.h5") as source:
        x, y, z = (source[f"{axis}_D"][:] for axis in "xyz")
        ix = np.argmin(abs(x - target))
        support = source["common_support"][..., ix].astype(bool)
        stresses = [np.where(support, source[f"{case}/{part}_uv"][..., ix], np.nan)
                    / u_inf**2 for part in ("total", "coherent", "residual")]
    limit = max(np.nanmax(abs(stress)) for stress in stresses)
    grid = fig.add_gridspec(1, 4, width_ratios=(1, 1, 1, .075), left=.09,
                            right=.89, bottom=.08, top=.32, wspace=.34)
    arc = np.linspace(-np.pi/2, np.pi/2, 181)
    labels = (r"$R_{uv}$", r"$\widetilde R_{uv}$", r"$R''_{uv}$")
    for i, (stress, label) in enumerate(zip(stresses, labels)):
        ax = fig.add_subplot(grid[0, i])
        image = ax.pcolormesh(z, y, stress.T, cmap="RdBu_r", vmin=-limit,
                              vmax=limit, shading="auto", rasterized=True)
        ax.plot(.5*np.sin(arc), .5*np.cos(arc), "--", color=".45", lw=.65)
        ax.set(aspect="equal", xlim=(pod["coords"]["z"].min(), pod["coords"]["z"].max()),
               ylim=(max(0, pod["coords"]["y"].min()), pod["coords"]["y"].max()),
               xlabel=r"$z/D$")
        ax.set_title(f"({chr(ord(first_letter)+i)})", loc="left")
        ax.set_title(label)
        ax.tick_params(labelleft=i==0)
        if i==0:
            ax.set_ylabel(r"$y/D$")
    fig.colorbar(image, cax=fig.add_subplot(grid[0, 3]), label=r"Stress $/U_\infty^2$")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=Path("outputs/figures/pod_restructured"))
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    data,_=load_and_audit(Path("outputs/pooled_pod_valid50_modes100"),Path("outputs/pooled_pod_figures_10_13"),args.output)
    plt.rcParams.update({"font.family":"serif","font.serif":["Times New Roman"],"mathtext.fontset":"stix",
                         "font.size":9,"axes.titlesize":9,"axes.labelsize":9,"legend.fontsize":8,
                         "lines.linewidth":1,"pdf.fonttype":42})
    modal_figures(data,args.output)
    pair_figure(data,args.output,3.5,0,"appendix_lf_pair")
    transverse_pair_figures(data,args.output)
