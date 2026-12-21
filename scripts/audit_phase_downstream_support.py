"""Supplement a completed audit with fixed transverse support over available x.

No x locations are selected by amplitude or trend: use every position where
the primary fixed-phase, full-radius estimate is defined in each volume.
Do not intersect transverse coordinates between separate acquisitions.
"""
import argparse
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.audit_phase_spatial_support import read_volume, integrate, peak_to_peak, CASES, STATIONS, COLORS, LABELS


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit",type=Path)
    args=parser.parse_args()
    destination=args.audit/"downstream_available_x.csv"
    if destination.exists():
        raise FileExistsError(destination)
    manifest=json.loads((args.audit/"audit_manifest.json").read_text())
    raw=Path(manifest["raw_root"])
    summary=pd.read_csv(args.audit/"support_summary.csv")
    rows=[]
    for (case,station),g in summary.groupby(["case","volume"]):
        path=raw/(case+"_"+station)/("phase_average_"+("2" if case.endswith("LF") else "5")+"Hz.nc")
        v=read_volume(path)
        g=g.sort_values("x_over_D")
        supported=g.fixed_pp.notna().to_numpy()
        if not supported.any():continue
        common=v["fixed"][:,supported].all(axis=1)
        for xi,x in enumerate(v["coords"]["x"]/1200):
            if not supported[xi]:continue
            d=v["data"][:,:,xi]
            curve,counts=integrate(d,np.broadcast_to(common,d.shape),v["bins"])
            rows.append(dict(case=case,volume=station,x_over_D=x,
                             fixed_phase_and_available_x_pp=peak_to_peak(curve),
                             common_cells=int(common.sum()),complete_bins=int((counts[0]>0).sum()),
                             x_positions_used=int(supported.sum()),x_positions_excluded=int((~supported).sum()),
                             original_pp=float(g.iloc[xi].original_pp),fixed_phase_pp=float(g.iloc[xi].fixed_pp)))
    result=pd.DataFrame(rows)
    result.to_csv(destination,index=False)
    fig,axes=plt.subplots(2,2,figsize=(13,8),sharex=True,sharey=True,layout="constrained")
    for case,ax in zip(CASES,axes.ravel()):
        for vi,station in enumerate(STATIONS):
            g=result[(result.case==case)&(result.volume==station)]
            for key,ls,label in [("original_pp",":","Original"),
                                ("fixed_phase_pp","--","Fixed across phase"),
                                ("fixed_phase_and_available_x_pp","-","Fixed across phase and all supported x")]:
                ax.plot(g.x_over_D,g[key],ls,color=COLORS[case] if key!="original_pp" else ".5",
                        label=label if vi==0 else None)
        ax.set(title=LABELS[case],xlabel="$x/D$",ylabel="$A_{pp}$",ylim=(0,None))
        ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle("Downstream sensitivity within each volume; unsupported positions omitted before intersection")
    fig.savefig(args.audit/"06_downstream_fixed_available_x.png",dpi=180)
    plt.close(fig)
    print(result.groupby(["case","volume"]).fixed_phase_and_available_x_pp.count().to_string())
    final=result[(result.case=="SurgeLF")&(result.volume=="4.75D")]
    print(final.to_string(index=False))


if __name__=="__main__":
    main()
