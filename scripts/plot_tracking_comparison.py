"""Overlay a central-crop track and an eight-radial history track on one map."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from mpl_toolkits.basemap import Basemap


def load_track(path):
    df = pd.read_csv(path, parse_dates=["datetime"]).set_index("datetime", verify_integrity=True)
    return df.sort_index()


def plot_comparison(previous, radial, name, output):
    if not previous.index.equals(radial.index) or not previous.has_cyclone.equals(radial.has_cyclone):
        raise ValueError("Le tracce devono avere gli stessi timestamp e rilevamenti firstpass.")
    positive = radial.has_cyclone.eq(1)
    tracks = [df[["pred_lon", "pred_lat"]].where(positive) for df in (previous, radial)]
    positions = np.vstack([track[positive].to_numpy() for track in tracks])
    if not positions.size or not np.isfinite(positions).all():
        raise ValueError("Coordinate mancanti fra i rilevamenti positivi.")
    lo, hi = positions.min(axis=0), positions.max(axis=0)
    lon, lat = (lo + hi) / 2
    coslat = np.cos(np.radians(lat))
    height = max(1.7, (hi[1] - lo[1]) * 1.24, (hi[0] - lo[0]) * coslat * 1.24 / 1.48)
    width = height * 1.48 / coslat
    fig, ax = plt.subplots(figsize=(9, 6.8))
    fig.subplots_adjust(left=.085, right=.96, top=.83, bottom=.19)
    m = Basemap(projection="merc", llcrnrlat=lat-height/2, urcrnrlat=lat+height/2,
                llcrnrlon=lon-width/2, urcrnrlon=lon+width/2, resolution="i", ax=ax)
    m.drawmapboundary(fill_color="#eff5f7", linewidth=.6)
    m.fillcontinents(color="#e5dfd2", lake_color="#eff5f7")
    m.drawcoastlines(color="#766f62", linewidth=.7)
    m.drawcountries(color="#9a9388", linewidth=.5)
    step = 1 if width < 9 else 2
    m.drawmeridians(np.arange(-20, 50, step), labels=[0,0,0,1], color="#bac6ca", linewidth=.45, fontsize=9)
    m.drawparallels(np.arange(20, 60, step), labels=[1,0,0,0], color="#bac6ca", linewidth=.45, fontsize=9)

    valid = positive.to_numpy()
    coincide = valid[1:] & valid[:-1] & (np.diff(radial.index.values) == np.timedelta64(5, "m"))
    styles = [("#324a77", 2.8, 9, "Crop centrale"),
              ("#d55e00", 1.1, 3, "8 radiali + continuità passata")]
    labels = []
    for track, (color, linewidth, size, label) in zip(tracks, styles):
        xy = np.column_stack(m(*track.to_numpy().T))
        segments = np.stack((xy[:-1], xy[1:]), axis=1)[coincide]
        ax.add_collection(LineCollection(segments, colors=color, linewidths=linewidth, zorder=4))
        ax.scatter(*xy[valid].T, s=size, color=color, linewidths=0, zorder=4)
        labels.append(Line2D([], [], marker="o", color=color, linewidth=linewidth, markersize=4, label=label))
    fig.legend(handles=labels, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(.52,.06))
    fig.suptitle(f"{name}  |  Confronto delle traiettorie", x=.52, y=.96, fontsize=19)
    t = radial.index
    ax.set_title(f"{t[0]:%d/%m/%Y %H:%M} – {t[-1]:%d/%m/%Y %H:%M} UTC   ·   {positive.sum()} centri",
                 fontsize=10, pad=10)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, bbox_inches="tight", pad_inches=.18)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("radial", type=Path)
    parser.add_argument("--name", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    plot_comparison(load_track(args.previous), load_track(args.radial), args.name, args.output)
