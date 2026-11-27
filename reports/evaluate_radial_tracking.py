"""Reproduce the four-event comparison from saved pipeline outputs."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Geod

GEOD = Geod(ellps="WGS84")
# Rolf and Ianos are CL7 cyclones 1328 and 1702; Daniel is ERA5 cyclone 46218.
REFERENCES = {"rolf": (7001328, "CL7"), "ianos": (7001702, "CL7"), "daniel": (46218, "ERA5")}
REFERENCE_FILE = (Path(__file__).resolve().parents[1] / "moduli/videomae/medicane_data_input"
                  / "medicanes_new_windows.csv")


def km(p, q):
    return GEOD.inv(*p.T, *q.T)[2] / 1000


def evaluate(event, base, radial, references):
    old, new = [pd.read_csv(p/"tracking_inference_predictions.csv", parse_dates=["datetime"])
                .set_index("datetime", verify_integrity=True).sort_index() for p in (base, radial)]
    selected = pd.read_csv(radial/"selected_tracking_crops.csv", parse_dates=["end_datetime"])
    selected = selected.set_index("end_datetime", verify_integrity=True).sort_index()
    if (not old.index.equals(new.index) or not old.has_cyclone.equals(new.has_cyclone)
            or not new.index.equals(selected.index) or not selected.is_positive.equals(new.has_cyclone)):
        raise ValueError(f"{event}: le serie hanno timeline o rilevamenti differenti")
    valid = new.has_cyclone.eq(1).to_numpy()
    adjacent = valid[1:] & valid[:-1] & (np.diff(new.index.values) == np.timedelta64(5, "m"))
    measures = dict(event=event, frames=len(new), positive=int(valid.sum()), pairs_5min=int(adjacent.sum()))
    ident, source = REFERENCES.get(event, (None, None))
    ref = references.loc[(references.id_final == ident) & (references.source == source)].set_index("time")
    shared_times = new.index[valid].intersection(ref.index)
    measures.update(ref_source=source, ref_count=len(shared_times))
    for name, track in [("central", old), ("radial", new)]:
        coords = track[["pred_lon", "pred_lat"]]
        points = coords.to_numpy()
        if not np.isfinite(points[valid]).all():
            raise ValueError(f"{event}: centro mancante")
        jumps = km(points[:-1][adjacent], points[1:][adjacent])
        measures[f"{name}_max_km"] = jumps.max()
        measures[f"{name}_p95_km"] = np.percentile(jumps, 95)
        measures[f"{name}_over_25km"] = int((jumps > 25).sum())
        if len(shared_times):
            errors = km(coords.loc[shared_times].to_numpy(), ref.loc[shared_times, ["lon", "lat"]].to_numpy())
            measures[f"{name}_ref_mean_km"] = errors.mean()
            measures[f"{name}_ref_median_km"] = np.median(errors)

    candidates = pd.read_csv(radial/"_tmp_firstpass_clip_candidates.csv", parse_dates=["end_datetime"])
    raw = pd.read_csv(radial/"_tmp_tracking_inference_predictions_tiles.csv")
    raw["tile_folder"] = raw.path.map(lambda p: Path(p).name)
    positive = candidates[candidates.is_positive.eq(1)]
    data = positive.merge(raw, on="tile_folder", how="left", validate="one_to_one", indicator=True)
    if not data._merge.eq("both").all():
        raise ValueError(f"{event}: predizioni di tile mancanti")
    check = raw.set_index("tile_folder").loc[selected.loc[valid, "tile_folder"]]
    if not np.allclose(check[["pred_lon","pred_lat"]], new.loc[valid, ["pred_lon","pred_lat"]]):
        raise ValueError(f"{event}: il CSV finale non contiene le predizioni delle tile selezionate")

    in_tile = data.pred_x.between(0, 223) & data.pred_y.between(0, 223)
    # Compare pairs within the same clip in full-image coordinates, independently of the selector.
    distances = []
    for _, group in data[in_tile].groupby("end_datetime"):
        xy = group[["pred_x_global", "pred_y_global"]].to_numpy()
        i, j = np.triu_indices(len(xy), k=1)
        distances.extend(np.linalg.norm(xy[i] - xy[j], axis=1))
    dist = np.asarray(distances)
    measures.update(tiles=len(data), outside_tile=int((~in_tile).sum()), valid_tile_pairs=len(dist),
                    pair_agreement_20px_pct=100*(dist <= 20).mean(),
                    pair_median_px=np.median(dist), pair_p95_px=np.percentile(dist,95))
    return measures


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Cartella tracking_output")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--events", nargs="+", choices=["jolina", *REFERENCES],
                        default=["jolina", "ianos", "rolf", "daniel"])
    args = parser.parse_args()
    refs = pd.read_csv(REFERENCE_FILE, parse_dates=["time"])
    results = []
    for name in args.events:
        root = args.root/name
        radial = root/("test_8_radiali_storia" if name == "jolina" else "otto_radiali_storia")
        results.append(evaluate(name, root/"centered_full_window", radial, refs))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(args.output, index=False)
