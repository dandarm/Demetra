"""Radial crop geometry and selection in full-image pixel coordinates."""
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd


def radial_candidates(candidates, radius, width, height, size, extra_crops=4):
    if extra_crops not in (4, 8):
        raise ValueError('Radial geometry requires four or eight additional crops')
    offsets = [('north', 0, -radius), ('east', radius, 0),
               ('south', 0, radius), ('west', -radius, 0)]
    if extra_crops == 8:
        diagonal = round(radius / np.sqrt(2))
        offsets.extend([('northeast', diagonal, -diagonal), ('southeast', diagonal, diagonal),
                        ('southwest', -diagonal, diagonal), ('northwest', -diagonal, -diagonal)])
    rows = []
    for row in candidates.to_dict('records'):
        row['crop_role'] = 'center'
        rows.append(row)
        if not row['is_positive']:
            continue
        x, y = int(row['tile_offset_x']), int(row['tile_offset_y'])
        seen = {(x, y)}
        for role, dx, dy in offsets:
            ox = min(max(0, x + dx), width - size)
            oy = min(max(0, y + dy), height - size)
            if (ox, oy) in seen:
                continue
            seen.add((ox, oy))
            name = f"{row['end_datetime']:%d-%m-%Y_%H%M}_{ox}_{oy}"
            rows.append(dict(row, tile_offset_x=ox, tile_offset_y=oy,
                             tile_folder=name, crop_role=role))
    return pd.DataFrame(rows)


def _join_predictions(candidates, tracking):
    data = candidates.copy()
    data['support'] = 0
    data['selection'] = 'negative'
    pred = tracking.copy()
    pred['tile_folder'] = pred.path.map(lambda p: Path(p).name)
    columns = ['tile_folder', 'pred_x', 'pred_y', 'pred_x_global', 'pred_y_global']
    # DistributedSampler can repeat the final clip to balance ranks.
    positions = pred.reindex(columns=columns).drop_duplicates()
    data = data.merge(positions, how='left', on='tile_folder', validate='many_to_one')
    return data


def _frame_options(group, size, tolerance):
    """Costs are expressed in image pixels. Consider only the strongest cliques."""
    xy = group[['pred_x_global', 'pred_y_global']].to_numpy(dtype=float)
    local = group[['pred_x', 'pred_y']].to_numpy(dtype=float)
    margins = np.minimum(local, size - 1 - local).min(axis=1)
    valid = np.flatnonzero(np.isfinite(xy).all(axis=1) & (margins >= 0))
    distances = np.linalg.norm(xy[:, None] - xy[None, :], axis=2)
    for support in range(len(valid), 1, -1):
        clusters = [c for c in combinations(valid, support)
                    if distances[np.ix_(c, c)].max() <= tolerance]
        if clusters:
            indices = np.array(sorted({i for c in clusters for i in c}))
            costs = np.array([min(distances[i, list(c)].mean() for c in clusters if i in c)
                              for i in indices])
            costs += np.maximum(0, tolerance - margins[indices])
            return group.index.to_numpy()[indices], xy[indices], costs, support

    center = np.flatnonzero(group.crop_role.eq('center'))[0]
    if center not in valid:
        raise ValueError('Invalid central tracking prediction')
    # With no consensus, equally weight the actual tile predictions.
    # The central tile is first and wins exact ties.
    costs = np.zeros(len(valid))
    return group.index.to_numpy()[valid], xy[valid], costs, 1


def _solve_segment(data, groups, size):
    """Minimum-cost sequence of real tile predictions on one uninterrupted detection."""
    options = [_frame_options(group, size, 20) for group in groups]
    supported = np.array([item[3] >= 2 for item in options])
    parents = []
    prev_xy = prev_costs = None
    # A bounded interior disagreement may be resolved from both ends offline.
    # Use the 75-minute span already observed by one VideoMAE clip as the limit.
    anchors = np.flatnonzero(supported)
    for i, (ids, xy, costs, support) in enumerate(options):
        if support == 1:
            right = np.searchsorted(anchors, i)
            if right == 0 or right == len(anchors) or anchors[right] - anchors[right - 1] > 15:
                central = groups[i].index[groups[i].crop_role.eq('center')][0]
                mask = ids == central
                ids, xy, costs = ids[mask], xy[mask], costs[mask]
        if prev_xy is not None:
            travel = np.linalg.norm(prev_xy[:, None] - xy[None, :], axis=2)
            # Penalize large discontinuities faster than ordinary displacement.
            transitions = prev_costs[:, None] + travel + np.maximum(0, travel - 20)**2 / 20
            best = transitions.argmin(axis=0)
            costs = costs + transitions[best, np.arange(len(ids))]
        else:
            best = np.zeros(len(ids), dtype=int)
        parents.append((ids, best, support))
        prev_xy, prev_costs = xy, costs

    pick = int(prev_costs.argmin())
    selected = []
    for ids, best, support in reversed(parents):
        idx = ids[pick]
        status = 'temporal_consensus' if support > 1 else (
            'central_fallback' if data.at[idx, 'crop_role'] == 'center' else 'temporal_fallback')
        data.loc[idx, ['support', 'selection']] = [support, status]
        selected.append(idx)
        pick = best[pick]
    return selected


def _select_from_history(data, groups, size):
    """Choose a real detection using only this frame and earlier selections."""
    keep = []
    history = []
    last_time = None
    tolerance = 20.0
    for group in groups:
        ts = pd.Timestamp(group.end_datetime.iloc[0])
        if last_time is None or ts - last_time != pd.Timedelta(minutes=5):
            history.clear()
        xy = group[['pred_x_global', 'pred_y_global']].to_numpy(dtype=float)
        local = group[['pred_x', 'pred_y']].to_numpy(dtype=float)
        margins = np.minimum(local, size - 1 - local).min(axis=1)
        valid = np.flatnonzero(np.isfinite(xy).all(axis=1) & (margins >= 0))
        if not len(valid):
            raise ValueError(f'No valid tracking prediction at {ts}')
        if not history:
            ids, _, costs, support = _frame_options(group, size, tolerance)
            idx = ids[costs.argmin()]
            reason = 'history_start'
        else:
            predicted = history[-1]
            if len(history) >= 2:
                velocity = np.median(np.diff(history, axis=0), axis=0)
                predicted = predicted + velocity * min(1., tolerance / max(1., np.linalg.norm(velocity)))
            points = xy[valid]
            neighbours = (np.linalg.norm(points[:, None] - points[None, :], axis=2) <= tolerance).sum(axis=1)
            # Agreement breaks near ties; an isolated detection remains eligible.
            distance = np.linalg.norm(points - predicted, axis=1)
            cost = distance + 0.25 * np.maximum(0, tolerance - margins[valid])
            cost -= 2 * np.minimum(neighbours - 1, 2)
            pick = int(cost.argmin())
            idx = group.index[valid[pick]]
            support = neighbours[pick]
            reason = 'past_continuity'
        data.loc[idx, ['support', 'selection']] = [support, reason]
        history.append(xy[group.index.get_loc(idx)])
        history = history[-4:]
        last_time = ts
        keep.append(idx)
    return keep


def select_sequence(candidates, tracking, size, method='consensus'):
    data = _join_predictions(candidates, tracking)
    keep = data.index[data.is_positive.eq(0)].tolist()
    positive = data[data.is_positive.eq(1)]
    groups = [g for _, g in positive.groupby('end_datetime', sort=True)]
    if method == 'history':
        keep.extend(_select_from_history(data, groups, size))
        return data.loc[keep].sort_values('end_datetime').reset_index(drop=True)
    if method != 'consensus':
        raise ValueError(f'Unknown tracking selection: {method}')
    segment = []
    previous = None
    for group in groups:
        ts = pd.Timestamp(group.end_datetime.iloc[0])
        if segment and ts - previous != pd.Timedelta(minutes=5):
            keep.extend(_solve_segment(data, segment, size))
            segment.clear()
        segment.append(group)
        previous = ts
    if segment:
        keep.extend(_solve_segment(data, segment, size))
    return data.loc[keep].sort_values('end_datetime').reset_index(drop=True)
