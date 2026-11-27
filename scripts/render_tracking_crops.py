"""Compare all radial Videomae predictions, tile footprints and two saved selections."""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageColor, ImageDraw, ImageFont
from matplotlib.font_manager import FontProperties, findfont

from predict_firstpass_and_track_from_folder import (
    _get_coastline_polylines,
    resolve_ffmpeg_executable,
    tile_size as TILE,
)

# Clockwise order, starting from the center. One color per crop in every panel.
STYLES = {
    'center': ('Centro', '#ffffff'), 'north': ('N', '#44caff'),
    'northeast': ('NE', '#a4f2a0'), 'east': ('E', '#ffc043'),
    'southeast': ('SE', '#d69cff'), 'south': ('S', '#2bebc7'),
    'southwest': ('SO', '#ff91af'), 'west': ('O', '#ff7152'),
    'northwest': ('NO', '#a0a3ff'),
}
PANE = 690
PAD = 14
FRAME_W = 2 * PANE + 3 * PAD
FRAME_H = 664
BG = '#142230'
FG = '#f4f5f7'
FONT_PATH = findfont(FontProperties(family='DejaVu Sans'))
FONTS = {s: ImageFont.truetype(FONT_PATH, s) for s in (16, 19, 23)}

def text(draw, xy, label, size=16, color=FG):
    draw.text(xy, label, fill=color, font=FONTS[size])

def dot(draw, x, y, color):
    draw.ellipse((x-3, y-3, x+3, y+3), fill=color, outline='#141a21')

def choice(draw, x, y, history):
    if history:
        for width, color in [(5, '#101419'), (2, FG)]:
            draw.line((x-6,y-6,x+6,y+6), fill=color, width=width)
            draw.line((x-6,y+6,x+6,y-6), fill=color, width=width)
    else:
        for radius, color, width in [(10, '#101419', 5), (9, FG, 2)]:
            draw.ellipse((x-radius,y-radius,x+radius,y+radius), outline=color, width=width)

def read_selection(directory):
    return pd.read_csv(directory/'selected_tracking_crops.csv', parse_dates=['end_datetime']).set_index(
        'end_datetime', verify_integrity=True).sort_index()

def validate_selection(selected, candidates):
    expected = candidates.drop_duplicates('end_datetime').set_index('end_datetime').sort_index()
    if not selected.index.equals(expected.index) or not selected.is_positive.equals(expected.is_positive):
        raise ValueError('La timeline della selezione differisce da quella dei crop.')
    pos = selected[selected.is_positive.eq(1)]
    real = candidates[candidates.is_positive.eq(1)].set_index(['end_datetime', 'tile_folder'])
    rows = real.reindex(pd.MultiIndex.from_arrays([pos.index, pos.tile_folder]))
    cols = ['pred_x_global', 'pred_y_global']
    if rows[cols].isna().any().any() or not np.array_equal(rows[cols].values, pos[cols].values):
        raise ValueError('La selezione non corrisponde alle predizioni di queste tile.')

def draw_frame(ts, group, raw, coast, trails, active, selections, roles, bounds):
    canvas = Image.new('RGB', (FRAME_W, FRAME_H), BG)
    draw = ImageDraw.Draw(canvas)
    text(draw, (PAD, 6), f'{ts:%d/%m/%Y   %H:%M} UTC', 23)
    text(draw, (410, 11), f'{len(roles)-1} crop radiali + centro', 19)
    text(draw, (PAD, 48), 'Riquadri delle tile e centri stimati', 19)
    text(draw, (2*PAD+PANE, 48), 'Tracce di ogni crop dalla prima immagine del video', 19)
    x0, y0, x1, y1 = bounds
    scale = min(PANE/(x1-x0), 330/(y1-y0))
    viewport = (round((x1-x0)*scale), round((y1-y0)*scale))
    def xy(x,y):
        return (round((x-x0)*scale), round((y-y0)*scale))
    base = Image.fromarray(coast).crop(bounds).resize(viewport, Image.Resampling.BILINEAR)
    lines = base.copy()
    ld = ImageDraw.Draw(lines)
    edges = np.zeros((viewport[1], viewport[0]), np.uint16)
    for i,role in enumerate(roles):
        color = STYLES[role][1]
        for chunk in trails[role]:
            if len(chunk)>1:
                ld.line([xy(*pt) for pt in chunk], fill=color, width=2)
        if role not in active:
            continue
        r = active[role]
        ox, oy = int(r.tile_offset_x), int(r.tile_offset_y)
        mask = np.zeros(edges.shape, np.uint8)
        cv2.rectangle(mask,xy(ox,oy),xy(ox+TILE-1,oy+TILE-1),1,2)
        edges |= mask.astype(np.uint16) << i
        point = xy(r.pred_x_global,r.pred_y_global)
        dot(ld, *point, color)
    # On coincident sides alternate the colors along the true edge. Drawing
    # opaque rectangles in order would completely hide the central footprint.
    pixels = np.array(base)
    edge_y, edge_x = np.nonzero(edges)
    codes = edges[edge_y,edge_x]
    for code in np.unique(codes):
        colors = np.array([ImageColor.getrgb(STYLES[role][1]) for i,role in enumerate(roles) if code & (1 << i)])
        hit = codes == code
        y,x = edge_y[hit], edge_x[hit]
        pixels[y,x] = colors[((x+y)//6) % len(colors)]
    geom = Image.fromarray(pixels)
    gd = ImageDraw.Draw(geom)
    for role,r in active.items():
        dot(gd,*xy(r.pred_x_global,r.pred_y_global),STYLES[role][1])
    for row, history in zip(selections, (False, True)):
        if row.is_positive:
            choice(ld, *xy(row.pred_x_global,row.pred_y_global), history)
    left = PAD+(PANE-viewport[0])//2
    top = 80+(330-viewport[1])//2
    canvas.paste(geom, (left,top))
    canvas.paste(lines, (left+PANE+PAD,top))
    label_y = 420
    text(draw, (PAD, label_y), 'Tile attuali e rispettive tracce', 19)
    for label_x, row, history in zip((530, 945), selections, (False, True)):
        choice(draw, label_x, label_y+14, history)
        which = 'Continuità passata' if history else 'Consenso offline'
        role = STYLES[row.crop_role][0] if row.is_positive else 'inattivo'
        text(draw, (label_x+17,label_y+2), f'{which} · {role}', 16)
    thumb = 148
    gap = 8
    start = (FRAME_W-len(roles)*(thumb+gap)+gap)//2
    for j, role in enumerate(roles):
        x, y = start+j*(thumb+gap), 474
        label, color = STYLES[role]
        if role in active:
            r = active[role]
            ox,oy = int(r.tile_offset_x), int(r.tile_offset_y)
            if not (ox <= r.pred_x_global < ox+TILE and oy <= r.pred_y_global < oy+TILE):
                label += ' · fuori tile'
            crop = raw.crop((ox,oy,ox+TILE,oy+TILE)).resize((thumb,thumb),Image.Resampling.BILINEAR)
            cd = ImageDraw.Draw(crop)
            def local(px,py):
                return (round((px-ox)*thumb/TILE), round((py-oy)*thumb/TILE))
            for chunk in trails[role]:
                if len(chunk)>1:
                    cd.line([local(*pt) for pt in chunk], fill=color, width=2)
            dot(cd,*local(r.pred_x_global,r.pred_y_global),color)
            canvas.paste(crop,(x,y))
        text(draw, (x,y-22), label, 16, color)
        draw.rectangle((x,y,x+thumb-1,y+thumb-1), outline=color, width=2)
    status = 'Tracking attivo' if active else 'Firstpass sotto soglia'
    text(draw, (PAD,635), f'{status}   ·   P(presenza) {group.firstpass_presence_prob.iloc[0]:.3f}'.replace('.',','),16)
    return canvas

def render(run, history_dir, output, start, end, duration, ffmpeg):
    geometry = json.loads((run/'tracking_crop_geometry.json').read_text())
    history_geometry = json.loads((history_dir/'tracking_crop_geometry.json').read_text())
    if (geometry['selection'] != 'temporal_consensus_v1' or history_geometry['selection'] != 'past_continuity_v1'
        or (geometry['extra_crops'],geometry['radius_px']) != (history_geometry['extra_crops'],history_geometry['radius_px'])):
        raise ValueError('Confrontare consenso e storia sulla stessa geometria.')
    c = pd.read_csv(run/'_tmp_firstpass_clip_candidates.csv', parse_dates=['end_datetime'])
    raw = pd.read_csv(run/'_tmp_tracking_inference_predictions_tiles.csv')
    raw['tile_folder'] = raw.path.map(lambda p: Path(p).name)
    cols = ['tile_folder','pred_x_global','pred_y_global']
    c = c.merge(raw[cols].drop_duplicates(), how='left', on='tile_folder', validate='many_to_one')
    consensus, history = read_selection(run), read_selection(history_dir)
    for selected in (consensus, history):
        validate_selection(selected,c)
    if (c.loc[c.is_positive.eq(1),cols].isna().any().any() or
        c[c.is_positive.eq(1)].duplicated(['end_datetime','crop_role']).any()):
        raise ValueError('Predizioni mancanti o ruoli duplicati.')
    roles = (list(STYLES) if geometry['extra_crops'] == 8
             else ['center', 'north', 'east', 'south', 'west'])
    start = pd.Timestamp(start) if start else consensus.index.min()
    end = pd.Timestamp(end) if end else consensus.index.max()
    c = c[c.end_datetime.between(start,end)]
    groups = c.groupby('end_datetime',sort=True)
    if not len(groups) or not np.isfinite(duration) or duration <= 0:
        raise ValueError('Finestra vuota o durata non valida.')
    pos = c[c.is_positive.eq(1)]
    with Image.open(c.end_orig_path.iloc[0]) as first:
        w,h = first.size
    xmin = max(0,int(pos.tile_offset_x.min())-12) if len(pos) else 0
    xmax = min(w,int(pos.tile_offset_x.max())+TILE+12) if len(pos) else w
    coastlines = _get_coastline_polylines(w,h)
    trails = {role: [] for role in roles}
    last = {}
    exe = resolve_ffmpeg_executable(ffmpeg)
    if exe is None:
        raise FileNotFoundError('ffmpeg')
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as td:
        mp4 = Path(td)/'video.mp4'
        cmd = [exe,'-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{FRAME_W}x{FRAME_H}',
               '-framerate',str(len(groups)/duration),'-i','pipe:0','-c:v','libx264','-crf','18','-threads','4',
               '-pix_fmt','yuv420p','-movflags','+faststart',str(mp4)]
        with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
            try:
                for ts,group in groups:
                    with Image.open(group.end_orig_path.iloc[0]) as source:
                        image = source.convert('RGB')
                    coast = np.array(image)
                    for contour in coastlines:
                        cv2.polylines(coast,[contour],False,(184,190,184),1,cv2.LINE_AA)
                    active = {r.crop_role:r for r in group[group.is_positive.eq(1)].itertuples()}
                    for role,r in active.items():
                        if role not in last or ts-last[role] != pd.Timedelta(minutes=5):
                            trails[role].append([])
                        trails[role][-1].append((r.pred_x_global,r.pred_y_global))
                        last[role] = ts
                    frame = draw_frame(ts,group,image,coast,trails,active,(consensus.loc[ts],history.loc[ts]),
                                       roles,(xmin,0,xmax,h))
                    proc.stdin.write(frame.tobytes())
            finally:
                proc.stdin.close()
            if proc.wait():
                raise RuntimeError('Codifica MP4 fallita.')
        mp4.replace(output)
    print(f'{output}: {len(groups)} frame, {duration:g} s')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True,help='Run con consenso offline.')
    parser.add_argument('--history-dir',type=Path,required=True,help='Run con selezione history.')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--start')
    parser.add_argument('--end')
    parser.add_argument('--duration-seconds',type=float,default=15)
    parser.add_argument('--ffmpeg-path')
    args = parser.parse_args()
    render(args.run_dir,args.history_dir,args.output,args.start,args.end,args.duration_seconds,args.ffmpeg_path)
