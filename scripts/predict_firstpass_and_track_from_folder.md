# Predict FirstPass And Track From Folder

Questo documento descrive lo script `scripts/predict_firstpass_and_track_from_folder.py`, che unisce:

1. inferenza **first-pass** su frame Mediterraneo stretched;
2. creazione di videotile HR (16 frame) centrate sul centro first-pass;
3. inferenza **tracking VideoMAE** sulle sole clip positive.

## Flusso

1. Legge i frame originali da `--input_dir` (atteso timestamp nel filename `YYYYMMDD_HHMM`).
2. Crea copie stretched SxS temporanee per il first-pass.
3. Esegue first-pass e ottiene `presence_prob`, `x_g`, `y_g`.
4. Back-projecta il centro nello spazio originale (`x_orig`, `y_orig`).
5. Costruisce clip di 16 frame a intervalli di 5 minuti. Ogni frame può terminare una nuova clip.
6. Per ogni clip positiva (`presence_prob >= --firstpass_threshold`):
   - calcola offset tile centrato sul centro first-pass;
   - salva folder tile con nome `DD-MM-YYYY_HHMM_offsetX_offsetY`;
   - salva i 16 frame crop `img_00001.png ... img_00016.png`.
7. Esegue tracking VideoMAE su queste folder.
8. Produce CSV finale per timeframe: `datetime, has_cyclone, pred_lat, pred_lon`.

## Argomenti principali

- `--input_dir`: cartella frame Mediterraneo full-resolution.
- `--input_start` / `--input_end`: limiti inclusivi `YYYY-MM-DD HH:MM` per selezionare la finestra di un evento dentro una cartella mensile condivisa.
- `--output_start` / `--output_end`: limiti inclusivi della traccia CSV e del video. I frame prima di `--output_start` restano nell'input per completare la prima clip di 16 immagini; servono 15 frame precedenti a intervalli di 5 minuti.
- `--output_dir`: root output pipeline.
- `--firstpass_model_path`: checkpoint first-pass.
- `--tracking_model_path`: checkpoint tracking VideoMAE.
- `--firstpass_threshold`: soglia presenza first-pass per selezione clip.
- `--firstpass_image_size`: lato immagini stretched per first-pass (default 224).
- `--num_frames`: numero frame per clip/tile (default 16).
- `--tile_size`: lato tile HR (default 224).
- `--standard_tiling`: opzionale; il default usa un crop centrato sul centro first-pass, mentre questa opzione seleziona una tile della griglia standard.
- `--manos_file`: GT opzionale per tracking.
- `--make_video`: genera anche il video ROI-firstpass finale.
- `--video_coastlines`: se attivo, disegna le linee di costa nel video finale.
- `--video_tracking_dot_only`: nel video finale nasconde box e rombo first-pass e lascia solo il dot rosso del tracking VideoMAE.
- `--video-fps`: frame rate del video finale (default: `10`); può essere decimale, ad es. `40.2` per 603 frame in 15 secondi.
- `--video-duration-seconds`: imposta una durata finale e calcola automaticamente il frame rate da tutti i frame della finestra di output.
- `--tracking_predictions_csv`: usa un CSV tile VideoMAE esplicito; il rendering verifica che ogni tile candidata positiva abbia la predizione corrispondente.
- `--only_video`: crea solo MP4 da frame già renderizzati (richiede `--make_video`).
- `--force`: forza il ricalcolo delle prediction e del video eliminando cache e artefatti derivati, ma mantiene `output_dir/_tmp_firstpass_stretched`.
- `--video_name`: nome base del file video.
- `--ffmpeg_path`: path opzionale per ffmpeg.

## Output

- `output_dir/_tmp_firstpass_manifest.csv`
- `output_dir/_tmp_firstpass_predictions.csv`
- `output_dir/_tmp_firstpass_clip_candidates.csv`
- `output_dir/firstpass_tiles/<DD-MM-YYYY_HHMM_offx_offy>/img_*.png`
- `output_dir/firstpass_tiles_tracking_overlay/<DD-MM-YYYY_HHMM_offx_offy>/img_*.png` (stesse tile con dot rosso tracking su tutti i frame)
- `output_dir/_tmp_tracking_inference_predictions_tiles.csv`
- `output_dir/tracking_inference_predictions.csv` (finale timeframe)
- `output_dir/<video_name>.mp4` (se `--make_video`)
- `output_dir/anim_frames_<video_name>/frame_*.png` (frame del video)

## Esempio

```bash
python3 scripts/predict_firstpass_and_track_from_folder.py \
  --input_dir /path/to/source_dataset/2023 \
  --output_dir ../airmassRGB/firstpass_track \
  --firstpass_model_path trained_models/firstpass_model.ckpt \
  --tracking_model_path trained_models/checkpoint_new_tracking2_model_only.pth \
  --firstpass_threshold 0.2 \
  --make_video \
  --video_name mediterraneo_firstpass_track
```

Per rigenerare frame + MP4 senza rifare l'inferenza, basta rilanciare lo script con lo stesso `--output_dir` e `--make_video`:

```bash
python3 scripts/predict_firstpass_and_track_from_folder.py \
  --input_dir /path/to/source_dataset/2023 \
  --output_dir ../airmassRGB/firstpass_track \
  --make_video \
  --video_tracking_dot_only \
  --video_name mediterraneo_tracking_only
```

Per forzare un ricalcolo completo delle prediction mantenendo gli stretched già preparati:

```bash
python3 scripts/predict_firstpass_and_track_from_folder.py \
  --input_dir /path/to/source_dataset/2023 \
  --output_dir ../airmassRGB/firstpass_track \
  --force \
  --make_video
```

## Note

- `source_dataset` è organizzato in sottocartelle `anno/mese`; la raccolta dei frame sotto `--input_dir` è ricorsiva.
- Lo script usa solo tile first-pass positive per il tracking HR.
- Il naming tile e il formato frame sono compatibili con `track_from_folder.py`.
- Il video `--make_video` non usa il mosaico 12 tile VideoMAE: renderizza il frame originale e disegna un solo riquadro rosso (ROI) quando la detection first-pass è positiva.
- Con `--video_tracking_dot_only`, nel video finale vengono soppressi sia il riquadro rosso della ROI sia il rombo rosso del first-pass; resta il solo dot rosso del tracking.
- Il video viene renderizzato su **tutti** i frame disponibili in `input_dir` (es. ogni 5 minuti); tra due predizioni consecutive mantiene marker e stato dell'ultimo timestamp predetto.
- Overlay marker nel video: rombo rosso = centro coarse first-pass, punto rosso = predizione tracking VideoMAE (globale), punto verde = GT da `manos_file` quando disponibile.
- Nel CSV finale, `pred_lat/pred_lon` usano il tracking quando disponibile; se assente (es. `has_cyclone=0`) viene mantenuta la stima coarse first-pass.
- Le copie stretched temporanee vengono mantenute in `output_dir/_tmp_firstpass_stretched`.
- Con `--force`, lo script rimuove solo cache di prediction/video (`tracking_inference_predictions.csv`, tmp tracking/first-pass derivati, `firstpass_tiles`, `anim_frames_*`, MP4) e lascia intatti gli stretched.
- Caching automatico: se esistono i file tmp (`_tmp_firstpass_predictions.csv`, `_tmp_tracking_inference_predictions_tiles.csv`) non vengono ricalcolati; se esiste gia `tracking_inference_predictions.csv`, il video viene comunque rigenerato leggendo i CSV temporanei presenti.
- Un cambio di `--standard_tiling` richiede predizioni VideoMAE calcolate sulle nuove tile: il vecchio CSV di tracking con nomi tile differenti non è riutilizzabile per quel rendering.
- Le tile originali in `firstpass_tiles` non vengono modificate: l'overlay tracking viene scritto in una cartella separata.

### Ricerca intorno al centro first-pass

Per una clip positiva, `--tracking-extra-crops 4 --tracking-crop-radius-px 80`
aggiunge quattro tile da 224 pixel a nord, est, sud e ovest del crop centrato.
Con `--tracking-extra-crops 8` aggiunge anche NE, SE, SO e NO sullo stesso
cerchio (57 pixel su ciascun asse per un raggio di 80 pixel).
Le tile aggiuntive vengono riportate entro i bordi dell'immagine e i duplicati
vengono scartati. Il default `--tracking-extra-crops 0` usa una sola tile.
Per confrontare le modalità usare cartelle di output distinte.

Il selettore predefinito `--tracking-selection consensus` lavora offline, in coordinate globali, su segmenti consecutivi a
cinque minuti. A ogni istante considera i membri dei gruppi più numerosi in cui
ogni coppia dista al massimo 20 pixel. Preferisce stime interne alla tile e
vicine agli altri membri. Fra le alternative sceglie la sequenza a costo minimo
per l'intero segmento, penalizzando gli spostamenti superiori a 20 pixel per passo.
Ogni punto è una predizione effettiva di VideoMAE.

In assenza di una coppia concorde, il crop centrale è il fallback. Se due istanti
di consenso distanti al massimo 75 minuti delimitano il disaccordo, il selettore
può usare anche gli altri crop in quell'intervallo. Un frame negativo o una
lacuna interrompono il segmento. `selected_tracking_crops.csv` registra tile
scelta, numero di voti (`support`) e motivo (`selection`). Le predizioni
individuali restano in `_tmp_tracking_inference_predictions_tiles.csv`.

### Continuità con la traccia passata

Con `--tracking-selection history`, il primo centro di ogni segmento viene
scelto per consenso spaziale. Per i frame successivi si proietta il centro
precedente di un passo, usando la mediana degli ultimi tre spostamenti
disponibili (al massimo 20 pixel per passo). Ogni tile valida può vincere.
Al costo di distanza si aggiunge un quarto della distanza mancante al margine
di 20 pixel dal bordo. Ogni altro centro entro 20 pixel riduce il costo di
2 pixel, fino a 4 pixel complessivi. La selezione salva la predizione reale
della tile vincente; la proiezione serve soltanto a scegliere la tile.
Un'interruzione nella sequenza positiva azzera la storia.

Per visualizzare due selezioni calcolate sulle stesse tile, salvare le run in
cartelle distinte e usare il comando seguente dalla root del repository.

```bash
python scripts/render_tracking_crops.py \
  --run-dir /percorso/consenso --history-dir /percorso/storia \
  --output /percorso/confronto.mp4 --duration-seconds 15
```

`--start` e `--end` limitano la finestra visualizzata. I riquadri mostrano
la geometria al timestamp corrente. Le linee colorate collegano le stime di
una stessa direzione nella finestra visualizzata e si interrompono in caso di
lacune. Il cerchio indica la selezione offline e la croce la selezione causale
salvata sull'intera sequenza.
