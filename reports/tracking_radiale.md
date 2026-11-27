# Tracking radiale di Demetra

## Scelta operativa

Per i cicloni del confronto usiamo il checkpoint firstpass e il checkpoint VideoMAE indicati nel README, una tile centrale e otto tile radiali. Ogni punto della traccia è una predizione effettiva di VideoMAE su una clip di 16 immagini. Il firstpass determina la presenza del ciclone e il centro di ricerca. La selezione usa solo l'istante corrente e i punti precedenti. La configurazione a crop singolo rimane disponibile come riferimento.

| Argomento della pipeline | Valori e uso |
|---|---|
| `--tracking-extra-crops` | `0` (default) per il solo crop centrale, `4` per aggiungere N/E/S/O, `8` per aggiungere anche le quattro diagonali. |
| `--tracking-crop-radius-px` | Raggio in pixel sulla griglia originale, default 80. In diagonale lo spostamento è di 57 pixel per asse. Le tile misurano 224 × 224 pixel. Ai bordi i crop aggiuntivi vengono riportati nell'immagine e deduplicati. |
| `--input_start`, `--input_end` | Limiti inclusivi delle immagini lette dall'inferenza da cartella. Con una cadenza di cinque minuti servono 75 minuti di contesto per ottenere la prima clip completa. |
| `--output_start`, `--output_end` | Limiti inclusivi dei timestamp restituiti nella traccia e nel video. |
| `--video-duration-seconds` | Imposta la durata di riproduzione usando tutti i frame della finestra. `--video_tracking_dot_only` mostra il solo punto del tracking. |

I due argomenti dei crop sono disponibili sia in `predict_firstpass_and_track_from_folder.py` sia in `download_and_track_range.py`. Per il tracking radiale da una cartella di immagini si usa:

```bash
python scripts/predict_firstpass_and_track_from_folder.py \
  --input_dir /percorso/frame --output_dir /percorso/nuova_run \
  --tracking-extra-crops 8 --tracking-crop-radius-px 80 --firstpass_threshold 0.2
```

L'inferenza salva le predizioni delle singole tile, la tile scelta a ogni istante e il CSV geografico finale. La cache identifica geometria e selettore per evitare di riprendere accidentalmente una run storica differente.

## Come viene scelto il centro

All'inizio di un segmento positivo manca una storia del moto. Il selettore usa le predizioni spazialmente concordi del primo frame. Dai passi successivi proietta la posizione precedente usando la mediana degli ultimi tre spostamenti disponibili, limitata a 20 pixel per passo. Tutti i punti validi dentro la propria tile possono vincere. La distanza dalla posizione prevista domina il costo; il margine dal bordo e il supporto di altri crop incidono sulle scelte ravvicinate. Un'interruzione fra due timestamp positivi azzera la storia.

## Esperimento su Jolina

Finestra dal 16 marzo 2026 alle 05:00 UTC al 18 marzo alle 07:10 UTC, a cinque minuti. I 603 frame comprendono 596 rilevamenti positivi consecutivi, quindi 595 spostamenti misurabili. Per confrontare quattro e otto radiali abbiamo riusato le cinque stime comuni e calcolato le quattro diagonali con lo stesso checkpoint.

| Crop aggiuntivi | Selezione | 95° percentile degli spostamenti | Salto massimo | Salti oltre 25 km |
|---:|---|---:|---:|---:|
| 4 | Consenso offline | 13,16 km | 108,52 km | 11 |
| 4 | Continuità passata | 9,35 km | 44,61 km | 3 |
| 8 | Consenso offline | 9,53 km | 59,79 km | 2 |
| 8 | Continuità passata | 8,07 km | 20,73 km | 0 |

Alle 02:50 UTC del 18 marzo la spirale era a sud del crop centrale. Con quattro radiali il consenso offline sceglieva il ramo centrale/est. La storia manteneva il crop sud; con otto radiali, anche sud-est e sud-ovest fornivano punti entro circa 4 e 7 pixel dalla stima sud. Alle 06:55 la distanza dal centro della spirale individuato a vista era circa 21 pixel per la selezione a otto radiali, contro circa 83 per il consenso a quattro. La misura visiva è indicativa. Gli spostamenti misurano la regolarità della traccia; l'errore di localizzazione richiede posizioni indipendenti.

L'implementazione offline e il confronto diagnostico originale restano consultabili nello [snapshot dello studio](https://github.com/dandarm/Demetra/tree/a1a927d). La CLI operativa applica automaticamente la continuità passata a ogni configurazione radiale.
