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

A ogni timestamp il tracker conserva una sola ipotesi. Il punteggio per una predizione valida è la distanza dalla posizione proiettata, più `0,25 × max(0, 20 − margine)`, meno due pixel per ciascuna delle prime due altre predizioni entro 20 pixel. Il margine è la distanza in pixel dal bordo più vicino della tile. A parità esatta di punteggio prevale l'ordine di generazione. Le ipotesi alternative rimangono nel CSV delle tile e il punto scelto aggiorna la storia del passo successivo.

Su Jolina alle 02:50 UTC del 18 marzo le tile sud-ovest, sud-est e sud avevano tutte lo stesso supporto. I rispettivi centri distavano 1,0, 4,1 e 6,4 pixel dalla posizione proiettata. Il selettore ha scelto il centro sud-ovest. Due traiettorie plausibili ma separate possono creare un'ambiguità persistente, poiché la storia evolve sul solo ramo scelto.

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

## Confronto con le mappe precedenti

La traccia di riferimento di ogni mappa proviene da `centered_full_window/tracking_inference_predictions.csv`, la stessa sorgente usata nelle mappe statiche precedenti. La curva blu mostra il crop singolo centrato sul firstpass; la curva arancione mostra otto radiali più il centro con continuità passata. Le mappe uniscono solo centri positivi consecutivi distanti cinque minuti. Il confronto richiede identici timestamp e identici rilevamenti firstpass.

Mappe a risoluzione piena: [Jolina](figure/tracking_radiale/jolina.png) · [Ianos](figure/tracking_radiale/ianos.png) · [Rolf](figure/tracking_radiale/rolf.png) · [Daniel](figure/tracking_radiale/daniel.png).

Nel batch abbiamo riutilizzato le predizioni delle tile in comune. Per Ianos erano disponibili il centro e le quattro cardinali. Per Rolf e Daniel era disponibile il solo centro. Le altre tile sono state inferite con VideoMAE in FP32, batch di otto, sugli stessi 16 frame. In ciascuno dei tre eventi abbiamo verificato su tre clip che il tensore ottenuto ritagliando i frame in memoria fosse identico, elemento per elemento, a quello ottenuto leggendo i PNG delle tile preesistenti.

Per riprodurre una mappa passando i due CSV geografici della pipeline:

```bash
python scripts/plot_tracking_comparison.py \
  /percorso/precedente/tracking_inference_predictions.csv \
  /percorso/otto_radiali_storia/tracking_inference_predictions.csv \
  --name Ianos --output mappe_tracce/confronto_8_radiali_storia/ianos.png
```

Per riprodurre le metriche dagli output dei quattro eventi:

```bash
python reports/evaluate_radial_tracking.py /percorso/tracking_output \
  --output /percorso/tracking_output/mappe_tracce/confronto_8_radiali_storia/metriche.csv
```

### Quando la storia mantiene il ramo sbagliato

Su Rolf il 6 novembre 2011 alle 05:00 UTC la tile sud-est fornisce un punto a 1,0 pixel dalla posizione proiettata. La tile sud-ovest conferma quel ramo. Il crop centrale cade a 34,7 pixel dalla proiezione ma ha altre cinque stime entro 20 pixel. La continuità sceglie sud-est. A quell'ora il punto sud-est dista 138,7 km da CL7, il centrale 11,4 km e quello ovest 4,7 km. Alle 09:00 la selezione torna al centro e le due posizioni coincidono. Questo episodio mostra come una scelta iniziale possa propagarsi anche in presenza di un gruppo alternativo ben supportato.

### Regolarità, localizzazione e sensibilità alle traslazioni

Gli spostamenti sono distanze geodetiche WGS84 fra centri adiacenti a cinque minuti. La valutazione geografica usa solo i timestamp positivi con un riferimento esattamente coincidente. Per Ianos e Rolf il riferimento è CL7, per Daniel è ERA5. Per Jolina disponiamo del riscontro visivo descritto sopra.

| Evento | Centri / frame | Salto massimo, centrale → radiale | Salti >25 km, centrale → radiale | Riferimento agli stessi orari | Errore medio, centrale → radiale |
|---|---:|---:|---:|---|---:|
| Jolina | 596 / 603 | 178,7 → 20,7 km | 21 → 0 | — | — |
| Ianos | 1103 / 1103 | 101,0 → 16,4 km | 5 → 0 | CL7, 92 punti | 24,22 → 24,07 km |
| Rolf | 687 / 687 | 20,7 → 46,0 km | 0 → 4 | CL7, 58 punti | 19,73 → 35,53 km |
| Daniel | 1397 / 1425 | 37,0 → 20,0 km | 7 → 0 | ERA5, 116 punti | 21,84 → 24,07 km |

Per misurare la sensibilità di VideoMAE alla traslazione abbiamo confrontato, a ogni timestamp, tutte le coppie di predizioni che cadono nella rispettiva tile. Le distanze sono in coordinate globali dell’immagine originale. La percentuale è calcolata sul totale delle coppie valide dell’evento; i crop sovrapposti osservano in parte gli stessi pixel.

| Evento | Predizioni fuori tile / totale | Coppie valide | Coppie entro 20 px | Distanza mediana | 95° percentile |
|---|---:|---:|---:|---:|---:|
| Jolina | 341 / 5364 | 18766 | 57,2% | 15,8 px | 143,4 px |
| Ianos | 185 / 9927 | 38282 | 90,8% | 4,0 px | 31,4 px |
| Rolf | 0 / 6183 | 24732 | 72,0% | 9,4 px | 99,5 px |
| Daniel | 777 / 12573 | 44138 | 81,8% | 7,3 px | 36,5 px |

Il salto massimo scende su Jolina, Ianos e Daniel. Su Daniel l’errore medio rispetto a ERA5 aumenta di 2,22 km. Su Rolf peggiorano sia il salto massimo sia l’errore medio rispetto a CL7. L’accordo tra le tile dipende dall’evento e raggiunge il valore più alto su Ianos.
