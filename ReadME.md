# TESI_ASPAL — Modelli di Scelta Discreta (CL, RF, TasteNet)

Repository per costruzione dataset, preprocessing, stima e confronto di 3 modelli di scelta discreta:

- `CL` (Conditional Logit)
- `RF` (Random Forest)
- `TasteNet` (MNL con eterogeneità individuale via rete neurale)

Il progetto supporta 2 dataset (`index` e `alternatives`) e 3 configurazioni di feature (`config1`, `config2`, `config3`), con salvataggio automatico di metriche e grafici.

---

## 1) Struttura del progetto

```text
TESI_ASPAL/
├─ data/
│  ├─ raw/
│  │  ├─ create_conversion__sll_2011_2021.py
│  │  ├─ discrete_choice_data.dta
│  │  └─ ...
│  ├─ interim/
│  │  ├─ sll_indexes_deltas.csv
│  │  ├─ sll_sard_no_delta.csv
│  │  └─ dist_sll_sardegna.csv
│  ├─ processed/
│  │  ├─ create_final_df.py
│  │  ├─ dc_plus_sll_index_2020.csv
│  │  └─ dc_plus_sll_alternatives_2020.csv
│  └─ SHP/
├─ main.py
├─ models.py
├─ TASTENET.py
├─ preprocess.py
├─ plot_all_results.py
├─ requirements.txt
└─ output_*/
```

---

## 2) Setup ambiente

Da root del progetto:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## 3) Pipeline dati

### 3.1 Conversione SLL 2011 → 2021

Script:

- `data/raw/create_conversion__sll_2011_2021.py`

Esegue merge tra shapefile SLL 2011/2021 e salva:

- `data/raw/conversion_sll_2011_2021.csv`

Esecuzione:

```bash
python data/raw/create_conversion__sll_2011_2021.py
```

### 3.2 Creazione dataset finali per i modelli

Script:

- `data/processed/create_final_df.py`

Input:

- `data/raw/discrete_choice_data.dta`
- `data/interim/sll_indexes_deltas.csv`
- `data/interim/sll_sard_no_delta.csv`
- `data/interim/dist_sll_sardegna.csv`

Output:

- `data/processed/dc_plus_sll_index_2020.csv`
- `data/processed/dc_plus_sll_index_2020_SAMPLE.csv`
- `data/processed/dc_plus_sll_alternatives_2020.csv`
- `data/processed/dc_plus_sll_alternatives_2020_SAMPLE.csv`

Esecuzione:

```bash
python data/processed/create_final_df.py
```

---

## 4) Esecuzione esperimenti

Script principale:

- `main.py`

Poi esegui:

```bash
python main.py
```

`main.py` ora esegue automaticamente tutti gli esperimenti:

- 2 dataset (`dc_plus_sll_index`, `dc_plus_sll_alternatives`)
- 3 configurazioni (`config1`, `config2`, `config3`)
- totale: 6 run

Per ogni combinazione genera:

- `output_{dataset_key}_{config_key}/results`
- `output_{dataset_key}_{config_key}/img`

Al termine esegue anche il plotting aggregato (equivalente a lanciare `plot_all_results.py`).


### Nota su `dc_plus_sll_index`

Per il dataset `dc_plus_sll_index`, le feature in `BASE_COLS_CONFIGS` vengono adattate automaticamente con prefisso `delta_` (eccetto `dist_km` e `dist_km_squared`).

---

## 5) Modelli e output

### 5.1 Conditional Logit (`CL`)

Classe: `ConditionalLogitModel` in `models.py`

Output in `results/`:

- `CL_metrics.csv`
- `CL_beta_stats.csv`

### 5.2 Random Forest (`RF`)

Classe: `RandomForestModel` in `models.py`

Caratteristiche:

- usa solo colonne numeriche di `base_cols`
- calcola Top-k accuracy
- salva importanze feature e plot degli alberi più superficiali

Output:

- `RF_metrics.csv`
- `RF_feature_importances.csv`
- immagini alberi in `img/`

### 5.3 TasteNet (`TasteNet`)

Classi:

- `TasteNetModel` in `models.py`
- architettura rete in `TASTENET.py`

Caratteristiche:

- coefficienti individuali `beta(z)`
- training su `train`, selezione migliore su `dev`, valutazione su `test`
- vincolo di segno possibile su coefficienti (default su `dist_km`)

Output:

- `TasteNet_metrics.csv`
- `TasteNet_beta_stats.csv`

Nota statistica: in `TasteNet_beta_stats.csv` è riportata `beta_std_heterogeneity` (eterogeneità tra individui), non t-stat/p-value classici.

### 5.4 Confronto modelli

File aggregato per esperimento:

- `combined_metrics.csv`

Colonne principali:

- `NLL`
- `Top-1 accuracy`
- `Top-2 accuracy`
- `Top-3 accuracy`
- `n_train`, `n_test`

---

## 6) Plot aggregati su tutti gli esperimenti

Script:

- `plot_all_results.py`

I plot vengono generati automaticamente da `main.py` a fine esecuzione batch.
Puoi comunque rilanciarli separatamente se hai già i `combined_metrics.csv`.

Legge automaticamente tutti i file:

- `output_*/results/combined_metrics.csv`

e crea in `output_combined_plots/`:

- `topk_accuracy_all_experiments.png`
- `nll_all_experiments.png`
- `summary_best_models.csv`

Esecuzione:

```bash
python plot_all_results.py
```

---

## 7) Preprocessing

File: `preprocess.py`

Operazioni principali:

- rimozione NA
- rimozione transizioni non valide (somma choice != 1)
- rimozione alternativa uguale a SLL di origine con controlli di coerenza
- split per gruppi (`transizione_id`) in train/dev/test

---

## 8) Dipendenze

Le dipendenze sono in `requirements.txt`.

Installazione:

```bash
pip install -r requirements.txt
```

---

## 9) Flusso consigliato (end-to-end)

1. `python data/raw/create_conversion__sll_2011_2021.py`
2. `python data/processed/create_final_df.py`
3. `python main.py`

Con il passo 3 ottieni automaticamente:

- tutti i 6 esperimenti
- tutti i `combined_metrics.csv`
- i plot in `output_combined_plots/`

---

## 10) Note pratiche

- Eseguire sempre da root del progetto (`TESI_ASPAL/`).
- Gli script in `data/raw` e `data/processed` usano path robusti basati su `Path(__file__)`.
- Se rigeneri più volte gli output, i file nelle cartelle `output_*` vengono sovrascritti.

