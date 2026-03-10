"""
Main script per eseguire tutti i modelli di scelta discreta
con configurazioni flessibili
"""
import pandas as pd
import os
import subprocess
import sys
from preprocess import Preprocessor
from models import ConditionalLogitModel, RandomForestModel, TasteNetModel


# ============================================
# CONFIGURAZIONI
# ============================================

# Individual columns (sempre le stesse per RF e TasteNet)
INDIVIDUAL_COLS = [
    "female",
    "age_group",
    "edu_level",
    "citt_ita",
    "citt_eu",
    "time2transition",
]

# Configurazioni diverse di base_cols
BASE_COLS_CONFIGS = {
    "config1": [
        "dist_km",
        "SC_DOM",
        "SC_OFF",
        "Addetti delle imprese individuali per 100 addetti",
        "Incidenza delle unità locali con dipendenti",
        "Incidenza delle unità locali nelle attività ad alta tecnologia e intense in conoscenza"
    ],
    "config2": [
        "dist_km_squared",
        "dist_km",
        "SC_DOM",
        "SC_OFF",
        "Addetti delle imprese individuali per 100 addetti",
        "Incidenza delle unità locali con dipendenti",
        "Incidenza delle unità locali nelle attività ad alta tecnologia e intense in conoscenza"

    ],
    "config3": ['Incidenza delle unità locali con dipendenti', 
             'Incidenza delle unità locali di imprese individuali', 
             'Incidenza delle unità locali di microimprese', 
             'Incidenza delle unità locali nelle attività ad alta tecnologia e intense in conoscenza', 
             'Margine operativo lordo su fatturato delle unità locali', 
             'Margine operativo lordo su valore aggiunto delle unità locali', 
             'Valore aggiunto per addetto delle unità locali (produttività apparente del lavoro)', 
             'Fatturato su costi della produzione delle unità locali', 
             'Valore aggiunto su costo del lavoro nelle unità locali con dipendenti', 
             'Addetti delle imprese ad alta tecnologia e intense in conoscenza per 100 addetti', 
             'Addetti delle imprese con MOL corretto non negativo per 100 addetti', 
             'Addetti delle imprese individuali per 100 addetti', 
             'Addetti delle microimprese per 100 addetti', 
             'Imprese residenti per 100 individui residenti', 
             'SC_DOM', 'SC_OFF', 'dist_km', 'dist_km_squared'
    ]
}

# Dataset disponibili
DATASETS = {
    "dc_plus_sll_index": "data/processed/dc_plus_sll_index_2020.csv",
    "dc_plus_sll_alternatives": "data/processed/dc_plus_sll_alternatives_2020.csv"
}


# ============================================
# FUNZIONI UTILITY
# ============================================

def adjust_base_cols_for_dataset(base_cols, dataset_key):
    """
    Adatta i nomi delle colonne in base al dataset:
    - dc_plus_sll_index: aggiunge prefisso "delta_" (eccetto dist_km e dist_km_squared)
    - dc_plus_sll_alternatives: nomi originali
    """
    if dataset_key == "dc_plus_sll_index":
        adjusted_cols = []
        for col in base_cols:
            if col in ["dist_km", "dist_km_squared"]:
                adjusted_cols.append(col)
            else:
                adjusted_cols.append(f"delta_{col}")
        return adjusted_cols
    else:
        return base_cols


def load_and_prepare_data(dataset_path, preprocessor):
    """Carica e prepara i dati"""
    print(f"\n{'='*60}")
    print(f"Loading dataset: {dataset_path}")
    print(f"{'='*60}")
    
    df = pd.read_csv(dataset_path)
    
    # Pulizia
    df = df.loc[:, ~df.columns.str.contains(r"^Unnamed")].copy()
    df = preprocessor.remove_na(df)
    df = preprocessor.remove_wrong_transiction(df)
    df = preprocessor.no_SLL_origin(df)
    
    # Split
    train_df, dev_df, test_df = preprocessor.train_dev_test_split_by_group(df)
    
    print(f"Train: {len(train_df)} | Dev: {len(dev_df)} | Test: {len(test_df)}")
    
    return train_df, dev_df, test_df


def run_all_models(train_df, dev_df, test_df, base_cols, results_dir, img_dir):
    """Esegue tutti i modelli e raccoglie le metriche"""
    all_metrics = []
    
    # ===== CONDITIONAL LOGIT =====
    print(f"\n{'='*60}")
    print("CONDITIONAL LOGIT MODEL")
    print(f"{'='*60}")
    
    cl_model = ConditionalLogitModel(
        base_cols=base_cols,
        results_dir=results_dir,
        model_name="CL"
    )
    cl_model.fit(train_df)
    cl_metrics = cl_model.evaluate(test_df, train_df)
    cl_model.save_results()
    all_metrics.append(cl_metrics)
    
    # ===== RANDOM FOREST =====
    print(f"\n{'='*60}")
    print("RANDOM FOREST MODEL")
    print(f"{'='*60}")
    
    rf_model = RandomForestModel(
        base_cols=base_cols,
        individual_cols=INDIVIDUAL_COLS,
        results_dir=results_dir,
        img_dir=img_dir,
        model_name="RF"
    )
    rf_model.fit(train_df)
    rf_metrics = rf_model.evaluate(test_df, train_df)
    rf_model.save_results()
    rf_model.save_tree_plots(n_trees=5)
    all_metrics.append(rf_metrics)
    
    # ===== TASTENET =====
    print(f"\n{'='*60}")
    print("TASTENET MODEL")
    print(f"{'='*60}")
    
    tastenet_model = TasteNetModel(
        z_cols=INDIVIDUAL_COLS,
        x_cols=base_cols,
        results_dir=results_dir,
        model_name="TasteNet"
    )
    tastenet_model.fit(train_df, dev_df, epochs=30, lr=0.001, batch_size=256)
    tastenet_metrics = tastenet_model.evaluate(test_df, train_df)
    tastenet_model.save_results()
    all_metrics.append(tastenet_metrics)
    
    return all_metrics


def save_combined_metrics(all_metrics, results_dir):
    """Salva tutte le metriche in un unico CSV"""
    combined_df = pd.DataFrame(all_metrics)
    
    # Riordina colonne
    col_order = ["model", "NLL", "Top-1 accuracy", "Top-2 accuracy", "Top-3 accuracy", "n_train", "n_test"]
    available_cols = [c for c in col_order if c in combined_df.columns]
    combined_df = combined_df[available_cols]
    
    # Salva
    output_path = os.path.join(results_dir, "combined_metrics.csv")
    combined_df.to_csv(output_path, index=False)
    
    print(f"\n{'='*60}")
    print(f"COMBINED METRICS SAVED: {output_path}")
    print(f"{'='*60}")
    print(combined_df.to_string(index=False))
    print(f"{'='*60}\n")


# ============================================
# MAIN EXECUTION
# ============================================

def run_all_experiments():
    """Esegue automaticamente tutti gli esperimenti (2 dataset x 3 config)."""
    preprocessor = Preprocessor()
    experiment_count = 0
    total_experiments = len(DATASETS) * len(BASE_COLS_CONFIGS)

    for dataset_key, dataset_path in DATASETS.items():
        print(f"\n{'#'*60}")
        print(f"# DATASET: {dataset_key}")
        print(f"{'#'*60}\n")

        # Carica/prepara una sola volta per dataset
        train_df, dev_df, test_df = load_and_prepare_data(dataset_path, preprocessor)

        for config_key, base_cols_cfg in BASE_COLS_CONFIGS.items():
            experiment_count += 1
            base_cols = adjust_base_cols_for_dataset(base_cols_cfg, dataset_key)

            output_dirname = os.path.join("output", f"{dataset_key}_{config_key}")
            results_dir = os.path.join(output_dirname, "results")
            img_dir = os.path.join(output_dirname, "img")

            os.makedirs(results_dir, exist_ok=True)
            os.makedirs(img_dir, exist_ok=True)

            print(f"\n{'='*60}")
            print(f"EXPERIMENT {experiment_count}/{total_experiments}")
            print(f"Dataset: {dataset_key}")
            print(f"Config: {config_key}")
            print(f"Base cols: {len(base_cols)} features")
            print(f"Output: {output_dirname}")
            print(f"{'='*60}\n")

            all_metrics = run_all_models(train_df, dev_df, test_df, base_cols, results_dir, img_dir)
            save_combined_metrics(all_metrics, results_dir)

            print(f"\n{'-'*60}")
            print(f"COMPLETED: {output_dirname}")
            print(f"{'-'*60}\n")


def generate_aggregate_plots():
    """Genera i plot aggregati su tutti gli esperimenti eseguendo plot_all_results.py."""
    print(f"\n{'#'*60}")
    print("# GENERATING AGGREGATE PLOTS")
    print(f"{'#'*60}\n")

    subprocess.run([sys.executable, "plot_all_results.py"], check=True)


def main():
    """Esegue tutti gli esperimenti e poi genera i plot complessivi."""
    run_all_experiments()
    generate_aggregate_plots()

    print(f"\n{'#'*60}")
    print("# ALL EXPERIMENTS COMPLETED SUCCESSFULLY!")
    print("# Combined plots saved in: output/combined_plots/")
    print(f"{'#'*60}\n")


if __name__ == "__main__":
    main()
