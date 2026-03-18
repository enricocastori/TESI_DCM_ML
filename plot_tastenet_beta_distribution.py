"""
Plot distribuzione globale dei beta individuali stimati da TasteNet-MNL.

Caratteristiche:
    - usa tutti i dati disponibili per estrarre i beta (dopo training)
    - crea un plot frequenza + linea KDE per ciascuna variabile beta richiesta
    - crea anche un plot combinato con tutti i pannelli per confronto

Esempi:
    Singola variabile (default dist_km):
        ./.venv/bin/python plot_tastenet_beta_distribution.py --epochs 15

    Variabili multiple:
        ./.venv/bin/python plot_tastenet_beta_distribution.py \
            --beta-vars dist_km SC_DOM dist_km_squared --epochs 15
"""

from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from torch.utils.data import DataLoader

from preprocess import Preprocessor
from models import TasteNetModel


INDIVIDUAL_COLS = [
    "female",
    "age_group",
    "edu_level",
    "citt_ita",
    "citt_eu",
    "time2transition",
]

X_COLS = [
    "dist_km",
    "SC_DOM",
    "SC_OFF",
    "Addetti delle imprese individuali per 100 addetti",
    "Incidenza delle unità locali con dipendenti",
    "Incidenza delle unità locali nelle attività ad alta tecnologia e intense in conoscenza",
]


def _fit_tastenet(df: pd.DataFrame, epochs: int, batch_size: int, sample_groups: int | None = None):
    preprocessor = Preprocessor()

    df = df.loc[:, ~df.columns.str.contains(r"^Unnamed")].copy()
    df = preprocessor.remove_na(df)
    df = preprocessor.remove_wrong_transiction(df)
    df = preprocessor.no_SLL_origin(df)

    if sample_groups is not None and sample_groups > 0:
        gids = df["transizione_id"].drop_duplicates().sample(
            n=min(sample_groups, df["transizione_id"].nunique()),
            random_state=42,
        )
        df = df[df["transizione_id"].isin(gids)].copy()

    train_df, dev_df, _ = preprocessor.train_dev_test_split_by_group(df)

    model = TasteNetModel(
        z_cols=INDIVIDUAL_COLS,
        x_cols=X_COLS,
        results_dir="output/tastenet_beta_plots/results",
        model_name="TasteNet",
    )
    model.fit(train_df, dev_df, epochs=epochs, lr=0.001, batch_size=batch_size)

    return model, df


def _extract_all_betas(model: TasteNetModel, df_long: pd.DataFrame) -> pd.DataFrame:
    df_eval = model._prepare_data(df_long)
    df_eval[model.z_cols] = model.scaler_z.transform(df_eval[model.z_cols])
    df_eval[model.x_cols] = model.scaler_x.transform(df_eval[model.x_cols])

    ds = model.ChoiceDataset(df_eval, model.z_cols, model.x_cols)
    loader = DataLoader(ds, batch_size=512, shuffle=False, collate_fn=model.collate_choice)

    all_betas = []
    model.net.eval()
    with torch.no_grad():
        for Z, X, y, mask in loader:
            _, betas = model.net(Z, X)
            all_betas.append(betas.cpu().numpy())

    all_betas = np.vstack(all_betas)
    beta_df = pd.DataFrame(all_betas, columns=model.x_cols)
    beta_df.insert(0, "transizione_id", ds.group_ids)
    return beta_df


def plot_beta_distributions(beta_df: pd.DataFrame, beta_vars: list[str], output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    created = []
    for beta_var in beta_vars:
        plt.figure(figsize=(10, 5))
        sns.histplot(data=beta_df, x=beta_var, bins=35, kde=True, stat="count", color="#4C72B0")
        plt.title(f"Distribuzione beta - {beta_var}")
        plt.xlabel(f"beta ({beta_var})")
        plt.ylabel("Frequenza")
        plt.tight_layout()
        out_single = output_dir / f"beta_histkde_{beta_var}.png"
        plt.savefig(out_single, dpi=150)
        plt.close()
        created.append(out_single)

    n = len(beta_vars)
    ncols = min(3, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.4 * ncols, 4.0 * nrows), squeeze=False)
    axes_flat = axes.ravel()

    for i, beta_var in enumerate(beta_vars):
        ax = axes_flat[i]
        sns.histplot(data=beta_df, x=beta_var, bins=35, kde=True, stat="count", ax=ax, color="#4C72B0")
        ax.set_title(beta_var)
        ax.set_xlabel("beta")
        ax.set_ylabel("Frequenza")

    for j in range(n, len(axes_flat)):
        axes_flat[j].axis("off")

    fig.suptitle("Confronto distribuzioni beta (frequenza + KDE)", y=1.02)
    fig.tight_layout()
    out_combined = output_dir / "beta_histkde_comparison.png"
    fig.savefig(out_combined, dpi=150, bbox_inches="tight")
    plt.close(fig)
    created.append(out_combined)

    return created


def main():
    parser = argparse.ArgumentParser(description="Plot distribuzioni globali dei beta TasteNet-MNL.")
    parser.add_argument("--data-path", default="data/processed/dc_plus_sll_alternatives_2020.csv")
    parser.add_argument(
        "--beta-vars",
        nargs="+",
        default=["dist_km", "Addetti delle imprese individuali per 100 addetti", "Incidenza delle unità locali nelle attività ad alta tecnologia e intense in conoscenza"],
        help="Una o più variabili X per cui plottare la distribuzione beta (es. dist_km SC_DOM)",
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--sample-groups", type=int, default=None, help="Numero max di transizioni da campionare (debug veloce)")
    parser.add_argument("--output-dir", default="output/tastenet_beta_plots")
    args = parser.parse_args()

    data_path = Path(args.data_path)
    output_dir = Path(args.output_dir)

    print(f"Lettura dataset: {data_path}")
    df = pd.read_csv(data_path)

    model, df_all_clean = _fit_tastenet(df, epochs=args.epochs, batch_size=args.batch_size, sample_groups=args.sample_groups)

    invalid = [b for b in args.beta_vars if b not in model.x_cols]
    if invalid:
        raise KeyError(f"Variabili non presenti in x_cols: {invalid}. Disponibili: {model.x_cols}")

    beta_df = _extract_all_betas(model, df_all_clean)
    created = plot_beta_distributions(beta_df, args.beta_vars, output_dir)

    print("\nPlot creati:")
    for p in created:
        print(f"- {p}")


if __name__ == "__main__":
    main()
