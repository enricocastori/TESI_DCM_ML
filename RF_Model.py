import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import plot_tree

import numpy as np
import os
import json

# Preprocessor centralizzato
from preprocess import Preprocessor
preprocessor = Preprocessor()


BASE_COLS = [
    "dist_km",
    "SC_DOM",
    "SC_OFF",
    "Addetti delle imprese individuali per 100 addetti",
    "Incidenza delle unità locali con dipendenti",
    "Incidenza delle unità locali nelle attività ad alta tecnologia e intense in conoscenza",
]

INDIVIDUAL_COLS = [
    "female",
    "age_group",
    "edu_level",
    "citt_ita",
    "citt_eu",
    "time2transition",
]

ID_COLS = ["choice", "transizione_id", "SLL_alternatives", "CodSLL_old"]


def prepare_rf_features(train: pd.DataFrame, test: pd.DataFrame):
    feature_cols = [
        col for col in (BASE_COLS + INDIVIDUAL_COLS)
        if col in train.columns and col in test.columns
    ]

    for col in BASE_COLS:
        if col in train.columns:
            train[col] = pd.to_numeric(train[col], errors="coerce")
        if col in test.columns:
            test[col] = pd.to_numeric(test[col], errors="coerce")

    available_base_cols = [col for col in BASE_COLS if col in feature_cols]
    if available_base_cols:
        train[available_base_cols] = train[available_base_cols].fillna(0.0)
        test[available_base_cols] = test[available_base_cols].fillna(0.0)

    # One-hot encode categoriche, evitando collinearity perfetta con drop_first=True
    X_train = pd.get_dummies(train[feature_cols], drop_first=True)
    X_test = pd.get_dummies(test[feature_cols], drop_first=True)
    X_train, X_test = X_train.align(X_test, join="outer", axis=1, fill_value=0)

    return X_train, X_test


def build_topk_predictions(test: pd.DataFrame) -> pd.DataFrame:
    def top3_for_group(group_df: pd.DataFrame) -> pd.Series:
        top = group_df.sort_values("pred_prob", ascending=False).head(3)
        sll_list = top["SLL_alternatives"].tolist()
        while len(sll_list) < 3:
            sll_list.append(np.nan)
        return pd.Series(
            {
                "best": sll_list[0],
                "second_best": sll_list[1],
                "third_best": sll_list[2],
            }
        )

    predictions = (
        test.groupby("transizione_id", observed=True)
        .apply(top3_for_group, include_groups=False)
        .reset_index()
    )

    actual = (
        test[test["choice"] == 1][["transizione_id", "SLL_alternatives"]]
        .rename(columns={"SLL_alternatives": "SLL_actual"})
    )

    return predictions.merge(actual, on="transizione_id", how="inner")


def compute_topk_metrics(comparison: pd.DataFrame):
    comparison["top1_correct"] = comparison["best"] == comparison["SLL_actual"]
    comparison["top2_correct"] = (
        (comparison["best"] == comparison["SLL_actual"])
        | (comparison["second_best"] == comparison["SLL_actual"])
    )
    comparison["top3_correct"] = (
        (comparison["best"] == comparison["SLL_actual"])
        | (comparison["second_best"] == comparison["SLL_actual"])
        | (comparison["third_best"] == comparison["SLL_actual"])
    )

    return {
        "top1_accuracy": float(comparison["top1_correct"].mean()),
        "top2_accuracy": float(comparison["top2_correct"].mean()),
        "top3_accuracy": float(comparison["top3_correct"].mean()),
    }


def save_tree_plot(tree, feature_names, model_name: str):
    plt.figure(figsize=(30, 10))
    plot_tree(
        tree,
        feature_names=feature_names,
        filled=True,
        max_depth=2,
        fontsize=14,
        proportion=False,
        precision=2,
    )
    os.makedirs("output/img", exist_ok=True)
    plt.savefig(f"output/img/tree_rf_{model_name}.png", bbox_inches="tight")
    plt.close()


def select_shallowest_trees(rf, n_trees=5):
    """Seleziona i top-n alberi più superficiali (più interpretabili)."""
    tree_depths = []
    
    for idx, tree in enumerate(rf.estimators_):
        depth = tree.get_depth()
        tree_depths.append({
            "tree_idx": idx,
            "depth": depth,
        })
    
    depths_df = pd.DataFrame(tree_depths).sort_values("depth")
    top_trees = depths_df.head(n_trees).reset_index(drop=True)
    
    return top_trees


def save_top_trees_plots(rf, top_trees, feature_names, model_name, n_trees=5):
    """Salva visualizzazioni dei top-n alberi più superficiali."""
    os.makedirs("output/img", exist_ok=True)

    for rank, (_, row) in enumerate(top_trees.iterrows(), 1):
        tree_idx = int(row["tree_idx"])
        tree = rf.estimators_[tree_idx]
        depth = int(row["depth"])

        plt.figure(figsize=(30, 10))
        plot_tree(
            tree,
            feature_names=feature_names,
            filled=True,
            max_depth=2,
            fontsize=14,
            proportion=False,
            precision=2,
        )
        
        title = f"Tree #{rank} (idx={tree_idx}) | Depth: {depth}"
        plt.suptitle(title, fontsize=16, y=0.98)
        
        plt.savefig(
            f"output/img/tree_rf_{model_name}_rank{rank}_idx{tree_idx}.png",
            bbox_inches="tight",
        )
        plt.close()

        print(f"  Rank #{rank}: tree_idx={tree_idx}, depth={depth}")


def rf_model(train, test, model_name="all", results_dir="output/results"):
    train = train.copy()
    test = test.copy()

    X_train, X_test = prepare_rf_features(train, test)
    y_train = train['choice']

    # --- RANDOM FOREST --- #
    rf = RandomForestClassifier(
        n_estimators=1000,
        max_features="sqrt",
        min_samples_leaf=50,
        n_jobs=-1,
        random_state=42,
        bootstrap=True,
    )

    rf.fit(X_train, y_train)

    # Prende un albero (mediano per profondità)
    depths = [t.get_depth() for t in rf.estimators_]
    median_idx = np.argsort(depths)[len(depths) // 2]
    tree = rf.estimators_[median_idx]

    # Probabilità predette
    test['pred_prob'] = rf.predict_proba(X_test)[:, 1]

    # --- VALUTAZIONE --- #
    comparison = build_topk_predictions(test)
    topk_metrics = compute_topk_metrics(comparison)
    top1_accuracy = topk_metrics["top1_accuracy"]
    top2_accuracy = topk_metrics["top2_accuracy"]
    top3_accuracy = topk_metrics["top3_accuracy"]

    print(f"[{model_name}] Top-1 accuracy:", top1_accuracy)
    print(f"[{model_name}] Top-2 accuracy:", top2_accuracy)
    print(f"[{model_name}] Top-3 accuracy:", top3_accuracy)

    importances = pd.DataFrame({
        'feature': X_train.columns,
        'importance': rf.feature_importances_
    }).sort_values(by='importance', ascending=False)

    print(f"[{model_name}] importanza delle variabili (prime 10):")
    print(importances.head(10))

    # SALVATAGGIO ALBERI
    print(f"\n[{model_name}] Selezione 5 alberi più superficiali...")
    top_trees = select_shallowest_trees(rf, n_trees=5)
    save_top_trees_plots(rf, top_trees, list(X_train.columns), model_name, n_trees=5)

    # --- METRICHE DA SALVARE --- #
    metrics_df = pd.DataFrame({
        "metric": ["Top-1 accuracy", "Top-2 accuracy", "Top-3 accuracy"],
        "value": [top1_accuracy, top2_accuracy, top3_accuracy]
    })

    # --- SALVATAGGIO RISULTATI --- #
    os.makedirs(results_dir, exist_ok=True)

    importances.to_csv(os.path.join(results_dir, f"RF_feature_importances_{model_name}.csv"), index=False)
    metrics_df.to_csv(os.path.join(results_dir, f"RF_metrics_{model_name}.csv"), index=False)

    return importances, metrics_df, rf


if __name__ == "__main__":

    df = pd.read_csv("data/processed/dc_plus_sll_alternatives_2020.csv", index_col=0)

    # Mantieni solo colonne necessarie
    keep_cols = BASE_COLS + INDIVIDUAL_COLS + ID_COLS
    df = df[[c for c in keep_cols if c in df.columns]].copy()

    # ----- PULIZIA DATASET ----- #
    df_clean = preprocessor.remove_wrong_transiction(df)
    print("ATTENZIONE: PRENDO SOLO LE PERSONE CHE SI MUOVONO")
    df_clean = preprocessor.no_SLL_origin(df_clean)

    # ----- SPLIT TRAIN/DEV/TEST BY GROUP ----- #
    train_df_clean, dev_df_clean, test_df_clean = preprocessor.train_dev_test_split_by_group(df_clean)

    # ----- MODELLI RANDOM FOREST ----- #
    imp_all, metrics_all, model_all = rf_model(
        train_df_clean, test_df_clean, model_name="all"
    )
