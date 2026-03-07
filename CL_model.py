import pandas as pd
import numpy as np
import os

from sklearn.preprocessing import StandardScaler
from statsmodels.discrete.conditional_models import ConditionalLogit
from preprocess import Preprocessor

preprocessor = Preprocessor()


# =========================
# 1) Load + pulizia base
# =========================
PATH = "data/processed/dc_plus_sll_alternatives_2020.csv"
df = pd.read_csv(PATH)

# Droppa colonne "Unnamed"
df = df.loc[:, ~df.columns.str.contains(r"^Unnamed")].copy()

# Colonne chiave
group_col = "transizione_id"       # choice situation
alt_col = "SLL_alternatives"     # id alternativa (utile per valutazione)

# =========================
# 2) Filtra choice-set validi + rimuovi origine SLL
# =========================
df = preprocessor.remove_na(df)
df = preprocessor.remove_wrong_transiction(df)
df = preprocessor.no_SLL_origin(df)

# ---------- split train/dev/test by group ----------
df_train, df_dev, df_test = preprocessor.train_dev_test_split_by_group(df)
# user may ignore df_dev or use it later
# we will fit on train and evaluate on test

# =========================
# 3) Selezione feature MNL
#    (alternative-specific / variano tra alternative)
# =========================
"""base_cols = ['Incidenza delle unità locali con dipendenti', 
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
             'POP_2011', 'POSTI_LAVORO', 'SC_DOM', 'SC_OFF', 'dist_km', 'dist_km_squared']  # aggiungi/togli qui se vuoi"""


base_cols = [
    "dist_km",
    "SC_DOM",
    "SC_OFF",
    "Addetti delle imprese individuali per 100 addetti",
    "Incidenza delle unità locali con dipendenti",
    "Incidenza delle unità locali nelle attività ad alta tecnologia e intense in conoscenza"
]

X_cols = [c for c in (base_cols) if c in df.columns]

# Converte in numerico e gestisce NA
for c in X_cols:
    df[c] = pd.to_numeric(df[c], errors="coerce")

# Strategia NA: qui metto 0 (ma valuta anche mediana o dropna)
df[X_cols] = df[X_cols].fillna(0.0)

# =========================# 4) Standardizzazione (consigliata)
# =========================
scaler = StandardScaler()
X = scaler.fit_transform(df[X_cols].values)

y = df["choice"].values
groups = df[group_col].values

# =========================
# 5) Fit MNL (Conditional Logit) sul training set
# =========================
# ricrea le matrici su train
train_idx = df_train.index
X_train = scaler.transform(df_train[X_cols].values)
y_train = df_train["choice"].values
groups_train = df_train[group_col].values

model = ConditionalLogit(y_train, X_train, groups=groups_train)
res = model.fit(method="bfgs", maxiter=300, disp=True)
print(res.summary())

# Odds ratio (exp(beta))
odds_ratio = pd.Series(np.exp(res.params), index=X_cols).sort_values(ascending=False)
print("\nODDS RATIO (exp(beta)):")
print(odds_ratio)

# =========================
# 6) Predizione: probabilità per alternativa + accuracy top-3 per gruppo
# =========================
# beta stimati
beta = res.params  # array shape (K,)

# utility V = X @ beta sul test set
X_test = scaler.transform(df_test[X_cols].values)
V = X_test @ beta

df_pred = df_test[[group_col, alt_col, "choice"]].copy()
df_pred["V"] = V

# max per gruppo (broadcast via transform)
df_pred["V_max_g"] = df_pred.groupby(group_col)["V"].transform("max")
df_pred["expV"] = np.exp(df_pred["V"] - df_pred["V_max_g"])

# denominatore per gruppo
df_pred["den"] = df_pred.groupby(group_col)["expV"].transform("sum")

# probabilità finali
df_pred["p"] = df_pred["expV"] / df_pred["den"]


# ====== funzione Top-K accuracy ======
def top_k_accuracy(df, group_col, alt_col, k):

    # prendo le top-k alternative per probabilità dentro ogni gruppo
    topk = (
        df.sort_values([group_col, "p"], ascending=[True, False])
          .groupby(group_col)
          .head(k)
    )

    # alternativa vera per gruppo
    true_alt = (
        df[df["choice"] == 1][[group_col, alt_col]]
        .rename(columns={alt_col: "alt_true"})
    )

    # merge
    eval_df = topk.merge(true_alt, on=group_col, how="inner")

    # controllo se la vera alternativa è tra le top-k
    eval_df["hit"] = eval_df[alt_col] == eval_df["alt_true"]

    # per ogni gruppo: almeno un hit?
    hit_by_group = eval_df.groupby(group_col)["hit"].any()

    return hit_by_group.mean()


# ====== calcolo metriche ======
top1 = top_k_accuracy(df_pred, group_col, alt_col, k=1)
top2 = top_k_accuracy(df_pred, group_col, alt_col, k=2)
top3 = top_k_accuracy(df_pred, group_col, alt_col, k=3)

print(f"Top-1 accuracy: {top1:.3f}")
print(f"Top-2 accuracy: {top2:.3f}")
print(f"Top-3 accuracy: {top3:.3f}")

# =========================
# 7) SALVATAGGIO RISULTATI
# =========================

os.makedirs("output/results", exist_ok=True)

# Calcola NLL dal test set (negative log-likelihood)
# NLL = -log-likelihood / n_gruppi
# La log-likelihood è la somma di log(p_i) dove i è l'alternativa scelta in ogni gruppo
log_likelihood_test = (df_pred["choice"] * np.log(df_pred["p"] + 1e-10)).sum()
n_groups_test = df_pred[group_col].nunique()
test_nll = -log_likelihood_test / n_groups_test

# ---- 1) Metriche (accuracy + NLL + n_obs) ----
metrics_df = pd.DataFrame({
    "metric": ["NLL", "Top-1 accuracy", "Top-2 accuracy", "Top-3 accuracy", "n_train", "n_test"],
    "value": [test_nll, top1, top2, top3, len(df_train), len(df_test)]
})

# ---- 2) Odds ratios ----
odds_df = pd.DataFrame({
    "variable": X_cols,
    "beta": res.params,
    "std_err": res.bse,
    "t_stat": res.tvalues,
    "p_value": res.pvalues,
    "odds_ratio_exp_beta": np.exp(res.params)
}).sort_values("odds_ratio_exp_beta", ascending=False)

# ---- 3) Salvataggio in CSV separati ----
metrics_df.to_csv("output/results/CL_metrics.csv", index=False)
odds_df.to_csv("output/results/CL_beta_stats.csv", index=False)

print(f"\nMetriche salvate in: output/results/CL_metrics.csv")
print(f"Odds ratios salvati in: output/results/CL_beta_stats.csv")
