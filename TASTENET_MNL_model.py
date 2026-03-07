import math
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from preprocess import Preprocessor
preprocessor = Preprocessor()

from scipy import stats



# ---------------------------
# 1) Config: colonne dataset
# ---------------------------
CSV_PATH = "data/processed/dc_plus_sll_alternatives_2020.csv"

GROUP_COL = "transizione_id"      # choice situation id (una scelta)
ALT_COL   = "SLL_alternatives"    # id alternativa (non indispensabile per MNL puro)
Y_COL     = "choice"              # 1 se scelta, 0 altrimenti

# Feature INDIVIDUO (costanti dentro il gruppo)
Z_COLS = [
    "female",
    "age_group",
    "edu_level",
    "citt_ita",
    "citt_eu",
    "time2transition",
    # aggiungi/togli quello che vuoi...
]

# Feature ALTERNATIVA (variano per alternativa nel gruppo)
# Metti dist_km per prima se vuoi il vincolo di segno sul coefficiente distanza
X_COLS = [
    "dist_km",
    "SC_DOM",
    "SC_OFF",
    "Addetti delle imprese individuali per 100 addetti",
    "Incidenza delle unità locali con dipendenti",
    "Incidenza delle unità locali nelle attività ad alta tecnologia e intense in conoscenza"
    # aggiungi altre delta_... se vuoi
]

# Indici di quali coefficienti devono essere <= 0
NEGATIVE_BETA_IDXS = [0]  # 0 -> dist_km (perché X_COLS[0] = dist_km)


# ---------------------------
# 2) Utility: masked log-softmax
# ---------------------------
def masked_log_softmax(logits: torch.Tensor, mask: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """
    logits: (B, J)
    mask:   (B, J) bool, True dove esiste alternativa valida
    """
    # set padding to -inf
    neg_inf = torch.finfo(logits.dtype).min
    logits = logits.masked_fill(~mask, neg_inf)
    return F.log_softmax(logits, dim=dim)


# ---------------------------
# 3) Dataset: raggruppa long -> (Z, X, y)
# ---------------------------
class ChoiceDataset(Dataset):
    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()

        # sanity: rimuovi gruppi senza scelta unica
        chosen_per_group = self.df.groupby(GROUP_COL)[Y_COL].sum()
        valid_groups = chosen_per_group[chosen_per_group == 1].index
        self.df = self.df[self.df[GROUP_COL].isin(valid_groups)].copy()

        # crea lista di group ids
        self.group_ids = self.df[GROUP_COL].drop_duplicates().tolist()

        # opzionale: ordina alternative dentro gruppo (non necessario)
        self.df.sort_values([GROUP_COL, ALT_COL], inplace=True)

    def __len__(self):
        return len(self.group_ids)

    def __getitem__(self, idx: int):
        gid = self.group_ids[idx]
        g = self.df[self.df[GROUP_COL] == gid]

        # Z: prendo la prima riga (dovrebbe essere costante nel gruppo)
        z = g[Z_COLS].iloc[0].to_numpy(dtype=np.float32)  # (Dz,)

        # X: tutte le alternative
        x = g[X_COLS].to_numpy(dtype=np.float32)          # (J, K)

        # y: indice dell'alternativa scelta (0..J-1)
        y_idx = int(np.argmax(g[Y_COL].to_numpy(dtype=np.int64)))

        return {
            "z": torch.from_numpy(z),       # (Dz,)
            "x": torch.from_numpy(x),       # (J, K)
            "y": torch.tensor(y_idx, dtype=torch.long)  # scalar
        }


def collate_choice(batch):
    """
    Paddo le alternative a Jmax nel batch.
    Ritorno:
      Z: (B, Dz)
      X: (B, Jmax, K)
      y: (B,)
      mask: (B, Jmax) True dove alternativa valida
    """
    z_list = [b["z"] for b in batch]
    x_list = [b["x"] for b in batch]
    y = torch.stack([b["y"] for b in batch], dim=0)

    Z = torch.stack(z_list, dim=0)  # (B, Dz)

    Jmax = max(x.shape[0] for x in x_list)
    K = x_list[0].shape[1]
    B = len(batch)

    X = torch.zeros((B, Jmax, K), dtype=torch.float32)
    mask = torch.zeros((B, Jmax), dtype=torch.bool)

    for i, x in enumerate(x_list):
        J = x.shape[0]
        X[i, :J] = x
        mask[i, :J] = True

    return Z, X, y, mask


# ---------------------------
# 4) Model: TasteNet + MNL
# ---------------------------
class TasteNetMNL(nn.Module):
    def __init__(self, dz: int, k: int, hidden: int = 64, negative_beta_idxs=None):
        super().__init__()
        self.dz = dz
        self.k = k
        self.negative_beta_idxs = set(negative_beta_idxs or [])

        # TasteNet: z -> raw_beta (B, K)
        self.net = nn.Sequential(
            nn.Linear(dz, hidden),
            nn.ReLU(),
            nn.Linear(hidden, k),
        )

    def transform_betas(self, raw_beta: torch.Tensor) -> torch.Tensor:
        """
        Impone vincoli di segno per alcuni coefficienti.
        raw_beta: (B, K)
        """
        beta = raw_beta.clone()

        # esempio: beta <= 0 via -exp(raw)
        for j in self.negative_beta_idxs:
            beta[:, j] = -torch.exp(raw_beta[:, j])

        # altri coefficienti lasciati liberi (identità)
        return beta

    def forward(self, Z: torch.Tensor, X: torch.Tensor):
        """
        Z: (B, Dz)
        X: (B, J, K)
        ritorna:
          logits: (B, J)
          beta: (B, K)
        """
        raw_beta = self.net(Z)                 # (B, K)
        beta = self.transform_betas(raw_beta)  # (B, K)

        # utility: V_{b,j} = sum_k beta_{b,k} * X_{b,j,k}
        # einsum: (B,K) x (B,J,K) -> (B,J)
        logits = torch.einsum("bk,bjk->bj", beta, X)
        return logits, beta


# ---------------------------
# 5) Train loop (skeleton)
# ---------------------------
def train_one_epoch(model, loader, optimizer, device="cpu", l2=0.0001):
    model.train()
    total_loss = 0.0
    n_batches = 0

    for Z, X, y, mask in loader:
        Z, X, y, mask = Z.to(device), X.to(device), y.to(device), mask.to(device)

        optimizer.zero_grad()

        logits, beta = model(Z, X)  # logits (B,J)

        log_probs = masked_log_softmax(logits, mask, dim=1)  # (B,J)
        nll = F.nll_loss(log_probs, y)

        # L2 sui pesi rete (opzionale: usa weight_decay dell'optimizer, ma qui lo rendo esplicito)
        reg = 0.0
        if l2 > 0:
            reg = sum((p**2).sum() for p in model.parameters())
            reg = l2 * reg

        loss = nll + reg
        loss.backward()
        optimizer.step()

        total_loss += float(loss.item())
        n_batches += 1

    return total_loss / max(1, n_batches)


@torch.no_grad()
def eval_nll_acc(model, loader, device="cpu"):
    model.eval()
    total_nll = 0.0
    total_correct = 0
    total_correct2 = 0
    total_correct3 = 0
    total_obs = 0

    for Z, X, y, mask in loader:
        Z, X, y, mask = Z.to(device), X.to(device), y.to(device), mask.to(device)

        logits, beta = model(Z, X)
        log_probs = masked_log_softmax(logits, mask, dim=1)  # (B,J)

        nll = F.nll_loss(log_probs, y, reduction="sum")
        # top1 prediction
        preds = torch.argmax(log_probs, dim=1)
        # top-k indices sorted
        topk = torch.topk(log_probs, k=3, dim=1).indices  # (B,3)

        total_nll += float(nll.item())
        total_correct += int((preds == y).sum().item())
        # check top2 and top3
        total_correct2 += int((topk[:, :2] == y.unsqueeze(1)).any(dim=1).sum().item())
        total_correct3 += int((topk[:, :3] == y.unsqueeze(1)).any(dim=1).sum().item())
        total_obs += y.shape[0]

    avg_nll = total_nll / max(1, total_obs)
    acc1 = total_correct / max(1, total_obs)
    acc2 = total_correct2 / max(1, total_obs)
    acc3 = total_correct3 / max(1, total_obs)
    return avg_nll, acc1, acc2, acc3


# ---------------------------
# 6) Main: load, split, train
# ---------------------------
def main():
    df = pd.read_csv(CSV_PATH)

    df = preprocessor.no_SLL_origin(df)
    # (consigliato) imputazioni semplici + scaling (qui lasciato come TODO)
    # df[Z_COLS] = ...
    # df[X_COLS] = ...
    # 1) converti a numerico (se necessario)
    for col in Z_COLS + X_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # 2) rimpiazza NaN
    df[Z_COLS] = df[Z_COLS].fillna(0.0)
    df[X_COLS] = df[X_COLS].fillna(0.0)

    # 3) scaling (importantissimo)
    from sklearn.preprocessing import StandardScaler

    scaler_z = StandardScaler()
    scaler_x = StandardScaler()

    df[Z_COLS] = scaler_z.fit_transform(df[Z_COLS])
    df[X_COLS] = scaler_x.fit_transform(df[X_COLS])

    # split per gruppi (importante: non splittare righe!)
    df_train, df_dev, df_test = preprocessor.train_dev_test_split_by_group(df, group_col=GROUP_COL)

    train_ds = ChoiceDataset(df_train)
    dev_ds   = ChoiceDataset(df_dev)
    test_ds  = ChoiceDataset(df_test)

    train_loader = DataLoader(train_ds, batch_size=256, shuffle=True, collate_fn=collate_choice)
    dev_loader   = DataLoader(dev_ds, batch_size=512, shuffle=False, collate_fn=collate_choice)
    test_loader  = DataLoader(test_ds, batch_size=512, shuffle=False, collate_fn=collate_choice)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    dz = len(Z_COLS)
    k = len(X_COLS)

    model = TasteNetMNL(dz=dz, k=k, hidden=64, negative_beta_idxs=NEGATIVE_BETA_IDXS).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=0.0)

    best_dev = math.inf
    best_state = None

    for epoch in range(1, 31):
        train_loss = train_one_epoch(model, train_loader, optimizer, device=device, l2=0.0)
        dev_nll, dev_acc1, dev_acc2, dev_acc3 = eval_nll_acc(model, dev_loader, device=device)

        print(f"Epoch {epoch:02d} | train_loss={train_loss:.4f} | dev_nll={dev_nll:.4f} | dev_acc1={dev_acc1:.3f} | dev_acc2={dev_acc2:.3f} | dev_acc3={dev_acc3:.3f}")

        if dev_nll < best_dev:
            best_dev = dev_nll
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    # restore best
    if best_state is not None:
        model.load_state_dict(best_state)

    test_nll, test_acc1, test_acc2, test_acc3 = eval_nll_acc(model, test_loader, device=device)
    print(f"\nTEST | nll={test_nll:.4f} | top1_acc={test_acc1:.3f} | top2_acc={test_acc2:.3f} | top3_acc={test_acc3:.3f}")

    # Salva metriche del test in CSV con n_obs
    metrics_df = pd.DataFrame({
        "metric": ["NLL", "Top-1 accuracy", "Top-2 accuracy", "Top-3 accuracy", "n_train", "n_test"],
        "value": [test_nll, test_acc1, test_acc2, test_acc3, len(df_train), len(df_test)]
    })
    metrics_df.to_csv("output/results/TASTENET_metrics.csv", index=False)
    print(f"\nMetriche salvate in: output/results/TASTENET_metrics.csv")

    # Esempio: estrai betas individuali (per interpretabilità)
    # (qui solo uno sketch)
    for Z, X, y, mask in dev_loader:
        logits, betas = model(Z.to(device), X.to(device))
        print(f"Beta per ciascun individuo (sample per 5 individui):\n{betas[:5].detach().cpu()}")
        break


    #  come cambia dist sulla base dell'età?

    all_betas = []
    all_z = []

    model.eval()
    with torch.no_grad():
        for Z, X, y, mask in dev_loader:
            logits, betas = model(Z.to(device), X.to(device))

            all_betas.append(betas.cpu())
            all_z.append(Z.cpu())

    all_betas = torch.cat(all_betas, dim=0)
    all_z = torch.cat(all_z, dim=0)

    # aggrega statistiche sui betas generali
    beta_stats = pd.DataFrame({
        'feature': X_COLS,
        'mean': all_betas.mean(dim=0).numpy(),
        'std': all_betas.std(dim=0).numpy()
    })
    
    # calcola t-stat e p-value per testare se beta è significativamente diverso da 0
    n = all_betas.shape[0]

    # t = mean / (std/sqrt(n))
    beta_stats['t_stat'] = beta_stats['mean'] / (beta_stats['std'] / math.sqrt(n))
    # p-value a due code usando t-distribution
    beta_stats['p_value'] = 2 * (1 - stats.t.cdf(beta_stats['t_stat'].abs(), df=n-1))
    print(f"Statistiche sui beta:\n{beta_stats}")
    beta_stats.to_csv("output/results/TASTENET_beta_stats.csv", index=False)

    # opzionale: precedente analisi per age_group rimane qui se serve
    beta_df = pd.DataFrame(all_betas.numpy(), columns=X_COLS)
    z_df = pd.DataFrame(all_z.numpy(), columns=Z_COLS)
    analysis_df = pd.concat([z_df, beta_df], axis=1)
    group_stats = analysis_df.groupby("age_group")["dist_km"].agg(["mean", "std", "count"])
    print(f"Variazione del beta della distanza per ciascun gruppo:\n{group_stats}")
    group_stats.to_csv("output/results/TASTENET_distance_for_agegroup.csv")

if __name__ == "__main__":
    main()
