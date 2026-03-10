"""
TasteNet: Neural network per modelli di scelta discreta con eterogeneità nei gusti
Questo file contiene le classi base riutilizzabili
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
from torch.utils.data import Dataset


def masked_log_softmax(logits: torch.Tensor, mask: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """
    Applica log-softmax mascherando alternative non valide
    logits: (B, J)
    mask:   (B, J) bool, True dove esiste alternativa valida
    """
    neg_inf = torch.finfo(logits.dtype).min
    logits = logits.masked_fill(~mask, neg_inf)
    return F.log_softmax(logits, dim=dim)


class ChoiceDataset(Dataset):
    """
    Dataset per modelli di scelta discreta in formato long
    Ogni gruppo rappresenta un choice situation con multiple alternative
    """
    
    def __init__(self, df: pd.DataFrame, z_cols: list, x_cols: list):
        """
        Args:
            df: DataFrame in formato long (ogni riga = un'alternativa)
            z_cols: colonne delle caratteristiche individuali (costanti nel gruppo)
            x_cols: colonne delle caratteristiche delle alternative (variano nel gruppo)
        """
        self.df = df.copy()
        self.z_cols = z_cols
        self.x_cols = x_cols
        
        # Sanity check: rimuovi gruppi senza scelta unica
        chosen_per_group = self.df.groupby("transizione_id")["choice"].sum()
        valid_groups = chosen_per_group[chosen_per_group == 1].index
        self.df = self.df[self.df["transizione_id"].isin(valid_groups)].copy()
        
        # Lista dei group ids
        self.group_ids = self.df["transizione_id"].drop_duplicates().tolist()
        
        # Ordina per gruppo e alternativa
        self.df.sort_values(["transizione_id", "SLL_alternatives"], inplace=True)
    
    def __len__(self):
        return len(self.group_ids)
    
    def __getitem__(self, idx: int):
        gid = self.group_ids[idx]
        g = self.df[self.df["transizione_id"] == gid]
        
        # Z: caratteristiche individuali (prima riga, costanti nel gruppo)
        z = g[self.z_cols].iloc[0].to_numpy(dtype=np.float32)
        
        # X: caratteristiche alternative (tutte le righe)
        x = g[self.x_cols].to_numpy(dtype=np.float32)
        
        # y: indice dell'alternativa scelta (0..J-1)
        y_idx = int(np.argmax(g["choice"].to_numpy(dtype=np.int64)))
        
        return {
            "z": torch.from_numpy(z),
            "x": torch.from_numpy(x),
            "y": torch.tensor(y_idx, dtype=torch.long)
        }


def collate_choice(batch):
    """
    Collate function per DataLoader
    Padda le alternative a Jmax nel batch
    
    Returns:
        Z: (B, Dz) caratteristiche individuali
        X: (B, Jmax, K) caratteristiche alternative (padded)
        y: (B,) indici delle scelte
        mask: (B, Jmax) maschera delle alternative valide
    """
    z_list = [b["z"] for b in batch]
    x_list = [b["x"] for b in batch]
    y = torch.stack([b["y"] for b in batch], dim=0)
    
    Z = torch.stack(z_list, dim=0)  # (B, Dz)
    
    # Padding a Jmax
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


class TasteNet(nn.Module):
    """
    TasteNet: rete neurale che mappa caratteristiche individuali a coefficienti beta
    Implementa eterogeneità nei gusti attraverso beta(Z)
    """
    
    def __init__(self, z_dim: int, x_dim: int, hidden_dim: int = 64, beta_dim: int = None):
        """
        Args:
            z_dim: dimensione delle caratteristiche individuali
            x_dim: dimensione delle caratteristiche delle alternative
            hidden_dim: dimensione dello strato nascosto
            beta_dim: dimensione dei coefficienti beta (default = x_dim)
        """
        super().__init__()
        self.z_dim = z_dim
        self.x_dim = x_dim
        self.beta_dim = beta_dim or x_dim
        
        # Rete per mappare Z -> beta
        self.beta_net = nn.Sequential(
            nn.Linear(z_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, self.beta_dim)
        )
    
    def forward(self, Z: torch.Tensor, X: torch.Tensor, mask: torch.Tensor):
        """
        Forward pass
        
        Args:
            Z: (B, z_dim) caratteristiche individuali
            X: (B, J, x_dim) caratteristiche alternative
            mask: (B, J) maschera delle alternative valide
        
        Returns:
            log_probs: (B, J) log-probabilità per ogni alternativa
        """
        # Calcola beta per ogni individuo
        beta = self.beta_net(Z)  # (B, beta_dim)
        
        # Calcola utility: V_{b,j} = sum_k beta_{b,k} * X_{b,j,k}
        # einsum: (B,K) x (B,J,K) -> (B,J)
        logits = torch.einsum("bk,bjk->bj", beta, X)
        
        # Applica masked log-softmax
        log_probs = masked_log_softmax(logits, mask, dim=1)
        
        return log_probs


class TasteNetMNL(nn.Module):
    """
    TasteNet MNL con vincoli di segno sui coefficienti
    Versione avanzata che permette di imporre beta <= 0 per certe feature (es. distanza)
    """
    
    def __init__(self, dz: int, k: int, hidden: int = 64, negative_beta_idxs=None):
        """
        Args:
            dz: dimensione delle caratteristiche individuali (Z)
            k: dimensione delle caratteristiche alternative (X)
            hidden: dimensione dello strato nascosto
            negative_beta_idxs: lista di indici di feature che devono avere beta <= 0
        """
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
        
        Args:
            raw_beta: (B, K) coefficienti raw dalla rete
        
        Returns:
            beta: (B, K) coefficienti con vincoli applicati
        """
        beta = raw_beta.clone()
        
        # Impone beta <= 0 via -exp(raw) per indici specifici
        for j in self.negative_beta_idxs:
            beta[:, j] = -torch.exp(raw_beta[:, j])
        
        # Altri coefficienti lasciati liberi (identità)
        return beta
    
    def forward(self, Z: torch.Tensor, X: torch.Tensor):
        """
        Forward pass
        
        Args:
            Z: (B, Dz) caratteristiche individuali
            X: (B, J, K) caratteristiche alternative
        
        Returns:
            logits: (B, J) utility per ogni alternativa
            beta: (B, K) coefficienti individuali
        """
        raw_beta = self.net(Z)                 # (B, K)
        beta = self.transform_betas(raw_beta)  # (B, K)
        
        # utility: V_{b,j} = sum_k beta_{b,k} * X_{b,j,k}
        # einsum: (B,K) x (B,J,K) -> (B,J)
        logits = torch.einsum("bk,bjk->bj", beta, X)
        
        return logits, beta
