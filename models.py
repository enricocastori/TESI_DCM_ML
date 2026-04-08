"""
Modelli di scelta discreta con approccio OOP
"""
import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import plot_tree
from statsmodels.discrete.conditional_models import ConditionalLogit
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader


class ConditionalLogitModel:
    """
    Modello Conditional Logit (statsmodels)
    NON usa individual_cols, solo base_cols (alternative-specific)
    """
    
    def __init__(self, base_cols, results_dir="output/results", model_name="CL"):
        self.base_cols = base_cols
        self.results_dir = results_dir
        self.model_name = model_name
        self.scaler = StandardScaler()
        self.model = None
        self.result = None
        self.metrics = {}
        self.beta_stats = None
        
    def prepare_data(self, df):
        """Prepara dati: conversione numerica e gestione NA"""
        df = df.copy()
        X_cols = [c for c in self.base_cols if c in df.columns]
        
        for c in X_cols:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        
        df[X_cols] = df[X_cols].fillna(0.0)
        return df, X_cols
    
    def fit(self, train_df):
        """Fit del modello su training set"""
        train_df, X_cols = self.prepare_data(train_df)
        
        X_train = self.scaler.fit_transform(train_df[X_cols].values)
        y_train = train_df["choice"].values
        groups_train = train_df["transizione_id"].values
        
        self.model = ConditionalLogit(y_train, X_train, groups=groups_train)
        self.result = self.model.fit(method="bfgs", maxiter=300, disp=False)
        
        # Salva beta statistics
        self.beta_stats = pd.DataFrame({
            "variable": X_cols,
            "beta": self.result.params,
            "std_err": self.result.bse,
            "t_stat": self.result.tvalues,
            "p_value": self.result.pvalues,
            "odds_ratio_exp_beta": np.exp(self.result.params)
        }).sort_values("odds_ratio_exp_beta", ascending=False)

        num_cols = self.beta_stats.select_dtypes(include=[np.number]).columns
        self.beta_stats[num_cols] = self.beta_stats[num_cols].round(3)
        
        print(f"[{self.model_name}] Model fitted successfully")
        return self
    
    def evaluate(self, test_df, train_df):
        """Valuta il modello sul test set"""
        test_df, X_cols = self.prepare_data(test_df)
        
        X_test = self.scaler.transform(test_df[X_cols].values)
        V = X_test @ self.result.params
        
        df_pred = test_df[["transizione_id", "SLL_alternatives", "choice"]].copy()
        df_pred["V"] = V
        df_pred["V_max_g"] = df_pred.groupby("transizione_id")["V"].transform("max")
        df_pred["expV"] = np.exp(df_pred["V"] - df_pred["V_max_g"])
        df_pred["den"] = df_pred.groupby("transizione_id")["expV"].transform("sum")
        df_pred["p"] = df_pred["expV"] / df_pred["den"]
        
        # Calcola metriche
        top1 = self._top_k_accuracy(df_pred, k=1)
        top2 = self._top_k_accuracy(df_pred, k=2)
        top3 = self._top_k_accuracy(df_pred, k=3)
        
        # NLL
        log_likelihood_test = (df_pred["choice"] * np.log(df_pred["p"] + 1e-10)).sum()
        n_groups_test = df_pred["transizione_id"].nunique()
        test_nll = -log_likelihood_test / n_groups_test
        
        self.metrics = {
            "model": self.model_name,
            "NLL": test_nll,
            "Top-1 accuracy": top1,
            "Top-2 accuracy": top2,
            "Top-3 accuracy": top3,
            "n_train": len(train_df),
            "n_test": len(test_df)
        }
        
        print(f"[{self.model_name}] Top-1: {top1:.3f} | Top-2: {top2:.3f} | Top-3: {top3:.3f} | NLL: {test_nll:.3f}")
        return self.metrics
    
    def _top_k_accuracy(self, df_pred, k):
        """Calcola top-k accuracy"""
        topk = (
            df_pred.sort_values(["transizione_id", "p"], ascending=[True, False])
            .groupby("transizione_id")
            .head(k)
        )
        
        true_alt = (
            df_pred[df_pred["choice"] == 1][["transizione_id", "SLL_alternatives"]]
            .rename(columns={"SLL_alternatives": "alt_true"})
        )
        
        eval_df = topk.merge(true_alt, on="transizione_id", how="inner")
        eval_df["hit"] = eval_df["SLL_alternatives"] == eval_df["alt_true"]
        hit_by_group = eval_df.groupby("transizione_id")["hit"].any()
        
        return hit_by_group.mean()
    
    def save_results(self):
        """Salva metriche e beta stats in CSV"""
        os.makedirs(self.results_dir, exist_ok=True)
        
        # Metrics
        metrics_df = pd.DataFrame({
            "metric": ["NLL", "Top-1 accuracy", "Top-2 accuracy", "Top-3 accuracy", "n_train", "n_test"],
            "value": [
                self.metrics["NLL"],
                self.metrics["Top-1 accuracy"],
                self.metrics["Top-2 accuracy"],
                self.metrics["Top-3 accuracy"],
                self.metrics["n_train"],
                self.metrics["n_test"]
            ]
        })
        metrics_df.to_csv(os.path.join(self.results_dir, f"{self.model_name}_metrics.csv"), index=False)
        
        # Beta stats
        beta_stats_to_save = self.beta_stats.copy()
        num_cols = beta_stats_to_save.select_dtypes(include=[np.number]).columns
        beta_stats_to_save[num_cols] = beta_stats_to_save[num_cols].round(3)
        beta_stats_to_save.to_csv(os.path.join(self.results_dir, f"{self.model_name}_beta_stats.csv"), index=False)
        
        print(f"[{self.model_name}] Results saved in {self.results_dir}")


class RandomForestModel:
    """
    Modello Random Forest
    USA sia base_cols che individual_cols
    """
    
    def __init__(self, base_cols, individual_cols, results_dir="output/results", img_dir="output/img", model_name="RF"):
        self.base_cols = base_cols
        self.individual_cols = individual_cols
        self.results_dir = results_dir
        self.img_dir = img_dir
        self.model_name = model_name
        self.rf = None
        self.metrics = {}
        self.feature_importances = None
        
    def prepare_features(self, train, test):
        """Prepara features per RF usando base_cols + individual_cols."""
        feature_cols = [
            col for col in (self.base_cols + self.individual_cols)
            if col in train.columns and col in test.columns
        ]
        
        train = train.copy()
        test = test.copy()
        
        # Conversione numerica per tutte le feature
        for col in feature_cols:
            train[col] = pd.to_numeric(train[col], errors="coerce")
            test[col] = pd.to_numeric(test[col], errors="coerce")
        
        # Riempi NaN con 0
        train[feature_cols] = train[feature_cols].fillna(0.0)
        test[feature_cols] = test[feature_cols].fillna(0.0)
        
        X_train = train[feature_cols]
        X_test = test[feature_cols]
        
        return X_train, X_test
    
    def fit(self, train_df):
        """Fit Random Forest"""
        self.train_df = train_df.copy()
        X_train, _ = self.prepare_features(train_df, train_df)
        y_train = train_df['choice']
        
        self.rf = RandomForestClassifier(
            n_estimators=1000,
            max_features="sqrt",
            min_samples_leaf=50,
            max_depth=10,
            n_jobs=-1,
            random_state=42,
            bootstrap=True,
        )
        
        self.rf.fit(X_train, y_train)
        
        # Feature importances
        self.feature_importances = pd.DataFrame({
            'feature': X_train.columns,
            'importance': self.rf.feature_importances_
        }).sort_values(by='importance', ascending=False)
        
        print(f"[{self.model_name}] Model fitted successfully")
        return self
    
    def evaluate(self, test_df, train_df):
        """Valuta il modello sul test set"""
        test_df = test_df.copy()
        X_train, X_test = self.prepare_features(train_df, test_df)
        
        test_df['pred_prob'] = self.rf.predict_proba(X_test)[:, 1]
        
        # Top-k accuracy
        top1 = self._compute_topk(test_df, k=1)
        top2 = self._compute_topk(test_df, k=2)
        top3 = self._compute_topk(test_df, k=3)
        
        self.metrics = {
            "model": self.model_name,
            "Top-1 accuracy": top1,
            "Top-2 accuracy": top2,
            "Top-3 accuracy": top3,
            "n_train": len(train_df),
            "n_test": len(test_df)
        }
        
        print(f"[{self.model_name}] Top-1: {top1:.3f} | Top-2: {top2:.3f} | Top-3: {top3:.3f}")
        return self.metrics
    
    def _compute_topk(self, test_df, k):
        """Calcola top-k accuracy"""
        def get_topk_match(group_df):
            top_alts = group_df.nlargest(k, 'pred_prob')['SLL_alternatives'].values
            actual = group_df[group_df['choice'] == 1]['SLL_alternatives'].values
            return 1 if len(actual) > 0 and actual[0] in top_alts else 0
        
        comparison = test_df.groupby('transizione_id', observed=True).apply(
            get_topk_match, include_groups=False
        )
        return float(comparison.mean())
    
    def save_results(self):
        """Salva metriche e feature importances"""
        os.makedirs(self.results_dir, exist_ok=True)
        
        # Metrics
        metrics_df = pd.DataFrame({
            "metric": ["Top-1 accuracy", "Top-2 accuracy", "Top-3 accuracy", "n_train", "n_test"],
            "value": [
                self.metrics["Top-1 accuracy"],
                self.metrics["Top-2 accuracy"],
                self.metrics["Top-3 accuracy"],
                self.metrics["n_train"],
                self.metrics["n_test"]
            ]
        })
        metrics_df.to_csv(os.path.join(self.results_dir, f"{self.model_name}_metrics.csv"), index=False)
        
        # Feature importances
        self.feature_importances.to_csv(
            os.path.join(self.results_dir, f"{self.model_name}_feature_importances.csv"), 
            index=False
        )
        
        print(f"[{self.model_name}] Results saved in {self.results_dir}")
    
    def save_tree_plots(self, n_trees=5):
        """Salva plot dei top-n alberi più superficiali"""
        os.makedirs(self.img_dir, exist_ok=True)
        
        tree_depths = [(idx, tree.get_depth()) for idx, tree in enumerate(self.rf.estimators_)]
        tree_depths.sort(key=lambda x: x[1])
        top_trees = tree_depths[:n_trees]
        
        X_train, _ = self.prepare_features(self.train_df, self.train_df)
        feature_names = X_train.columns.tolist()
        
        for rank, (tree_idx, depth) in enumerate(top_trees, 1):
            tree = self.rf.estimators_[tree_idx]
            
            plt.figure(figsize=(30, 10))
            plot_tree(
                tree,
                feature_names=feature_names,
                filled=True,
                max_depth=2,
                fontsize=14,
                proportion=True,
                precision=2,
            )
            
            title = f"Tree #{rank} | Depth: {depth}"
            plt.suptitle(title, fontsize=16, y=0.98)
            
            plt.savefig(
                os.path.join(self.img_dir, f"tree_{self.model_name}_rank{rank}.png"),
                bbox_inches="tight",
            )
            plt.close()
        print(f"[{self.model_name}] {n_trees} tree plots saved in {self.img_dir}")


class TasteNetModel:
    """
    Modello TasteNet MNL con eterogeneità
    USA sia z_cols (individual) che x_cols (alternative-specific)
    """
    
    def __init__(self, z_cols, x_cols, results_dir="output/results", model_name="TasteNet", negative_beta_idxs=None):
        self.z_cols = z_cols
        self.x_cols = x_cols
        self.results_dir = results_dir
        self.model_name = model_name
        self.negative_beta_idxs = negative_beta_idxs or [0]  # default: dist_km (primo elemento)
        self.net = None
        self.metrics = {}
        self.beta_stats = None
        self.scaler_z = None
        self.scaler_x = None

    class ChoiceDataset(Dataset):
        """Dataset per modelli di scelta discreta in formato long."""

        def __init__(self, df: pd.DataFrame, z_cols: list, x_cols: list):
            self.df = df.copy()
            self.z_cols = z_cols
            self.x_cols = x_cols

            chosen_per_group = self.df.groupby("transizione_id")["choice"].sum()
            valid_groups = chosen_per_group[chosen_per_group == 1].index
            self.df = self.df[self.df["transizione_id"].isin(valid_groups)].copy()

            self.group_ids = self.df["transizione_id"].drop_duplicates().tolist()
            self.df.sort_values(["transizione_id", "SLL_alternatives"], inplace=True)

        def __len__(self):
            return len(self.group_ids)

        def __getitem__(self, idx: int):
            gid = self.group_ids[idx]
            g = self.df[self.df["transizione_id"] == gid]

            z = g[self.z_cols].iloc[0].to_numpy(dtype=np.float32)
            x = g[self.x_cols].to_numpy(dtype=np.float32)
            y_idx = int(np.argmax(g["choice"].to_numpy(dtype=np.int64)))

            return {
                "z": torch.from_numpy(z),
                "x": torch.from_numpy(x),
                "y": torch.tensor(y_idx, dtype=torch.long),
            }

    class TasteNetMNL(nn.Module):
        """TasteNet MNL con vincoli di segno sui coefficienti."""

        def __init__(self, dz: int, k: int, hidden: int = 64, negative_beta_idxs=None):
            super().__init__()
            self.dz = dz
            self.k = k
            self.negative_beta_idxs = set(negative_beta_idxs or [])

            self.net = nn.Sequential(
                nn.Linear(dz, hidden),
                nn.ReLU(),
                nn.Linear(hidden, k),
            )

        def transform_betas(self, raw_beta: torch.Tensor) -> torch.Tensor:
            beta = raw_beta.clone()

            for j in self.negative_beta_idxs:
                beta[:, j] = -torch.exp(raw_beta[:, j])

            return beta

        def forward(self, Z: torch.Tensor, X: torch.Tensor):
            raw_beta = self.net(Z)
            beta = self.transform_betas(raw_beta)
            logits = torch.einsum("bk,bjk->bj", beta, X)
            return logits, beta

    @staticmethod
    def masked_log_softmax(logits: torch.Tensor, mask: torch.Tensor, dim: int = -1) -> torch.Tensor:
        """Applica log-softmax mascherando alternative non valide."""
        neg_inf = torch.finfo(logits.dtype).min
        logits = logits.masked_fill(~mask, neg_inf)
        return F.log_softmax(logits, dim=dim)

    @staticmethod
    def collate_choice(batch):
        """Collate function con padding delle alternative a Jmax."""
        z_list = [b["z"] for b in batch]
        x_list = [b["x"] for b in batch]
        y = torch.stack([b["y"] for b in batch], dim=0)

        Z = torch.stack(z_list, dim=0)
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
    
    def _prepare_data(self, df):
        """Prepara e scala i dati come nel main originale"""        
        df = df.copy()
        
        # 1) Converti a numerico
        for col in self.z_cols + self.x_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        
        # 2) Rimpiazza NaN
        df[self.z_cols] = df[self.z_cols].fillna(0.0)
        df[self.x_cols] = df[self.x_cols].fillna(0.0)
        
        return df
    
    def fit(self, train_df, dev_df, epochs=30, lr=0.001, batch_size=256):
        """Training con early stopping su dev set"""
        # Prepara e scala i dati (fit scaler su train)
        train_df = self._prepare_data(train_df)
        dev_df = self._prepare_data(dev_df)
        
        # 3) Scaling (IMPORTANTE)
        self.scaler_z = StandardScaler()
        self.scaler_x = StandardScaler()
        
        train_df[self.z_cols] = self.scaler_z.fit_transform(train_df[self.z_cols])
        train_df[self.x_cols] = self.scaler_x.fit_transform(train_df[self.x_cols])
        
        # Applica stessi scaler a dev
        dev_df[self.z_cols] = self.scaler_z.transform(dev_df[self.z_cols])
        dev_df[self.x_cols] = self.scaler_x.transform(dev_df[self.x_cols])
        
        # Prepara dataset
        train_ds = self.ChoiceDataset(train_df, self.z_cols, self.x_cols)
        dev_ds = self.ChoiceDataset(dev_df, self.z_cols, self.x_cols)
        
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=self.collate_choice)
        dev_loader = DataLoader(dev_ds, batch_size=512, shuffle=False, collate_fn=self.collate_choice)
        
        # Inizializza modello (usa TasteNetMNL con vincoli)
        dz = len(self.z_cols)
        k = len(self.x_cols)
        self.net = self.TasteNetMNL(dz=dz, k=k, hidden=64, negative_beta_idxs=self.negative_beta_idxs)
        
        optimizer = optim.Adam(self.net.parameters(), lr=lr, weight_decay=0.0)
        
        best_dev_nll = float('inf')
        best_state = None
        
        for epoch in range(epochs):
            # Train
            self.net.train()
            train_loss = 0.0
            n_batches = 0
            
            for Z, X, y, mask in train_loader:
                optimizer.zero_grad()
                
                logits, beta = self.net(Z, X)
                log_probs = self.masked_log_softmax(logits, mask, dim=1)
                loss = torch.nn.functional.nll_loss(log_probs, y)
                
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
                n_batches += 1
            
            train_nll = train_loss / max(1, n_batches)
            
            # Dev evaluation
            self.net.eval()
            dev_loss = 0.0
            dev_correct1 = 0
            dev_correct2 = 0
            dev_correct3 = 0
            dev_total = 0
            
            with torch.no_grad():
                for Z, X, y, mask in dev_loader:
                    logits, beta = self.net(Z, X)
                    log_probs = self.masked_log_softmax(logits, mask, dim=1)
                    
                    loss = torch.nn.functional.nll_loss(log_probs, y, reduction='sum')
                    dev_loss += loss.item()
                    
                    # Top-k accuracy
                    preds = torch.argmax(log_probs, dim=1)
                    topk = torch.topk(log_probs, k=3, dim=1).indices
                    
                    dev_correct1 += int((preds == y).sum().item())
                    dev_correct2 += int((topk[:, :2] == y.unsqueeze(1)).any(dim=1).sum().item())
                    dev_correct3 += int((topk[:, :3] == y.unsqueeze(1)).any(dim=1).sum().item())
                    dev_total += y.shape[0]
            
            dev_nll = dev_loss / max(1, dev_total)
            dev_acc1 = dev_correct1 / max(1, dev_total)
            dev_acc2 = dev_correct2 / max(1, dev_total)
            dev_acc3 = dev_correct3 / max(1, dev_total)
            
            if dev_nll < best_dev_nll:
                best_dev_nll = dev_nll
                best_state = {k: v.cpu().clone() for k, v in self.net.state_dict().items()}
            
            if (epoch + 1) % 10 == 0:
                print(f"[{self.model_name}] Epoch {epoch+1}/{epochs} | train_nll={train_nll:.4f} | dev_nll={dev_nll:.4f} | dev_acc1={dev_acc1:.3f} | dev_acc2={dev_acc2:.3f} | dev_acc3={dev_acc3:.3f}")
        
        # Restore best model
        if best_state is not None:
            self.net.load_state_dict(best_state)
        
        print(f"[{self.model_name}] Training completed. Best dev_nll: {best_dev_nll:.4f}")
        
        # Calcola beta statistics
        self._compute_beta_stats(dev_loader)
        
        return self
    
    def _compute_beta_stats(self, dev_loader):
        """
        Calcola statistiche dei beta
        
        NOTA: beta_std rappresenta l'ETEROGENEITA' (quanto variano i beta tra individui),
        NON l'errore standard della stima. Per questo motivo, non calcoliamo t-stat e p-value
        che sarebbero fuorvianti (beta_std / sqrt(n) non è lo standard error corretto).
        """
        self.net.eval()
        all_betas = []
        
        with torch.no_grad():
            for Z, X, y, mask in dev_loader:
                logits, betas = self.net(Z, X)
                all_betas.append(betas.cpu().numpy())
        
        all_betas = np.vstack(all_betas)
        
        # Statistiche aggregate
        beta_mean = all_betas.mean(axis=0)
        beta_std = all_betas.std(axis=0)  # Misura eterogeneità, non SE
        
        self.beta_stats = pd.DataFrame({
            "variable": self.x_cols,
            "beta_mean": beta_mean,
            "beta_std_heterogeneity": beta_std,  # Rinominato per chiarezza
        })

        num_cols = self.beta_stats.select_dtypes(include=[np.number]).columns
        self.beta_stats[num_cols] = self.beta_stats[num_cols].round(3)
    
    def evaluate(self, test_df, train_df):
        """Valuta il modello sul test set (metodo fedele a eval_nll_acc originale)"""
        # Prepara e scala test_df con gli stessi scaler del training
        test_df = self._prepare_data(test_df)
        test_df[self.z_cols] = self.scaler_z.transform(test_df[self.z_cols])
        test_df[self.x_cols] = self.scaler_x.transform(test_df[self.x_cols])
        
        test_ds = self.ChoiceDataset(test_df, self.z_cols, self.x_cols)
        test_loader = DataLoader(test_ds, batch_size=512, shuffle=False, collate_fn=self.collate_choice)
        
        self.net.eval()
        test_loss = 0.0
        test_correct1 = 0
        test_correct2 = 0
        test_correct3 = 0
        test_total = 0
        
        with torch.no_grad():
            for Z, X, y, mask in test_loader:
                logits, beta = self.net(Z, X)
                log_probs = self.masked_log_softmax(logits, mask, dim=1)
                
                loss = torch.nn.functional.nll_loss(log_probs, y, reduction='sum')
                test_loss += loss.item()
                
                # Top-k accuracy
                preds = torch.argmax(log_probs, dim=1)
                topk = torch.topk(log_probs, k=3, dim=1).indices
                
                test_correct1 += int((preds == y).sum().item())
                test_correct2 += int((topk[:, :2] == y.unsqueeze(1)).any(dim=1).sum().item())
                test_correct3 += int((topk[:, :3] == y.unsqueeze(1)).any(dim=1).sum().item())
                test_total += y.shape[0]
        
        test_nll = test_loss / max(1, test_total)
        test_acc1 = test_correct1 / max(1, test_total)
        test_acc2 = test_correct2 / max(1, test_total)
        test_acc3 = test_correct3 / max(1, test_total)
        
        self.metrics = {
            "model": self.model_name,
            "NLL": test_nll,
            "Top-1 accuracy": test_acc1,
            "Top-2 accuracy": test_acc2,
            "Top-3 accuracy": test_acc3,
            "n_train": len(train_df),
            "n_test": len(test_df)
        }
        
        print(f"[{self.model_name}] Top-1: {test_acc1:.3f} | Top-2: {test_acc2:.3f} | Top-3: {test_acc3:.3f} | NLL: {test_nll:.3f}")
        return self.metrics
    
    def _compute_topk(self, test_df, k):
        """Calcola top-k accuracy (backup method, non più usato)"""
        def get_topk_match(group_df):
            top_alts = group_df.nlargest(k, 'pred_prob')['SLL_alternatives'].values
            actual = group_df[group_df['choice'] == 1]['SLL_alternatives'].values
            return 1 if len(actual) > 0 and actual[0] in top_alts else 0
        
        comparison = test_df.groupby('transizione_id', observed=True).apply(
            get_topk_match, include_groups=False
        )
        return float(comparison.mean())
    
    def save_results(self):
        """Salva metriche e beta stats"""
        os.makedirs(self.results_dir, exist_ok=True)
        
        # Metrics
        metrics_df = pd.DataFrame({
            "metric": ["NLL", "Top-1 accuracy", "Top-2 accuracy", "Top-3 accuracy", "n_train", "n_test"],
            "value": [
                self.metrics["NLL"],
                self.metrics["Top-1 accuracy"],
                self.metrics["Top-2 accuracy"],
                self.metrics["Top-3 accuracy"],
                self.metrics["n_train"],
                self.metrics["n_test"]
            ]
        })
        metrics_df.to_csv(os.path.join(self.results_dir, f"{self.model_name}_metrics.csv"), index=False)
        
        # Beta stats
        if self.beta_stats is not None:
            beta_stats_to_save = self.beta_stats.copy()
            num_cols = beta_stats_to_save.select_dtypes(include=[np.number]).columns
            beta_stats_to_save[num_cols] = beta_stats_to_save[num_cols].round(3)
            beta_stats_to_save.to_csv(
                os.path.join(self.results_dir, f"{self.model_name}_beta_stats.csv"), 
                index=False
            )
        
        print(f"[{self.model_name}] Results saved in {self.results_dir}")
