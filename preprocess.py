import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split


class Preprocessor:
    """Classe per il preprocessing riutilizzabile nei vari script.

    Metodi disponibili (nominati come prima nel repo):
    - preprocess(df, l_drop, l_cat)
    - remove_wrong_transiction(df)
    - women_only(df, female_col)
    - men_only(df, female_col)
    - young_only(df, age_col)
    - adults_only(df, age_col)
    - different_sll_only(df, same_sll_col, id_col)
    - no_SLL_origin(df, group_col, alt_col, origin_col, choice_col)
    - train_test_split_by_group(df, test_size, random_state)
    - train_dev_test_split_by_group(df, group_col, test_size, dev_size, random_state)
    """

    def __init__(self):
        pass

    def preprocess(self, df, l_drop: list, l_cat: list):
        """Elimina variabili non utili per l'analisi e converte in categoriche quelle indicate.
        Args:
            df (pd.DataFrame): DataFrame da preprocessare.
            l_drop (list): Lista di colonne da eliminare.
            l_cat (list): Lista di colonne da convertire in categoriche."""
        df = df.drop(columns=l_drop, errors='ignore')

        for col in l_cat:
            if col in df.columns:
                df[col] = df[col].astype('category')

        return df

        
    def remove_na(self, df):
        """Rimuove osservazioni con valori NA e stampa la percentuale di osservazioni eliminate.
        Args:
            df (pd.DataFrame): DataFrame da pulire."""
        tot = len(df)
        n_obs_with_na = df.isna().any(axis=1).sum()
        perc = (n_obs_with_na / tot) * 100 if tot > 0 else 0

        df = df.dropna()
        print(f"Percentuale di Osservazioni eliminate sul totale: {perc:.2f}%")

        return df

    def remove_wrong_transiction(self, df):
        df = df.copy()
        # Converto choice a numerico prima della somma (potrebbe essere categorico)
        df["choice_numeric"] = pd.to_numeric(df["choice"], errors="coerce")
        valid_ids = df.groupby("transizione_id", observed=True)["choice_numeric"].sum()
        valid_ids = valid_ids[valid_ids == 1].index
        df_clean = df[df["transizione_id"].isin(valid_ids)].copy()
        df_clean = df_clean.drop(columns=["choice_numeric"], errors='ignore')
        n_eliminate = len(df) - len(df_clean)

        print("--- ELIMINAZIONE TRANSAZIONI CON SUM CHOICE != 1 ---")
        print("Osservazioni totali iniziali:", len(df))
        print("Osservazioni finali:", len(df_clean))
        print("Osservazioni eliminate:", n_eliminate)

        df_clean = df_clean.drop(columns=["Unnamed: 0"], errors='ignore')

        return df_clean

    def women_only(self, df, female_col="female"):
        df = df.copy()
        if female_col not in df.columns:
            raise KeyError(f"La colonna '{female_col}' non esiste nel dataframe.")
        return df[df[female_col] == 1].copy()

    def men_only(self, df, female_col="female"):
        df = df.copy()
        if female_col not in df.columns:
            raise KeyError(f"La colonna '{female_col}' non esiste nel dataframe.")
        return df[df[female_col] == 0].copy()

    def young_only(self, df, age_col="age_group"):
        df = df.copy()
        if age_col not in df.columns:
            raise KeyError(f"La colonna '{age_col}' non esiste nel dataframe.")
        return df[df[age_col] < 5].copy()

    def adults_only(self, df, age_col="age_group"):
        df = df.copy()
        if age_col not in df.columns:
            raise KeyError(f"La colonna '{age_col}' non esisti nel dataframe.")
        return df[df[age_col] > 5].copy()

    def different_sll_only(self, df, same_sll_col="same_SLL", id_col="transizione_id"):
        df = df.copy()
        n_obs_initial = len(df)
        individuals_to_drop = (
            df.loc[df[same_sll_col] == 1, id_col]
            .unique()
        )
        df_filtered = df.loc[~df[id_col].isin(individuals_to_drop)]
        n_obs_final = len(df_filtered)
        perc_removed = 100 * (n_obs_initial - n_obs_final) / n_obs_initial if n_obs_initial>0 else 0
        return df_filtered, perc_removed

    def no_SLL_origin(self, df, group_col="transizione_id", alt_col="SLL_alternatives",
                      origin_col="CodSLL_old", choice_col="choice"):
        df = df.copy()
        
        # Converto choice a numerico se è categorico
        df["choice_num_temp"] = pd.to_numeric(df[choice_col], errors="coerce")
        
        # Identifica righe dove alternativa == origine
        mask_origin_alt = df[alt_col] == df[origin_col]
        
        # Identifica gruppi in cui la riga rimossa era quella scelta
        groups_to_drop = df.loc[mask_origin_alt & (df["choice_num_temp"] == 1), group_col].unique()
        
        # Rimuovi interi gruppi problematici
        df = df[~df[group_col].isin(groups_to_drop)].copy()
        
        # Rigeneramagliara dopo il filtraggio (evita index mismatch)
        mask_origin_alt = df[alt_col] == df[origin_col]
        
        # Rimuovi le alternative origine nei gruppi rimanenti
        df = df[~mask_origin_alt].copy()
        
        # Controllo sicurezza: ogni gruppo deve avere esattamente 1 scelta
        df["choice_num_temp"] = pd.to_numeric(df[choice_col], errors="coerce")
        check = df.groupby(group_col)["choice_num_temp"].sum()
        valid_groups = check[check == 1].index
        df = df[df[group_col].isin(valid_groups)]
        df = df.drop(columns=["choice_num_temp"], errors='ignore')
        
        return df

    def train_test_split_by_group(self, df, test_size=0.3, random_state=42):
        transitions = df[['transizione_id']].drop_duplicates()
        train_transitions, test_transitions = train_test_split(
            transitions,
            test_size=test_size,
            random_state=random_state
        )
        train = df.merge(train_transitions, on=['transizione_id'], how='inner')
        test = df.merge(test_transitions, on=['transizione_id'], how='inner')
        print("Osservazioni train:", len(train))
        print("Osservazioni test:", len(test))
        print("Transizioni train:", train_transitions.shape[0])
        print("Transizioni test:", test_transitions.shape[0])
        return train, test
    
        # split per gruppi (importante: non splittare righe!)
    
    def train_dev_test_split_by_group(self, df, group_col="transizione_id", test_size=0.15, dev_size=0.15, random_state=42):
        all_gids = df[group_col].drop_duplicates().values
        rng = np.random.default_rng(42)
        rng.shuffle(all_gids)

        n = len(all_gids)
        train_g = set(all_gids[: int(0.7*n)])
        dev_g   = set(all_gids[int(0.7*n): int(0.85*n)])
        test_g  = set(all_gids[int(0.85*n):])

        df_train = df[df[group_col].isin(train_g)].copy()
        df_dev   = df[df[group_col].isin(dev_g)].copy()
        df_test  = df[df[group_col].isin(test_g)].copy()
        print("Osservazioni train:", len(df_train))
        print("Osservazioni dev:", len(df_dev))
        print("Osservazioni test:", len(df_test))
        return df_train, df_dev, df_test

