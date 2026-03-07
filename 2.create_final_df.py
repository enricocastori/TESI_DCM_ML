import pandas as pd
from pathlib import Path


def load_data():
    """Carica tutti i dataset necessari dai file raw/interim."""
    print("📂 Caricamento dati...")
    
    df_sll_deltas = pd.read_csv("data/interim/sll_indexes_deltas.csv", index_col=0)
    df_sll_no_deltas = pd.read_csv("data/interim/sll_sard_no_delta.csv", index_col=0)
    df_dc = pd.read_stata("data/raw/discrete_choice_data.dta", convert_categoricals=False)
    df_distances = pd.read_csv("data/interim/dist_sll_sardegna.csv", index_col=0)
    
    print(f"✓ Caricati: DC ({df_dc.shape[0]} righe), SLL deltas ({df_sll_deltas.shape[0]}), "
          f"SLL no-deltas ({df_sll_no_deltas.shape[0]}), Distanze ({df_distances.shape[0]})")
    
    return df_dc, df_sll_deltas, df_sll_no_deltas, df_distances


def prepare_discrete_choice(df_dc):
    """Filtra il dataset di discrete choice: anno 2021 e Sardegna (SLL > 2000)."""
    print("\n🔍 Filtraggio discrete choice data...")
    
    df_dc_clean = df_dc[df_dc["SLL_alternatives"].notna()].copy()
    df_dc_filtered = df_dc_clean[
        (df_dc_clean['year_begin'] == 2021) &
        (df_dc_clean['SLL_alternatives'] > 2000)
    ].copy()
    
    print(f"✓ Mantenuti {df_dc_filtered.shape[0]} record (anno 2021, Sardegna)")
    return df_dc_filtered


def merge_with_sll_deltas(df_dc_filtered, df_sll_deltas, df_distances):
    """Merge del dataset DC con SLL deltas e distanze."""
    print("\n🔗 Merge con SLL deltas...")
    
    # Merge con SLL indexes deltas
    df_merged = df_dc_filtered.merge(
        df_sll_deltas,
        on=["CodSLL_old", "SLL_alternatives"],
        how="left",
        validate="m:1"
    )
    print(f"✓ Dopo merge con SLL deltas: {df_merged.shape[0]} righe")
    
    # Merge con distanze
    df_merged = df_merged.merge(
        df_distances,
        on=["CodSLL_old", "SLL_alternatives"],
        how="left",
        validate="m:1"
    )
    print(f"✓ Dopo merge con distanze: {df_merged.shape[0]} righe")
    
    return df_merged


def merge_with_sll_no_deltas(df_dc_filtered, df_sll_no_deltas, df_distances):
    """Merge del dataset DC con SLL senza deltas (valori assoluti) e distanze."""
    print("\n🔗 Merge con SLL (senza deltas)...")
    
    # Rinomina REF_AREA a SLL_alternatives per uniformità
    df_sll_renamed = df_sll_no_deltas.rename(columns={"REF_AREA": "SLL_alternatives"})
    
    # Merge con SLL no deltas
    df_merged = df_dc_filtered.merge(
        df_sll_renamed,
        on="SLL_alternatives",
        how="left",
        validate="m:1"
    )
    print(f"✓ Dopo merge con SLL (senza deltas): {df_merged.shape[0]} righe")
    
    # Merge con distanze
    df_merged = df_merged.merge(
        df_distances,
        on=["CodSLL_old", "SLL_alternatives"],
        how="left",
        validate="m:1"
    )
    print(f"✓ Dopo merge con distanze: {df_merged.shape[0]} righe")
    
    return df_merged


def save_datasets(df_deltas, df_no_deltas):
    """Salva i dataset processati in CSV."""
    print("\n💾 Salvataggio file...")
    
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    
    # Dataset completo con deltas
    df_deltas.to_csv("data/processed/dc_plus_sll_index_2020.csv")
    print(f"✓ Salvato: dc_plus_sll_index_2020.csv ({df_deltas.shape[0]} righe)")
    
    # Sample del dataset con deltas
    df_deltas.head(1000).to_csv("data/processed/dc_plus_sll_index_2020_SAMPLE.csv")
    print(f"✓ Salvato: dc_plus_sll_index_2020_SAMPLE.csv (1000 righe)")
    
    # Dataset con SLL senza deltas
    df_no_deltas.to_csv("data/processed/dc_plus_sll_alternatives_2020.csv")
    print(f"✓ Salvato: dc_plus_sll_alternatives_2020.csv ({df_no_deltas.shape[0]} righe)")

    # Sample del dataset senza deltas
    df_no_deltas.head(1000).to_csv("data/processed/dc_plus_sll_alternatives_2020_SAMPLE.csv")
    print(f"✓ Salvato: dc_plus_sll_alternatives_2020_SAMPLE.csv (1000 righe)")


if __name__ == "__main__":
    print("=" * 60)
    print("CREAZIONE DATASET DI DISCRETE CHOICE + SLL FEATURES")
    print("=" * 60)
    
    # Carica dati
    df_dc, df_sll_deltas, df_sll_no_deltas, df_distances = load_data()
    
    # Prepara il dataset base
    df_dc_2021 = prepare_discrete_choice(df_dc)
    
    # Crea dataset con deltas
    df_with_deltas = merge_with_sll_deltas(df_dc_2021, df_sll_deltas, df_distances)
    
    # Crea dataset senza deltas (valori assoluti)
    df_with_no_deltas = merge_with_sll_no_deltas(df_dc_2021, df_sll_no_deltas, df_distances)
    
    # Salva
    save_datasets(df_with_deltas, df_with_no_deltas)
    
    print("\n" + "=" * 60)
    print("✅ COMPLETATO!")
    print("=" * 60)