"""
Script per visualizzare i risultati di tutti gli esperimenti
Crea plot comparativi delle metriche (Top-k accuracy e NLL) tra i modelli
"""
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
from pathlib import Path

# Setup plot style
plt.style.use('seaborn-v0_8-darkgrid')
plt.rcParams['figure.figsize'] = (16, 10)
plt.rcParams['font.size'] = 10

# Directory di output
OUTPUT_IMG_DIR = os.path.join("output", "combined_plots")
os.makedirs(OUTPUT_IMG_DIR, exist_ok=True)

# Trova tutti i file combined_metrics.csv
base_dir = Path(".")
metric_files = list(base_dir.glob("output/*/results/combined_metrics.csv"))

print(f"Trovati {len(metric_files)} esperimenti")
print()

# Carica tutti i dati
experiments = []
for file_path in sorted(metric_files):
    # Estrai dataset e config dal path
    parts = file_path.parent.parent.name.split("_")
    
    # Parse: output_dc_plus_sll_alternatives_config1 or output_dc_plus_sll_index_config1
    if "alternatives" in file_path.parent.parent.name:
        dataset = "Alternatives"
    else:
        dataset = "Index (delta)"
    
    config = parts[-1]  # config1, config2, config3
    
    # Carica metriche
    df = pd.read_csv(file_path)
    
    experiments.append({
        'dataset': dataset,
        'config': config,
        'path': file_path,
        'data': df
    })
    
    print(f"✓ {dataset:20} - {config:8} - {len(df)} modelli")

print()
print("="*70)

# ============================================
# PLOT 1: TOP-K ACCURACY (6 subplot)
# ============================================

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle('Top-k Accuracy Comparison Across All Experiments', fontsize=16, fontweight='bold')

axes = axes.flatten()

for idx, exp in enumerate(experiments):
    ax = axes[idx]
    df = exp['data']
    
    # Prepara dati per il plot
    models = df['model'].tolist()
    top1 = df['Top-1 accuracy'].tolist()
    top2 = df['Top-2 accuracy'].tolist()
    top3 = df['Top-3 accuracy'].tolist()
    
    x = np.arange(len(models))
    width = 0.25
    
    # Crea le barre
    bars1 = ax.bar(x - width, top1, width, label='Top-1', color='#1f77b4', alpha=0.8)
    bars2 = ax.bar(x, top2, width, label='Top-2', color='#ff7f0e', alpha=0.8)
    bars3 = ax.bar(x + width, top3, width, label='Top-3', color='#2ca02c', alpha=0.8)
    
    # Etichette
    ax.set_xlabel('Model', fontweight='bold')
    ax.set_ylabel('Accuracy', fontweight='bold')
    ax.set_title(f'{exp["dataset"]} - {exp["config"]}', fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.legend(loc='lower right')
    ax.grid(axis='y', alpha=0.3)
    ax.set_ylim([0, 1])
    
    # Aggiungi valori sopra le barre
    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.3f}',
                   ha='center', va='bottom', fontsize=8)

plt.tight_layout()
output_path_topk = os.path.join(OUTPUT_IMG_DIR, 'topk_accuracy_all_experiments.png')
plt.savefig(output_path_topk, dpi=300, bbox_inches='tight')
print(f"✓ Saved: {output_path_topk}")
plt.close()

# ============================================
# PLOT 2: NLL (6 subplot)
# ============================================

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle('Negative Log-Likelihood (NLL) Comparison Across All Experiments', fontsize=16, fontweight='bold')

axes = axes.flatten()

for idx, exp in enumerate(experiments):
    ax = axes[idx]
    df = exp['data']
    
    # Filtra solo i modelli con NLL disponibile (non NaN)
    df_nll = df[df['NLL'].notna()].copy()
    
    if len(df_nll) == 0:
        ax.text(0.5, 0.5, 'No NLL data available', 
                ha='center', va='center', transform=ax.transAxes, fontsize=12)
        ax.set_title(f'{exp["dataset"]} - {exp["config"]}', fontweight='bold')
        continue
    
    models = df_nll['model'].tolist()
    nll_values = df_nll['NLL'].tolist()
    
    x = np.arange(len(models))
    
    # Crea le barre colorate
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    bars = ax.bar(x, nll_values, color=colors[:len(models)], alpha=0.8, edgecolor='black')
    
    # Etichette
    ax.set_xlabel('Model', fontweight='bold')
    ax.set_ylabel('NLL (lower is better)', fontweight='bold')
    ax.set_title(f'{exp["dataset"]} - {exp["config"]}', fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.grid(axis='y', alpha=0.3)
    
    # Aggiungi valori sopra le barre
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{height:.3f}',
               ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    # Evidenzia il migliore (NLL più basso)
    best_idx = np.argmin(nll_values)
    bars[best_idx].set_edgecolor('gold')
    bars[best_idx].set_linewidth(3)

plt.tight_layout()
output_path_nll = os.path.join(OUTPUT_IMG_DIR, 'nll_all_experiments.png')
plt.savefig(output_path_nll, dpi=300, bbox_inches='tight')
print(f"✓ Saved: {output_path_nll}")
plt.close()

# ============================================
# TABELLA RIEPILOGATIVA
# ============================================

print()
print("="*70)
print("SUMMARY TABLE: Best Models per Metric")
print("="*70)
print()

summary_data = []
for exp in experiments:
    df = exp['data']
    exp_name = f"{exp['dataset'][:3]} - {exp['config']}"
    
    # Top-1 best
    best_top1_idx = df['Top-1 accuracy'].idxmax()
    best_top1_model = df.loc[best_top1_idx, 'model']
    best_top1_val = df.loc[best_top1_idx, 'Top-1 accuracy']
    
    # NLL best (se disponibile)
    df_nll = df[df['NLL'].notna()]
    if len(df_nll) > 0:
        best_nll_idx = df_nll['NLL'].idxmin()
        best_nll_model = df_nll.loc[best_nll_idx, 'model']
        best_nll_val = df_nll.loc[best_nll_idx, 'NLL']
    else:
        best_nll_model = 'N/A'
        best_nll_val = np.nan
    
    summary_data.append({
        'Experiment': exp_name,
        'Best Top-1': f'{best_top1_model} ({best_top1_val:.3f})',
        'Best NLL': f'{best_nll_model} ({best_nll_val:.3f})' if not np.isnan(best_nll_val) else 'N/A'
    })

summary_df = pd.DataFrame(summary_data)
print(summary_df.to_string(index=False))
print()

# Salva tabella
summary_path = os.path.join(OUTPUT_IMG_DIR, 'summary_best_models.csv')
summary_df.to_csv(summary_path, index=False)
print(f"✓ Saved: {summary_path}")

print()
print("="*70)
print(f"✓ All plots saved in: {OUTPUT_IMG_DIR}/")
print("="*70)
