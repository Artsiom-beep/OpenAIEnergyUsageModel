import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from load import load_clean

os.makedirs('../reports/figures', exist_ok=True)

df = load_clean()

num_cols = df.select_dtypes('number').columns.drop(['experiment_id', 'slurm_job_id'])
stats = df[num_cols].describe().T
print('\nZmienne liczbowe:')
stats['cv'] = stats['std'] / stats['mean']
stats['max/min'] = stats['max'] / stats['min']
stats['skew'] = df[num_cols].skew()

print(stats.round(2).to_string())
print('\nZmienne kategoryczne:')
cat_cols = ['dataset', 'shape', 'is_gpu', 'gpu_type', 'batch', 'node']
rows = []
for col in cat_cols:
    vc = df[col].value_counts(normalize=True)
    rows.append({
        'zmienna': col,
        'poziomy': df[col].nunique(),
        'top': vc.idxmax(),
        'top_udz': vc.max(),
        'min': vc.idxmin(),
        'min_udz': vc.min(),
    })
cat_stats = pd.DataFrame(rows)
print(cat_stats.round(3).to_string())
print('\nSiatka size / depth:')

print('size:', sorted(df['size'].unique().tolist()))
print('depth:', sorted(df['depth'].unique().tolist()))
print(df['size'].value_counts().sort_index())
print('\nlog_energy w grupach:')

agg = ['count', 'min', 'median', 'max', 'std']
print(df.groupby('is_gpu')['log_energy'].agg(agg).round(2))
print(df.groupby('dataset')['log_energy'].agg(agg).sort_values('median').round(2))
print(df.groupby('shape')['log_energy'].agg(agg).sort_values('median').round(2))

bins = np.linspace(4.4, 7.4, 61)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].hist(df['energy'], bins=100)
ax[0].set_title('Energia')
ax[0].set_xlabel('Energia [J]')
ax[0].set_ylabel('Liczba uruchomień')
cpu = df.loc[~df['is_gpu'], 'log_energy']
gpu = df.loc[df['is_gpu'], 'log_energy']
ax[1].hist(cpu, bins=bins, alpha=0.6, label='CPU', weights=np.ones(len(cpu)) / len(cpu) * 100)
ax[1].hist(gpu, bins=bins, alpha=0.6, label='GPU', weights=np.ones(len(gpu)) / len(gpu) * 100)
ax[1].legend()
ax[1].set_title('log10(energii): CPU vs GPU')
ax[1].set_xlabel('log10(energia [J])')
ax[1].set_ylabel('Udział uruchomień [%]')
plt.tight_layout()
plt.savefig('../reports/figures/01_energy_hist.png')
plt.close()

df.boxplot(column='log_energy', by='dataset', rot=90, figsize=(10, 5))
plt.suptitle('')
plt.title('log10(energii) według zbioru danych')
plt.ylabel('log10(energia [J])')
plt.xlabel('')
plt.tight_layout()
plt.savefig('../reports/figures/02_box_dataset.png')
plt.close()

df.boxplot(column='log_energy', by='is_gpu', figsize=(5, 4))
plt.suptitle('')
plt.title('log10(energii): CPU vs GPU')
plt.ylabel('log10(energia [J])')
plt.xlabel('')
plt.xticks([1, 2], ['CPU', 'GPU'])
plt.tight_layout()
plt.savefig('../reports/figures/03_box_gpu.png')
plt.close()
