import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from load import load_clean

df = load_clean()

print('\n=== Korelacje zmiennych liczbowych z log10(energii) (Spearman) ===')
cols = ['log_energy', 'log_size', 'depth', 'idle_watts', 'node_mem_mb', 'run_time', 'power']
corr = df[cols].corr(method='spearman').round(2)
print(corr['log_energy'].sort_values(ascending=False))

plt.figure(figsize=(7, 6))
plt.imshow(corr, cmap='coolwarm', vmin=-1, vmax=1)
plt.colorbar(label='Korelacja Spearmana')
plt.xticks(range(len(cols)), cols, rotation=45, ha='right')
plt.yticks(range(len(cols)), cols)
for i in range(len(cols)):
    for j in range(len(cols)):
        plt.text(j, i, f'{corr.iloc[i, j]:.2f}', ha='center', va='center')
plt.title('Macierz korelacji (Spearman)')
plt.tight_layout()
plt.savefig('../reports/figures/06_macierz_korelacji.png')
plt.close()

print('\n=== Udział wariancji wyjaśniony przez zmienną (η²) ===')
eta = {}
for col in ['dataset', 'log_size', 'is_gpu', 'depth', 'shape']:
    eta[col] = df.groupby(col)['log_energy'].transform('mean').var() / df['log_energy'].var()
print(pd.Series(eta).sort_values(ascending=False).round(3))

med = df.groupby(['log_size', 'is_gpu'])['log_energy'].median().unstack()
med.plot(marker='o', figsize=(8, 5))
plt.legend(['CPU', 'GPU'])
plt.xticks(med.index)
plt.grid(alpha=0.3)
plt.xlabel('log2(liczba parametrów)')
plt.ylabel('Mediana log10(energia [J])')
plt.title('Energia a rozmiar sieci: CPU vs GPU')
plt.tight_layout()
plt.savefig('../reports/figures/07_CPU_VS_GPU.png')
plt.close()

print('\n=== Stosunek energii GPU / CPU według rozmiaru sieci ===')
ratio = 10 ** (med[True] - med[False])
print(ratio.round(2))
