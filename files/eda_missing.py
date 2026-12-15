import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from load import load_clean

df = load_clean()

print(df.isna().sum())
print((df.isna().mean() * 100).round(2))
print(df['run_id'].duplicated().sum().round(2))

runs_path='../data/runs_with_standardized_energy.csv'
sinfo_path='../data/node_sinfo.csv'
power_path='../data/node_power_dist.csv'

dfRuns = pd.read_csv(runs_path)
dfSinfo = pd.read_csv(sinfo_path, skipinitialspace=True)
dfPower = pd.read_csv(power_path)

print(dfRuns.shape)
print(dfSinfo.shape)
print(dfPower.shape)

print(dfRuns.isna().sum().sum())
print(dfSinfo.isna().sum().sum())
print(dfPower.isna().sum().sum())

print((dfSinfo['GRES'] == '(null)').sum())

meta = pd.read_csv('../data/butter_e_metadata.csv')
print(meta.isna().sum().sum())
print(meta.shape)

meta['ma_energie'] = meta['run_id'].isin(df['run_id'])
print((meta['ma_energie'].mean() * 100).round(1))

print((meta.groupby('batch_size')['ma_energie'].mean() * 100).round(1))
print((meta.groupby('batch')['ma_energie'].mean() * 100).round(1))
print((meta.groupby('is_gpu')['ma_energie'].mean() * 100).round(1))
print((meta.groupby('dataset')['ma_energie'].mean() * 100).round(1).sort_values())

reszta = meta[(meta['dataset'] != '505_tecator') & (meta['batch'] != 'optimizer_energy_1_cpu')]
print(reszta.shape)

print((reszta['ma_energie'].mean() * 100).round(1))

print()

ct = pd.crosstab(df['size'], df['depth'])
s = ct.stack()
print(s[s == 0])

print((ct == 0).sum().sum())
print(ct[ct > 0].min().min())
print(s.median())
print((ct.max().max()))



udzial = (meta.groupby('dataset')['ma_energie'].mean() * 100).sort_values()
udzial.plot.barh(figsize=(8, 5), label='_nolegend_')
plt.title('Udział uruchomień z pomiarem energii według zbioru danych')
plt.xlabel('Udział [%]')
plt.ylabel('')
plt.axvline(57.0, color='red', linestyle='--', label='Średnia (57%)')
plt.legend(loc='lower right')
plt.tight_layout()
plt.savefig('../reports/figures/04_pokrycie_dataset.png')
plt.close()

plt.figure(figsize=(9, 7))
plt.imshow(ct, aspect='auto', cmap='viridis')
plt.colorbar(label='Liczba uruchomień')
plt.yticks(range(len(ct.index)), [f'2^{int(np.log2(v))}' for v in ct.index])
plt.xticks(range(len(ct.columns)), ct.columns)
plt.xlabel('Głębokość sieci (depth)')
plt.ylabel('Liczba parametrów (size)')
plt.title('Liczba uruchomień w siatce size × depth')
plt.tight_layout()
plt.savefig('../reports/figures/05_siatka_size_depth.png')
plt.close()









