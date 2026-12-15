import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from load import load_clean

df = load_clean()

print('\n=== Braki danych w tabeli końcowej ===')
print('Liczba braków (NaN):', df.isna().sum().sum())
print((df.isna().mean() * 100).round(2))
print('Duplikaty run_id:', df['run_id'].duplicated().sum())

runs_path = '../data/runs_with_standardized_energy.csv'
sinfo_path = '../data/node_sinfo.csv'
power_path = '../data/node_power_dist.csv'
meta_path = '../data/butter_e_metadata.csv'

df_runs = pd.read_csv(runs_path)
df_sinfo = pd.read_csv(sinfo_path, skipinitialspace=True)
df_power = pd.read_csv(power_path)
meta = pd.read_csv(meta_path)

print('\n=== Braki danych w plikach źródłowych ===')
for name, d in [('runs', df_runs), ('node_sinfo', df_sinfo), ('node_power_dist', df_power), ('metadata', meta)]:
    print(f'{name}: wymiary {d.shape}, NaN = {d.isna().sum().sum()}')
print('Ukryte braki: GRES = "(null)" (węzły bez GPU):', (df_sinfo['GRES'] == '(null)').sum())

print('\n=== Pokrycie: uruchomienia z pomiarem energii [%] ===')
meta['ma_energie'] = meta['run_id'].isin(df['run_id'])
print('Ogółem:', (meta['ma_energie'].mean() * 100).round(1))

print((meta.groupby('batch_size')['ma_energie'].mean() * 100).round(1))
print((meta.groupby('batch')['ma_energie'].mean() * 100).round(1))
print((meta.groupby('is_gpu')['ma_energie'].mean() * 100).round(1))
print((meta.groupby('dataset')['ma_energie'].mean() * 100).round(1).sort_values())

reszta = meta[(meta['dataset'] != '505_tecator') & (meta['batch'] != 'optimizer_energy_1_cpu')]
print('Bez 505_tecator i optimizer_energy_1_cpu: uruchomień', len(reszta),
      ', pokrycie', (reszta['ma_energie'].mean() * 100).round(1))

print('\n=== Kompletność siatki eksperymentu ===')
ct = pd.crosstab(df['size'], df['depth'])
s = ct.stack()
print('Puste kombinacje:', (ct == 0).sum().sum(), 'z', ct.size)
print(s[s == 0])
print('Najrzadsza niepusta kombinacja:', ct[ct > 0].min().min())
print('Mediana:', s.median())
print('Najczęstsza kombinacja:', ct.max().max())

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
