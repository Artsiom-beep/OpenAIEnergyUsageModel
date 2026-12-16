import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from load import load_clean

df = load_clean()

print('\nBraki w df:')
print('NaN:', df.isna().sum().sum())
print((df.isna().mean() * 100).round(2))
print('duplikaty run_id:', df['run_id'].duplicated().sum())

runs_path = '../data/runs_with_standardized_energy.csv'
sinfo_path = '../data/node_sinfo.csv'
power_path = '../data/node_power_dist.csv'
meta_path = '../data/butter_e_metadata.csv'

df_runs = pd.read_csv(runs_path)
df_sinfo = pd.read_csv(sinfo_path, skipinitialspace=True)
df_power = pd.read_csv(power_path)
meta = pd.read_csv(meta_path)

print('\nPliki źródłowe:')
for name, d in [('runs', df_runs), ('node_sinfo', df_sinfo), ('node_power_dist', df_power), ('metadata', meta)]:
    print(name, d.shape, 'NaN:', d.isna().sum().sum())
print('GRES (null):', (df_sinfo['GRES'] == '(null)').sum())

print('\nPokrycie energią [%]:')
meta['ma_energie'] = meta['run_id'].isin(df['run_id'])
print('razem:', (meta['ma_energie'].mean() * 100).round(1))

print((meta.groupby('batch_size')['ma_energie'].mean() * 100).round(1))
print((meta.groupby('batch')['ma_energie'].mean() * 100).round(1))
print((meta.groupby('is_gpu')['ma_energie'].mean() * 100).round(1))
print((meta.groupby('dataset')['ma_energie'].mean() * 100).round(1).sort_values())

reszta = meta[(meta['dataset'] != '505_tecator') & (meta['batch'] != 'optimizer_energy_1_cpu')]
print('bez tecator i optimizer:', len(reszta), (reszta['ma_energie'].mean() * 100).round(1))

print('\nSiatka size x depth:')
ct = pd.crosstab(df['size'], df['depth'])
s = ct.stack()
print('puste:', (ct == 0).sum().sum(), '/', ct.size)
print(s[s == 0])
print('min (bez zer):', ct[ct > 0].min().min())
print('mediana:', s.median())
print('max:', ct.max().max())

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
