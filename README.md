# BUTTER-E: energia treningu sieci neuronowych

Projekt MED. Regresja log10(energii) treningu sieci MLP na podstawie zbioru NREL BUTTER-E.

## Dane
Pobierz z https://catalog.data.gov/dataset/butter-e-energy-consumption-data-for-the-butter-empirical-deep-learning-dataset
i umieść w folderze `data/`:
- `runs_with_standardized_energy.csv`
- `node_sinfo.csv`
- `node_power_dist.csv`
- `butter_e_metadata.csv`

## Uruchomienie
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
cd files
python eda_ranges.py
```
