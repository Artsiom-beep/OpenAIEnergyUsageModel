import pandas as pd
import numpy as np

def load_clean(runs_path='../data/runs_with_standardized_energy.csv',
               sinfo_path='../data/node_sinfo.csv',
               power_path='../data/node_power_dist.csv'):
    runs = load_runs(runs_path)
    nodes = load_nodes(sinfo_path, power_path)
    df = runs.merge(nodes, on='node', how='left', validate='many_to_one')

    # print(df.shape)
    # print(df.isna().sum())
    # print(df['node'].nunique())
    # print(pd.crosstab(df['is_gpu'], df['gpu_type']))

    df['log_size'] = np.log2(df['size']).astype(int)
    # print(df['log_size'].unique())

    return df



def load_runs(path):
    df = pd.read_csv(path)
    # print(df.head().to_string())
    const_columns = df.columns[df.nunique() == 1]
    df = df.drop(columns = const_columns)
    df = df.drop(columns = ['run_id.1', "filter_3_stdevs", "start_time_int", "start_offset"])
    df = df.drop(columns=['num_reps', 'std_energy', 'std_power',
                          'energy_overhead', 'runtime_overhead',
                          'non_overhead_energy', 'non_overhead_runtime'])
    # print(df.shape)

    df['start_time'] = pd.to_datetime(df['start_time'], format='ISO8601')
    df['update_time'] = pd.to_datetime(df['update_time'], format='ISO8601')
    df['is_gpu'] = df['is_gpu'].astype(bool)

    # print((df.energy > 0).all())

    df['log_energy'] = np.log10(df['energy'])
    # print(df.shape)
    # print(df.head().to_string())
    return df

def load_nodes(sinfo_path, power_path):
    dfs = pd.read_csv(sinfo_path, skipinitialspace=True)
    dfp = pd.read_csv(power_path)

    dfs.columns = dfs.columns.str.lower()
    dfs = dfs.rename(columns={'hostnames': 'node', 'memory': 'node_mem_mb', 'tmp_disk': 'node_disk_mb'})
    # print(f"{dfs['node'].duplicated().sum()} nodes are duplicated")

    # for col in ['cpus', 'node_mem_mb', 'node_disk_mb', 'gres']:
        # print(dfs[col].value_counts())
    const_columns = dfs.columns[dfs.nunique() == 1]
    dfs = dfs.drop(columns = const_columns)
    dfs['gpu_type'] = dfs['gres'].map({'(null)': 'none', 'gpu:v100:2': 'v100'})
    # print(pd.crosstab(dfs['gres'], dfs['gpu_type']))
    dfs = dfs.drop(columns=['gres'])
    # print(pd.crosstab(dfs['node_mem_mb'], dfs['node_disk_mb']))

    # print(dfp[['min', 'p1', 'p50', 'p99', 'max']].describe().round(0))
    # print("/")
    # print(dfp[['min', 'p1', 'p50', 'p99', 'max']].corr().round(2))
    dfp = dfp[['node', 'p1']].rename(columns={'p1': 'idle_watts'})
    nodes = dfs.merge(dfp, on='node', how='inner')

    # print(nodes.shape)
    # print(nodes.isna().sum().sum())
    # print(nodes.groupby('gpu_type')['idle_watts'].median())

    return nodes


if __name__ == '__main__':
    df = load_clean()