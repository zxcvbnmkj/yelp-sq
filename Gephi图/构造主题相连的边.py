import pandas as pd

# 读取节点数据
df = pd.read_csv('带-1.csv')

# 按Modularity Class值分组节点
grouped = df.groupby('Modularity Class')

# 创建空的边DataFrame
edges = pd.DataFrame(columns=['source', 'target', 'Modularity Class'])

# 遍历每个节点组
for name, group in grouped:
    # 对于节点组中的每个节点，创建相邻节点之间的连接
    source = group.iloc[:-1]['Id'].values
    target = group.iloc[1:]['Id'].values
    mod_class = group.iloc[:-1]['Modularity Class'].values
    new_edges = pd.DataFrame({'source': source, 'target': target, 'Modularity Class': mod_class})
    edges = pd.concat([edges, new_edges], ignore_index=True)

# 将连接信息写入边.csv文件
edges.to_csv('边.csv', index=False)
