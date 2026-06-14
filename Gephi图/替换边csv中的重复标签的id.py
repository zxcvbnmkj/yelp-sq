import pandas as pd

# # 读取节点数据
# df = pd.read_csv('带-1.csv')
#
# # 找出重复的标签并构造字典
# label_to_repeated_ids = {}
# for label, group in df.groupby('Label'):
#     ids = list(group['Id'])
#     if len(ids) > 1:  # 仅处理重复的标签
#         label_to_repeated_ids[ids[0]] = ids[1:]
# print(label_to_repeated_ids)
label_to_repeated_ids={7: [25], 10: [77, 82], 4: [12, 38, 52, 92], 18: [27], 3: [11], 2: [16, 28, 39, 89], 1: [30, 91], 56: [71], 84: [94], 0: [14, 36, 51, 95], 5: [15, 20, 43, 63], 17: [22, 87], 6: [32]}


edges = pd.read_csv('边.csv')
for key, values in label_to_repeated_ids.items():
    for value in values:
        edges['source'].replace(value, key, inplace=True)

# 替换target列中的值
for key, values in label_to_repeated_ids.items():
    for value in values:
        edges['target'].replace(value, key, inplace=True)





# 将更新后的连接信息写入边.csv文件
edges.to_csv('边_无重复标签.csv', index=False)
