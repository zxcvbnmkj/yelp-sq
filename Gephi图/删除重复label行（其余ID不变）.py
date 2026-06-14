import pandas as pd

# 读取带-1.csv文件
df = pd.read_csv('带非关键词的节点.csv')

# 创建一个字典来跟踪已经出现的Label
seen_labels = {}

# 遍历数据框中的每一行
for index, row in df.iterrows():
    label = row['Label']
    # 如果Label已经在字典中，则删除该行
    if label in seen_labels:
        df.drop(index, inplace=True)
    else:
        # 将Label添加到字典中
        seen_labels[label] = True

# 将更新后的数据写回到带-1.csv文件中
df.to_csv('去掉重复行_带非关键词.csv', index=False)
