import pandas as pd
from imblearn.over_sampling import SMOTE

# 读取数据
# df = pd.read_csv(r"C:\Users\张丽\Desktop\yelp\review_final3(add_dim2).csv")
df = pd.read_csv(r"C:\Users\张丽\Desktop\yelp\评价信息最全版本.csv")
# 选择需要使用的列
group = ["stars", "topics"]
df = df[group]

# 统计每个标签的样本数量
counts = df['topics'].value_counts()

# 计算每个标签需要生成的合成样本数量
target_count = 2526
oversampling_targets = {}
for label, count in counts.items():
    if count < target_count:
        oversampling_targets[label] = target_count

# 使用 SMOTE 进行过采样
x = df.drop(columns=['topics'])
y = df['topics']
oversampler = SMOTE(sampling_strategy=oversampling_targets, random_state=0)
os_x, os_y = oversampler.fit_resample(x, y)

# 创建新的DataFrame存储过采样后的数据
df_oversampled = pd.DataFrame(os_x, columns=x.columns)
df_oversampled['topics'] = os_y

# 统计过采样后每个标签的样本数量
os_counts = df_oversampled['topics'].value_counts()

print("过采样后各标签样本数量：")
print(os_counts)

# 将过采样后的数据存储到CSV文件
df_oversampled.to_csv(r"C:\Users\张丽\Desktop\yelp\【stars】oversampled_data.csv", index=False)

"""
2526
2057
1540
625
448

"""