import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv(r"C:\Users\张丽\Desktop\yelp\评价信息最全版本.csv")
mean_values = df.groupby('SQdim')[['用户期望评分', 'stars']].mean()

print(mean_values)

# 导入MinMaxScaler
from sklearn.preprocessing import MinMaxScaler

# 初始化MinMaxScaler
scaler = MinMaxScaler()


normalized_values = mean_values / 5.0

# 将数据进行最小-最大归一化
normalized_values = scaler.fit_transform(mean_values)

# 将归一化后的数据转换为DataFrame
normalized_df = pd.DataFrame(normalized_values, columns=mean_values.columns, index=mean_values.index)

# 打印归一化后的结果
print(normalized_df)
