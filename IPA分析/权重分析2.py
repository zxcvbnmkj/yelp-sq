import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv(r"C:\Users\张丽\Desktop\yelp\评价信息最全版本.csv")
mean_values = df.groupby('SQdim')[['用户期望评分', 'stars']].mean()

print(mean_values)

# 将每个数值除以5，实现归一化
normalized_values = mean_values / 5.0

# 打印归一化后的结果
print(normalized_values)


#0.789393
#0.668879
#0.702719
#0.724550
#0.505560