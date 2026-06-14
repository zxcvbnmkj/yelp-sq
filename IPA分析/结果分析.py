import pandas as pd
import matplotlib.pyplot as plt

# 读取数据
df = pd.read_csv(r"C:\Users\张丽\Desktop\yelp\评价信息最全版本.csv")



# 按照SQdim列进行分组，并计算每个分组的期望实际差的均值
mean_expect_diff = df.groupby('SQdim')['期望实际差'].mean()

# 打印结果
print(mean_expect_diff)

# 1    0.650028
# 2    0.224436
# 3   -0.030365
# 4    0.435286
# 5   -1.039801


import numpy as np

# 给定权重
weights = [0.789393, 0.668879, 0.702719, 0.724550, 0.505560]

# 计算加权均值
weighted_mean = np.average(mean_expect_diff, weights=weights)

# 打印加权均值
print("加权均值:", weighted_mean)


print("不加权",np.average(mean_expect_diff))
