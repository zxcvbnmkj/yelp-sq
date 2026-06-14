import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv(r"C:\Users\张丽\Desktop\yelp\评价信息最全版本.csv")


# 假设df是你的DataFrame，SQdim代表维度列，用户期望评分列名为'用户期望评分'，stars列名为'stars'
# 使用groupby函数按照维度列分组，并计算用户期望评分和stars列的均值
mean_values = df.groupby('SQdim')[['用户期望评分', 'stars']].mean()

print(mean_values)
#          用户期望评分     stars
# SQdim
# 1      3.946964  4.596991
# 2      3.344395  3.568831
# 3      3.513593  3.483228
# 4      3.622750  4.058036
# 5      2.527801  1.488000

# 计算重要性和绩效得分


# 绘制IPA图
plt.figure(figsize=(8, 6))
plt.scatter(mean_values['用户期望评分'], mean_values['stars'], color='blue')

# 添加标题和标签
plt.title('Importance-Performance Analysis (IPA)')
plt.xlabel('Importance')
plt.ylabel('Performance')

# 添加参考线
plt.axhline(y=0, color='gray', linestyle='--')
plt.axvline(x=0, color='gray', linestyle='--')

# 显示图形
plt.grid(True)
plt.show()
