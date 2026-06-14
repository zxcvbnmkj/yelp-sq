import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv(r"C:\Users\张丽\Desktop\yelp\评价信息最全版本.csv")

# 假设df是你的DataFrame，SQdim代表维度列，用户期望评分列名为'用户期望评分'，stars列名为'stars'
# 使用groupby函数按照维度列分组，并计算用户期望评分和stars列的均值
mean_values = df.groupby('SQdim')[['用户期望评分', 'stars']].mean()

# 计算重要性和绩效得分

# 绘制IPA图
plt.figure(figsize=(8, 6))
plt.scatter(mean_values['用户期望评分'], mean_values['stars'], color='blue')

# 添加标题和标签
plt.title('Importance-Performance Analysis (IPA)')
plt.xlabel('Importance')
plt.ylabel('Performance')

# 添加参考线
plt.axhline(y=mean_values['stars'].mean(), color='gray', linestyle='--', label='Average Performance')
plt.axvline(x=mean_values['用户期望评分'].mean(), color='gray', linestyle='--', label='Average Importance')

# 添加分界线
plt.axhline(y=mean_values['stars'].mean(), color='red', linestyle='--')
plt.axvline(x=mean_values['用户期望评分'].mean(), color='red', linestyle='--')

# 显示图例
plt.legend()

# 显示图形
plt.grid(True)
plt.show()
