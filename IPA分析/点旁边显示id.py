import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv(r"C:\Users\张丽\Desktop\yelp\评价信息最全版本.csv")

# 假设df是你的DataFrame，SQdim代表维度列，用户期望评分列名为'用户期望评分'，stars列名为'stars'
# 使用groupby函数按照维度列分组，并计算用户期望评分和stars列的均值
mean_values = df.groupby('SQdim')[['用户期望评分', 'stars']].mean()

# 假设你已经选取了10个店铺，并计算了它们的['用户期望评分', 'stars']均值，存储在一个DataFrame中，命名为shop_means
# 以下是一个示例DataFrame
shop_means = df.groupby('business_id')[['用户期望评分', 'stars']].mean().iloc[5:15]
shop_means.index = [f'Shop{i}' for i in range(30, 40)]
print(shop_means)

# 绘制IPA图
plt.figure(figsize=(8, 6))

# 将店铺用圆点标注在图上，并显示店铺ID
for shop, values in shop_means.iterrows():
    plt.scatter(values['用户期望评分'], values['stars'], color='blue', marker='o', label=shop)
    plt.text(values['用户期望评分'], values['stars'], shop, fontsize=9, ha='right', va='bottom')

# 使用星号标注维度
for dim, values in mean_values.iterrows():
    plt.scatter(values['用户期望评分'], values['stars'], color='green', marker='*', s=100, label=f'Dim {dim}')
    plt.text(values['用户期望评分'], values['stars'], f'Dim {dim}', fontsize=9, ha='right', va='bottom')

# 添加参考线
plt.axhline(y=mean_values['stars'].mean(), color='red', linestyle='--', linewidth=1, label='Average Performance')
plt.axvline(x=mean_values['用户期望评分'].mean(), color='red', linestyle='--', linewidth=1, label='Average Importance')

# 添加标题和标签
plt.title('Importance-Performance Analysis (IPA)')
plt.xlabel('Importance')
plt.ylabel('Performance')

# 显示图例
# plt.legend()

plt.show()
