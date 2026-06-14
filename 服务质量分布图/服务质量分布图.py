import pandas as pd

# 读取 review_final.csv 文件
data = pd.read_csv('../Tree_Intermediate/review_final.csv')

import pandas as pd
import matplotlib.pyplot as plt

# 创建画布和子图
fig, axs = plt.subplots(1, 2, figsize=(10, 8))

# 绘制散点图走势图。color='r'可以换成红点
axs[0].scatter(data.index, data['期望实际差'], color='b', marker='o', s=5)
# axs[0].set_title('用户评分差走势散点图')
axs[0].set_xlabel('Sample index')
axs[0].set_ylabel('difference between perception and expectation')
axs[0].grid(True)

# 绘制分布图
axs[1].hist(data['期望实际差'], bins=20, color='skyblue', edgecolor='black',orientation='horizontal')
axs[1].grid(True)


# 调整子图间距
plt.tight_layout()

# 显示图形
plt.show()
