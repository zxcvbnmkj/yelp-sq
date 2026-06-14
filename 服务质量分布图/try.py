import matplotlib.pyplot as plt
import pandas as pd
from mpl_toolkits.mplot3d import Axes3D

# 假设 data 是一个 pandas DataFrame，包含 '期望实际差' 列
# 并且 data.index 是一个数值索引
data = pd.read_csv('../Tree_Intermediate/review_final.csv')
# 创建一个3D图形
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')

# 绘制3D散点图
ax.scatter(data.index, data['期望实际差'], zs=0, zdir='z', color='b', marker='o', s=5)

# 设置坐标轴标签
ax.set_xlabel('Index')
ax.set_ylabel('期望实际差')
ax.set_zlabel('Z')

# 显示图形
plt.show()