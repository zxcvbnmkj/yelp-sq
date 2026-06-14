import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# 生成随机数据
np.random.seed(0)  # 设置随机种子以确保结果可重复
num_points = 3000  # 生成100个点
index_data = np.arange(num_points)
expected_actual_diff = np.random.randn(num_points)  # 生成随机期望实际差

# 创建DataFrame
data = pd.DataFrame({'期望实际差': expected_actual_diff}, index=index_data)

# 创建一个3D图形
fig = plt.figure(figsize=(10, 6))  # 调整图形大小
ax = fig.add_subplot(111, projection='3d')

# 绘制3D散点图
ax.scatter(data.index, data['期望实际差'], zs=0, zdir='z', color='b', marker='o', s=2)  # 调整点的大小

# 隐藏网格
ax.grid(False)

# 调整视角
ax.view_init(elev=30, azim=45)  # 调整仰角和方位角

# 调整宽高比
ax.set_box_aspect([1, 3, 0.5])  # 设置X、Y、Z轴的比例

# 隐藏所有轴的刻度
ax.set_xticks([])
ax.set_yticks([])
ax.set_zticks([])

# 显示图形
plt.show()