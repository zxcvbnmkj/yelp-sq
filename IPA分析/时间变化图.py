#2015年及以前-2022年

import pandas as pd
import matplotlib.pyplot as plt

# 读取数据
# df = pd.read_csv(r"C:\Users\张丽\Desktop\yelp\TV_Intermediate\5最全评论文件.csv")
# df = pd.read_csv(r"C:\Users\张丽\Desktop\yelp\Tree_Intermediate\评价信息最全版本.csv")
# df = pd.read_csv(r"C:\Users\张丽\Desktop\yelp\pet_topics\用户期望得分获取\4最全评论文件.csv")
df = pd.read_csv(r"C:\Users\张丽\Desktop\yelp\Transport_Intermediate\5最全评论文件.csv")


# 将时间戳转换为年份。即舍去后面的东西
df['year'] = pd.to_datetime(df['time']).dt.year

# 打印df的每个维度的年份范围
# year_range= df.groupby('SQdim')['year'].agg(['min', 'max']).reset_index()
# print(year_range)


# 定义SQdim范围
SQdims = [1, 2, 3, 4, 5]

# 创建画布和子图
fig, ax = plt.subplots()

# 遍历每个SQdim
for SQdim in SQdims:
    # 按照SQdim和年份进行分组，并计算期望实际差的均值
    grouped = df[df['SQdim'] == SQdim].groupby('year')['期望实际差'].mean()

    # 将索引和值转换为NumPy数组
    x = grouped.index.to_numpy()
    y = grouped.values

    # 绘制折线图
    ax.plot(x, y, label=f'SQdim {SQdim}')

    # grouped['year']=grouped['year'].round(4)
    print(f"当前是维度{SQdim}",grouped)

# 设置图例
ax.legend()

# 显示图形
plt.show()

