import pandas as pd
import matplotlib.pyplot as plt

# 读取数据
df = pd.read_csv(r"C:\Users\张丽\Desktop\yelp\评价信息最全版本.csv")

# 将时间戳转换为年份
df['year'] = pd.to_datetime(df['time']).dt.year

# 定义年份范围
years = [2008, 2016, 2017, 2018, 2019, 2020, 2021]

# 定义SQdim范围
SQdims = [1, 2, 3, 4, 5]

# 创建画布和子图
fig, ax = plt.subplots()

# 创建新列来表示年份所属的组
df['group'] = pd.cut(df['year'], bins=[2007, 2015, 2016, 2017, 2018, 2019, 2020, 2021], labels=['2008-2015', '2016', '2017', '2018', '2019', '2020', '2021'])

# 遍历每个SQdim
for SQdim in SQdims:
    # 按照SQdim和年份所属的组进行分组，并计算期望实际差的均值和样本数量
    grouped = df[df['SQdim'] == SQdim].groupby('group')['期望实际差']
    mean_values = grouped.mean()
    sample_counts = grouped.count()

    # 获取组名和对应的均值
    x = mean_values.index.to_numpy()
    y = mean_values.values

    # 绘制折线图
    ax.plot(x, y, label=f'SQdim {SQdim}')

    print(y)

    # 添加每个组的样本数量作为文本显示在图表上
    for i, count in enumerate(sample_counts):
        ax.text(x[i], y[i], f'n={count}', ha='center', va='bottom')
print(x)

# 设置图例
# ax.legend()

# 设置标题和坐标轴标签
ax.set_title('SQdim维度在不同年份的期望实际差均值')
ax.set_xlabel('年份')
ax.set_ylabel('期望实际差均值')

# 显示图形
plt.savefig("时间变化曲线.jpg")

# [0.70730486 0.72349903 0.7653914  0.61384371 0.65021358 0.64375668
#  0.53308486]
# [0.27617589 0.23730458 0.16020378 0.37350721 0.21797045 0.26436191
#  0.0085538 ]
# [-0.06257545  0.14390948 -0.04248826 -0.02987844 -0.07726561  0.0354999
#  -0.15964111]
# [0.67526971 0.58066261 0.43002581 0.58450964 0.21544434 0.23575123
#  0.32628947]
# [-1.24672028 -1.12848578 -1.2448815  -0.70730063 -0.89898329 -1.03428251
#  -1.08033851]
# ['2008-2015' '2016' '2017' '2018' '2019' '2020' '2021']