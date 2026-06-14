import pandas as pd
import matplotlib.pyplot as plt

# 读取数据
df = pd.read_csv(r"C:\Users\张丽\Desktop\yelp\TV_Intermediate\6测试集.csv")
# df = pd.read_csv(r"C:\Users\张丽\Desktop\yelp\Tree_Intermediate\6测试集.csv")
# df = pd.read_csv(r"C:\Users\张丽\Desktop\yelp\pet_topics\用户期望得分获取\5测试集.csv")
# df = pd.read_csv(r"C:\Users\张丽\Desktop\yelp\Transport_Intermediate\6测试集.csv")

# 使用 cut 函数将实际期望差分成不同的区间
bins = [-float("inf"), -0.5, 0.5, float("inf")]
labels = ['Dissatisfied', 'Neutral ', 'Very Satisfied']
# 将连续变量划分为离散的区间。df['差值区间']是[['Dissatisfied', 'Neutral ', 'Very Satisfied','Neutral ', 'Very Satisfied'。。。。。。]
df['差值区间'] = pd.cut(df['期望实际差'], bins=bins, labels=labels)

# 计算每个区间内的样本数
sample_counts = df.groupby(['SQdim', '差值区间']).size().unstack(fill_value=0)
print(sample_counts)
# 更改配色方案
colors = ['#dd6ab0', '#7c8ebe', '#4fbb98']

# 绘制分组柱形图
fig, ax = plt.subplots(figsize=(10, 6))  # 设置图形大小
bar_width = 0.245
x = range(len(sample_counts.index))
for i, (colname, col) in enumerate(sample_counts.items()):  # 使用items()替换iteritems()
    bars=ax.bar([x_val + i * bar_width for x_val in x], col, width=bar_width, label=colname, color=colors[i], edgecolor='black')  # 添加黑色边框线条
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, height, f'{int(height)}', ha='center', va='bottom', fontsize=14)

plt.legend(fontsize=12)
plt.xlabel('SERVQUAL Dimension', fontsize=12)  # 设置x轴标签
plt.ylabel('Sample Number', fontsize=12)  # 设置y轴标签

plt.xticks(ticks=[x_val + bar_width for x_val in x], labels=['Tangibles', 'Reliability', 'Responsiveness', 'Assurance', 'Empathy'], rotation=0,fontsize=12)

plt.tight_layout()  # 调整布局使标签不重叠

# plt.savefig("./测试集分组柱形图/tv测试集.jpg")
# plt.savefig("./测试集分组柱形图/tree测试集.jpg")
# plt.savefig("./测试集分组柱形图/pet测试集.jpg")
# plt.savefig("./测试集分组柱形图/transport测试集.jpg")
plt.show()



"""
TV
差值区间   Dissatisfied  Somewhat Satisfied  Very Satisfied
SQdim                                                  
1                47        19              22
2                56        17              15
3                66        21               1
4                50        23              15
5                60        15              13

Tree
差值区间   Dissatisfied  Neutral   Very Satisfied
SQdim                                        
1                11        30             103
2                45        25              74
3                48        32              64
4                25        19             100
5                99        27              18



pet
差值区间   Dissatisfied  Neutral   Very Satisfied
SQdim                                        
1               215       103             266
2                27        69             488
3               150       105             329
4               172       108             304
5               147        76             361




Trans
1               147       212             298
2               361       113             183
3               339       113             205
4               184       267             206
5               159       128             370
"""