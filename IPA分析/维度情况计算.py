import pandas as pd

df=pd.read_csv(r"C:\Users\张丽\Desktop\yelp\Tree_Intermediate\评价信息最全版本.csv")



import matplotlib.pyplot as plt

# 假设数据已加载到名为 df 的 DataFrame 中

# 使用 cut 函数将实际期望差分成不同的区间
bins = [-float("inf"), 0, 0.5, float("inf")]
labels = ['小于0', '0到0.5', '大于0.5']
df['差值区间'] = pd.cut(df['期望实际差'], bins=bins, labels=labels)

# 计算每个区间内的样本数
sample_counts = df.groupby(['SQdim', '差值区间']).size().unstack(fill_value=0)
print(sample_counts)
# 绘制分组柱形图
sample_counts.plot(kind='bar', stacked=True)
plt.xlabel('维度')
plt.ylabel('样本数')
plt.title('各维度实际期望差分布')
plt.legend(title='实际期望差区间')
plt.show()
"""
差值区间   小于0  0到0.5  大于0.5
SQdim                   
1      318    548   1660
2      558    199    783
3      829    273    955
4      112     47    289
5      550     19     56
"""