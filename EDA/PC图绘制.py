import pandas as pd
import matplotlib.pyplot as plt

# 读取CSV评论文档
df = pd.read_csv(r"C:\Users\张丽\Desktop\yelp\文本预处理\data\Tree_Service_processed.csv")

# 合并所有评论文本
all_comments = ' '.join(df['processed_text'])

# 分词
words = all_comments.split()

# 计算词频
word_freq = pd.Series(words).value_counts(normalize=True)

# 选择前50个高频词语
top_50_words = word_freq.head(60)

# 创建画布和坐标轴。设置图的宽高比
fig, ax1 = plt.subplots(figsize=(14, 6))

# 绘制柱形图
# color = 'tab:blue'

from matplotlib.colors import LinearSegmentedColormap

# 创建颜色渐变
colors = [
    (0.28, 0.28, 0.83),
    (0.3, 0.3, 0.84),
    (0.35, 0.35, 0.86),
    (0.4, 0.4, 0.88),
    (0.45, 0.45, 0.9),
    (0.5, 0.5, 0.92),
    (0.55, 0.55, 0.94),
    (0.6, 0.6, 0.96),
    (0.65, 0.65, 0.98),
    (0.7, 0.7, 1.0),
    (0.8, 0.8, 1.0),
(0.9, 0.9, 1.0)
]



cmap = LinearSegmentedColormap.from_list('my_cmap', colors, N=len(top_50_words))

# 绘制柱形图
bars = ax1.bar(top_50_words.index, top_50_words.values, color=[cmap(i) for i in range(len(top_50_words))])



# ax1=top_50_words.plot(kind='bar')
ax1.set_xlabel('Words', fontname='Times New Roman')
ax1.set_ylabel('Frequency', color="blue", fontname='Times New Roman', fontsize=14)  # 调整字体大小
ax1.tick_params(axis='y', labelcolor="blue")
#


# 旋转并倾斜X轴标签。这句代码一定要放在绘制曲线的前面，否则标签倾斜不会显示
plt.xticks(rotation=45, ha='right', fontname='Times New Roman', fontsize=12)  # 调整字体大小


# 创建第二个坐标轴
ax2 = ax1.twinx()

# 计算累积百分比
cumulative_percentage = top_50_words.cumsum() / top_50_words.sum() * 100  # 计算累积百分比
print(cumulative_percentage)

# 转换为NumPy数组
x_values = top_50_words.index.to_numpy()
y_values = cumulative_percentage.to_numpy()

# 绘制折线图
color = 'tab:orange'
ax2.plot(x_values, y_values, color=color, linewidth=3)  # 绘制累积百分比折线图
ax2.set_ylabel('Cumulative Percentage (%)', color="#fd7f11", fontname='Times New Roman', fontsize=14)  # 调整字体大小
ax2.tick_params(axis='y', labelcolor="orange")

# # 调整布局,否则x轴标签会超出图中
plt.tight_layout()
# plt.show()
# 显示图形
plt.savefig("Pareto_chart.jpg")
