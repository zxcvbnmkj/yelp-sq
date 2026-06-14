import pandas as pd
import matplotlib.pyplot as plt

# 读取CSV评论文档
# df = pd.read_csv(r"C:\Users\张丽\Desktop\yelp\文本预处理\data\Tree_Service_processed.csv")
# df = pd.read_csv(r"C:\Users\张丽\Desktop\yelp\文本预处理\data\pet_sitting_processed.csv")
# df = pd.read_csv(r"C:\Users\张丽\Desktop\yelp\文本预处理\data\TV_processed.csv")
df = pd.read_csv(r"C:\Users\张丽\Desktop\yelp\文本预处理\data\Transport_processed.csv")


# 合并所有评论文本
all_comments = ' '.join(df['processed_text'])

# 分词
words = all_comments.split()

# 计算词频
word_freq = pd.Series(words).value_counts(normalize=True)

# 选择前50个高频词语
top_50_words = word_freq.head(100)

# 打印高频词。直接打印会有词语、词频
# print(top_50_words)
# 只打印出词语部分
print(top_50_words.index.tolist())

# # # 绘制词频分布图
# plt.rcParams['font.family'] = 'Times New Roman'
# plt.figure(figsize=(12, 6))
# ax = top_50_words.plot(kind='bar')
# ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right') # 将X轴上的字倾斜显示
# plt.xlabel('Words', fontname='Times New Roman')  # 设置X轴标签字体
# plt.ylabel('Percentage (%)', fontname='Times New Roman')  # 设置Y轴标签字体
# plt.title('Top 50 Word Frequency Distribution', fontname='Times New Roman')  # 设置标题字体
# plt.tight_layout() # 增加X轴下方的空间
# # plt.show()
# plt.savefig("词频图.jpg")
