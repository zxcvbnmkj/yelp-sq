import pandas as pd


# (1)过滤掉其他列，仅保留文档所属主题一列
# df=pd.read_csv("../pet_topics/document_info_42_12_kmeans.csv")
# df=df["Topic"]
# df.to_csv("../后期处理/1各文档多属主题(仅一列).csv",index=False)


# （2）统计各个主题下有多少条所属评论
# df=pd.read_csv("../pet_topics/document_info_42_12_kmeans.csv")
# topic_counts = df["Topic"].value_counts()
# print(topic_counts)

# Topic
# 0     5673
# 1     4679
# 2     3313
# 3     2368
# 4     2236
# 5     2115
# 6     1887
# 7     1721
# 8     1655
# 9     1295
# 10    1266
# 11     991


# （3）把各文档多属主题(仅一列).csv转换为各文档所属维度
# df=pd.read_csv("../后期处理/1各文档多属主题(仅一列).csv")
#
# # 定义替换规则。这种是不存在先后的。是同时替换的
# #如df=1\1\2\2。此函数替换后会变成2、2、1、1.如果是呀win+R操作，先把1换成2得到2222，再把2换成1，得到最终1111。这样是有问题的。
# # replacement_dict = {1:2,2:1}
#
# # 主题的索引从0开始，维度的索引从1开始（1、2、3、4、5）
# replacement_dict = {0:4,
#                     1:3,
#                     2:2,
#                     3:4,
#                     4:5,
#                     5:4,
#                     6:4,
#                     7:1,
#                     8:4,
#                     9:1,
#                     10:4,
#                     11:1,
#                     }
# # 替换操作
# df['Topic'] = df['Topic'].replace(replacement_dict)
#
# # 保存修改后的数据到新的CSV文件
# df.to_csv("../后期处理/2各文档所属维度.csv", index=False)


# （4）看看各个维度下面有多少条评论
df=pd.read_csv("../后期处理/2各文档所属维度.csv")
topic_counts = df["Topic"].value_counts()
print(topic_counts)

# Topic
# 4    14964
# 3     4679
# 1     4007
# 2     3313
# 5     2236