import pandas as pd


# (1)过滤掉其他列，仅保留文档所属主题一列
# df=pd.read_csv("../Transport_Intermediate/document_info_42_12_kmeans.csv")
# # df=pd.read_csv("../TV_Intermediate/document_info_42_7_kmeans.csv")
# df1=df["Topic"]
# df1.to_csv("../TV_Intermediate/1-1各文档多属主题(仅一列).csv",index=False)
# # 统计各个主题下有多少条所属评论
# topic_counts = df["Topic"].value_counts()
# print(topic_counts)



# （2）把各文档多属主题(仅一列).csv转换为各文档所属维度
df=pd.read_csv("../Transport_Intermediate/1-1各文档多属主题(仅一列).csv")

# 定义替换规则。这种是不存在先后的。是同时替换的
#如df=1\1\2\2。此函数替换后会变成2、2、1、1.如果是呀win+R操作，先把1换成2得到2222，再把2换成1，得到最终1111。这样是有问题的。
# replacement_dict = {1:2,2:1}

# 主题的索引从0开始，维度的索引从1开始（1、2、3、4、5）
replacement_dict = {0:2,
                    1:1,
                    2:3,
                    3:3,
                    4:3,
                    5:5,
                    6:5,
                    7:1,
                    8:5,
                    9:4,
                    10:1,
                    11:3,
                    }
# 替换操作
df['Topic'] = df['Topic'].replace(replacement_dict)

# 保存修改后的数据到新的CSV文件
df.to_csv("../Transport_Intermediate/1-2各文档所属维度.csv", index=False)

# 看看各个维度下面有多少条评论
topic_counts = df["Topic"].value_counts()
print(topic_counts)
