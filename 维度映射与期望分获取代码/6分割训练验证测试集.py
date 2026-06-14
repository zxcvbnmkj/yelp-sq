import pandas as pd
from sklearn.model_selection import train_test_split

# df=pd.read_csv("../Transport_Intermediate/5最全评论文件.csv")
df=pd.read_csv("../Tree_Intermediate/评价信息最全版本.csv")

# 预处理后评论数*0.1*0.2【即乘0.02】。对于Pet数据集是29200*0.1*0.2=584.
# 对于TV数据集：4406*0.1*0.2=88.12【四舍五入】
# min_samples=657
# Tree数据集
min_samples=144
test_df = df.groupby('SQdim').apply(lambda x: x.sample(n=min_samples, random_state=42))

# test_df.to_csv("../Transport_Intermediate/6测试集.csv",index=False)
test_df.to_csv("../Tree_Intermediate/6测试集.csv",index=False)

print(test_df['SQdim'].value_counts())
# SQdim
# 1    583
# 2    583
# 3    583
# 4    583
# 5    583
# Name: count, dtype: int64

# 重置test_df的索引，避免多层索引导致的删除错误
test_df_reset = test_df.reset_index(drop=True)

# 从原数据中去除测试集中的样本，剩下的为训练集
train_valid_df = df.drop(test_df_reset.index)

print(train_valid_df['SQdim'].value_counts())


# 按照8：1：1的比例分割测试集。我已经抽取了测试集。剩下在分割训练集、验证机时test_size应该写1/9，这是验证集大小1比测试集大小8。即1/9
# 按常理应该先分割训练集和验证+测试集，test_size写0.2。然后再分验证集、测试集test_size写0.5。这0.5就是验证集大小1比测试集大小1所得。即1/2
X_train, X_valid, y_train, y_valid = train_test_split(train_valid_df, train_valid_df["stars"], test_size=1/9,
                                                                        stratify=train_valid_df["stars"],
                                                                        random_state=42)

# X_train.to_csv("../Transport_Intermediate/6训练集.csv",index=False)
# X_valid.to_csv("../Transport_Intermediate/6验证集.csv",index=False)
X_train.to_csv("../Tree_Intermediate/6训练集.csv",index=False)
X_valid.to_csv("../Tree_Intermediate/6验证集.csv",index=False)
print("训练集、验证集、测试集大小分别是：")
print(len(X_train))
print(len(X_valid))
print(len(test_df_reset))