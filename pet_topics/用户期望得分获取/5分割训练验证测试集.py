import pandas as pd
from sklearn.model_selection import train_test_split

df=pd.read_csv("4最全评论文件.csv")
# len=len(df)
# 29199
# print(len)

# min_samples=len*0.1*0.2
# # 583.98
# print(min_samples)

min_samples=584

test_df = df.groupby('SQdim').apply(lambda x: x.sample(n=min_samples, random_state=42))

test_df.to_csv("5测试集.csv",index=False)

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
# SQdim
# 4    13626
# 3     4195
# 1     3413
# 2     3045
# 5     2005
# Name: count, dtype: int64

# 按照8：1：1的比例分割测试集。我已经抽取了测试集。剩下在分割训练集、验证机时test_size应该写1/9，这是验证集大小1比测试集大小8。即1/9
# 按常理应该先分割训练集和验证+测试集，test_size写0.2。然后再分验证集、测试集test_size写0.5。这0.5就是验证集大小1比测试集大小1所得。即1/2
X_train, X_valid, y_train, y_valid = train_test_split(train_valid_df, train_valid_df["stars"], test_size=1/9,
                                                                        stratify=train_valid_df["stars"],
                                                                        random_state=42)

X_train.to_csv("5训练集.csv",index=False)
X_valid.to_csv("5验证集.csv",index=False)