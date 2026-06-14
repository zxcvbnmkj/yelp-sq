import pandas as pd

df=pd.read_csv(r"C:\Users\张丽\Desktop\yelp\Transport_Intermediate\6训练集.csv")
group=["SQdim","stars","processed_text"]
df=df[group]

# 定义star列的转换函数
def transform_star(star_value):
    if star_value in [1, 2]:
        return -1
    elif star_value in [3, 4]:
        return 0
    elif star_value == 5:
        return 1


# 对 star 列进行转换
df['label'] = df['stars'].apply(transform_star)

# 创建一个新的DataFrame，用于存储每个SQdim对应的60条数据
new_df = pd.DataFrame()

# 遍历每一个SQdim值
for sqdim in df['SQdim'].unique():
    # 对每个SQdim值进行过滤，抽取前60条数据
    temp_df = df[df['SQdim'] == sqdim].head(100)


    # 将抽取的数据拼接到新的DataFrame
    new_df = pd.concat([new_df, temp_df], ignore_index=False)

new_df.to_csv("方案1训练集.csv",index=False)
print(new_df['label'].value_counts())
"""
label
-1    197
 1    175
 0    128
"""