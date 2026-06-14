# 选20个测试集
import pandas as pd

df=pd.read_csv(r"C:\Users\张丽\Desktop\yelp\Transport_Intermediate\6测试集.csv")

new_df = pd.DataFrame()

# 遍历每一个SQdim值
for sqdim in df['SQdim'].unique():
    # 对每个SQdim值进行过滤，抽取前60条数据
    temp_df = df[df['SQdim'] == sqdim].head(4)
    # 将抽取的数据拼接到新的DataFrame
    new_df = pd.concat([new_df, temp_df], ignore_index=False)

new_df.to_csv("测试集.csv",index=False)