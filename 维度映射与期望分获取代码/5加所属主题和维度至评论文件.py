import pandas as pd

df=pd.read_csv("../Transport_Intermediate/4含期望和期望实际差的评论.csv")
df1=pd.read_csv("../Transport_Intermediate/1-1各文档多属主题(仅一列).csv")
df2=pd.read_csv("../Transport_Intermediate/1-2各文档所属维度.csv")
df1.columns = ['topics']
df2.columns = ['SQdim']
df = pd.concat([df, df1, df2], axis=1)

df.to_csv("../Transport_Intermediate/5最全评论文件.csv",index=False)