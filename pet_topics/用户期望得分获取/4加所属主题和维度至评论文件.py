import pandas as pd

df=pd.read_csv("3含期望和期望实际差的评论.csv")
df1=pd.read_csv("../后期处理/1各文档多属主题(仅一列).csv")
df2=pd.read_csv("../后期处理/2各文档所属维度.csv")
df1.columns = ['topics']
df2.columns = ['SQdim']
df = pd.concat([df, df1, df2], axis=1)

df.to_csv("4最全评论文件.csv",index=False)