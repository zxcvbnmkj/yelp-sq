import pandas as pd

df=pd.read_csv("../Tree_Intermediate/6测试集.csv")
# df=pd.read_csv("../Transport_Intermediate/6测试集.csv")
# df=pd.read_csv("../TV_Intermediate/6测试集.csv")
# df=pd.read_csv("../pet_topics/用户期望得分获取/5测试集.csv")

result = df.groupby('SQdim')['期望实际差'].mean().reset_index()

# 保留四位小数
result['期望实际差'] = result['期望实际差'].round(4)
# 输出结果
print(result)

"""
Tree Service
0      1  0.6620
1      2  0.1978
2      3  0.0435
3      4  0.5162
4      5 -0.9292

Transport
0      1  0.175353
1      2 -0.412799
2      3 -0.361759
3      4  0.020011
4      5  0.264628


TV
0      1 -0.414945
1      2 -0.656219
2      3 -0.987403
3      4 -0.588579
4      5 -0.761283

pet
0      1 -0.127763
1      2  0.928192
2      3  0.219083
3      4  0.099156
4      5  0.255780
"""