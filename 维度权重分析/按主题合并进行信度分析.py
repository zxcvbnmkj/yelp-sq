import pandas as pd
import numpy
import pandas as pd
from imblearn.over_sampling import SMOTE
# 创建示例DataFrame
df=pd.read_csv(r"C:\Users\张丽\Desktop\yelp\评价信息最全版本.csv")

group=["stars","topics"]
df=df[group]


# df=df.query(('topics==2 or topics==7'))
df=df.query(('topics==3 or topics==5 or topics==6'))

#SMOTE过采样
# 统计每个标签的样本数量
counts = df['topics'].value_counts()

# 计算每个标签需要生成的合成样本数量
target_count = 293
oversampling_targets = {}
for label, count in counts.items():
    if count < target_count:
        oversampling_targets[label] = target_count
print(oversampling_targets)
#{2: 2526, 7: 2526}
# 使用 SMOTE 进行过采样
x = df.drop(columns=['topics'])
y = df['topics']
oversampler = SMOTE(sampling_strategy=oversampling_targets, random_state=0)
os_x, os_y = oversampler.fit_resample(x, y)

# 创建新的DataFrame存储过采样后的数据
df = pd.DataFrame(os_x, columns=x.columns)
df['topics'] = os_y

# 统计过采样后每个标签的样本数量
os_counts = df['topics'].value_counts()

print("过采样后各标签样本数量：")
print(os_counts)





# x2 = df.query('topics == 2')
# x7 = df.query('topics == 7')
#
# x2=numpy.array(x2["期望实际差"].values)
# x7=numpy.array(x7["期望实际差"].values)

# result_df = pd.DataFrame(data={
#                                "x2":x2,
#                                "x7": x7,
#                                })

x1 = df.query('topics == 3')
x2 = df.query('topics == 5')
x3 = df.query('topics == 6')

x1=numpy.array(x1["stars"].values)
x2=numpy.array(x2["stars"].values)
x3=numpy.array(x3["stars"].values)
result_df = pd.DataFrame(data={
                               "x3":x1,
                               "x5":x2,
                               "x6":x3,
                               })


result_df.to_csv("【感知值】保证性467.csv",index=False)

average_values = result_df.mean()

# print(average_values['x2'])
#
# print(average_values['x7'])

print(average_values['x3'])

print(average_values['x5'])
print(average_values['x6'])
"""
可靠性
0.19902314227420717
1.0864164289319451


保证性
0.6712529851474345
0.3823979835847499
-0.4689686821749786
"""