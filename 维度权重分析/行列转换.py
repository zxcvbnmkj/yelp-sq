import pandas as pd
import numpy
# 创建示例DataFrame
# data=pd.read_csv(r"C:\Users\张丽\Desktop\yelp\oversampled_data.csv")

df=pd.read_csv(r"C:\Users\张丽\Desktop\yelp\【stars】oversampled_data.csv")





# 筛选出topics==1的行
x1 = df.query('topics == 1')
x2 = df.query('topics == 2')
x3 = df.query('topics == 3')
x4 = df.query('topics == 4')
x5 = df.query('topics == 5')

x1=numpy.array(x1["stars"].values)
x2=numpy.array(x2["stars"].values)
x3=numpy.array(x3["stars"].values)
x4=numpy.array(x4["stars"].values)
x5=numpy.array(x5["stars"].values)

result_df = pd.DataFrame(data={"x1":x1,
                               "x2":x2,
                               "x3": x3,
                               "x4": x4,
                               "x5": x5,
                               })

result_df.to_csv("【stars】行列转换.csv",index=False)

average_values = result_df.mean()
print(average_values['x1'])
print(average_values['x2'])
print(average_values['x3'])
print(average_values['x4'])
print(average_values['x5'])


"""
4.650027619432832
4.209614060659898
3.9668153644128727
4.457307923226054
2.9728672279096204



stars
4.596991290577989
3.5514647664291368
3.4853523357086305
4.08867775138559
1.4746634996041172

"""