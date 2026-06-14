import pandas as pd
from semopy import Model
from semopy.examples import holzinger39
from semopy.examples import political_democracy
import semopy

data = pd.read_csv("行列转换.csv")
#建模语言用的是结构方程建模语言lavaan语言，它是一种基于R语言的开源结构方程建模语言
#定义测量模型写作：
# 潜在变量=~测量变量1+测量变量2+测量变量3+....
#结构模型中
#~表示单箭头，左侧的是因变量，只能有一个，右侧是自变量，可以是单个变量、或者表达式
#y（因变量）~x（自变量）表示有一个箭头从x指向y了
#y=y1+y2+y3表示y被3个箭头指着，箭头分别来自y1\y2\y3
print(data)
#~~表示双箭头
desc = '''
# 定义测量模型
x1+x2+x3+x4+x5 =~ y1


'''
# z =~ x1 + x2 + x3 +x4 +x5
#创建模型
mod = Model(desc)
#使模型适应数据
res_opt = mod.fit(data)
print(res_opt)

#相当于amos中的“分析”按钮
#std_est=True返回标准化结果，默认是False
# estimates = mod.inspect(std_est=True)
#打印分析结果。是非标准化的路径系数
#****在amos中，设置为1的测量路径系数，应当与代码中的一样。代码是默认字符串排序最前的路径系数做1.
#否则分析结果会不一样
# print(estimates)
#打印出的四列，即amos的text view中。estimates选项卡，中第一个表格。
#amos表格中的四列名字分别叫Estimate选项卡、SE、CR、Plabel(用0到3个*表示显著性水平)

#可视化
semopy.semplot(mod, '标准化y与x1-5.png',std_ests=True)

stats = semopy.calc_stats(mod)
print(stats.T)