import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from factor_analyzer import FactorAnalyzer
from factor_analyzer.factor_analyzer import calculate_bartlett_sphericity



"""
(1)特征值。它是主成分分析的关键，用来决定最终维数。有几个特征值大于1，最终就是几维
ps，碎石图只是特征值的折线图而已
ps,最大的特征数目，不超过观测变量个数
(2)因子factor。也就是维数
(3)主成分矩阵（及其热力图中）中的行是观察变量、列是因子

（4）旋转后的方差贡献率，被作为维度层面SQ-->总SQ的权值
（5）旋转后的累积方差，需要达到60%或70%
"""
#1，输入数据中不能有，基础信息项，比如性别、年龄，也不要id。只保留x1到x9
df = pd.read_csv("行列转换.csv")

#2，打印缺失值情况
#print(df.isnull().sum())

#3，Bartlett's球状检验
chi_square_value, p_value = calculate_bartlett_sphericity(df)
print(f"卡方值：{chi_square_value},显著性水平：{ p_value}")

# 4，KMO检验，需要大于0.6
from factor_analyzer.factor_analyzer import calculate_kmo
kmo_all,kmo_model=calculate_kmo(df)
print(f"KMO检验结果为：{kmo_model}")

#5,创建因子分析器，并使其拟合df中的数据
#n_factors特征个数，rotation矩阵转换。
#df.T表示df的转置，len(df.T)表示df中拥有的列数，即观测变量个数，一共9个（x1到x9）
#所以分析结果中最大的【因子数，即维数】是9个。所以特征值一共有9个
Load_Matrix = FactorAnalyzer(rotation=None, n_factors=len(df.T), method='principal')
Load_Matrix.fit(df)

#6，获得特征值。观察其中有几个值大于1，则维数就为几
ev, v = Load_Matrix.get_eigenvalues()
#得到特征值。打印出来可发现ev和v是完全一样的，都是特征值列表。所以只要打印一个就行
print(ev, v)


#7，碎石图（其实只是“特征值”的折线图）
plt.scatter(range(1, df.shape[1] + 1), ev)
plt.plot(range(1, df.shape[1] + 1), ev)
plt.xlabel("Factors")
plt.ylabel("Eigenvalue")
plt.grid()  # 显示网格
# plt.savefig("碎石图.jpg")
plt.show()

#8，旋转前的因子分析相关结果，分别是特征值（6中已经展示了）、方差贡献率、累积方差、成分矩阵
#对应SPSS中的“总方差解释”表
f_contribution_var = Load_Matrix.get_factor_variance()
matrices_var = pd.DataFrame()
matrices_var["旋转前特征值"] = f_contribution_var[0]
matrices_var["旋转前方差贡献率"] = f_contribution_var[1]
matrices_var["旋转前方差累计贡献率"] = f_contribution_var[2]
print("旋转前的特征值、方差贡献、累积贡献")
print(matrices_var)#
print("旋转前的成分矩阵")
#只看前三个。后面的是其他维度的
print(Load_Matrix.loadings_)

#9，自动选择“特征值”大于1的，N为最终确定的维数
eigenvalues = 1#这个是阈值，大于几的视为特征值应该被选上
N = 0
for c in matrices_var["旋转前特征值"]:
    if c >= eigenvalues:
        N += 1
      # 特征值一般是从大到小排列的，所以一旦c小于阈值了，它后面的特征值也不可能会比它大，所以跳出循环
    else:
        s = matrices_var["旋转前方差累计贡献率"][N-1]
        print("\n选择了" + str(N) + "个因子累计贡献率为" + str(s)+"\n")
        break

#10，旋转后的因子分析结果：特征值、方差贡献率、累积方差、载荷矩阵
N=3
#method='principal'必须要加，否则结果和SPSS对不上。
# 旋转方式varimax 方差最大化
Load_Matrix_rotated = FactorAnalyzer(rotation='varimax', n_factors=N,method='principal')
Load_Matrix_rotated.fit(df)
f_contribution_var_rotated = Load_Matrix_rotated.get_factor_variance()
matrices_var_rotated = pd.DataFrame()
matrices_var_rotated["特征值"] = f_contribution_var_rotated[0]
matrices_var_rotated["方差贡献率"] = f_contribution_var_rotated[1]
matrices_var_rotated["方差累计贡献率"] = f_contribution_var_rotated[2]
#方差贡献率作为权重
print("旋转后的载荷矩阵的贡献率")
print(matrices_var_rotated)
print("旋转后的成分矩阵")
print(Load_Matrix_rotated.loadings_)
#
#11，把旋转后的成分矩阵化成热力图
Load_Matrix = Load_Matrix_rotated.loadings_
df = pd.DataFrame(np.abs(Load_Matrix), index=df.columns)
plt.figure(figsize=(14, 14))
print(df)
ax = sns.heatmap(df, annot=True, cmap="BuPu")
ax.yaxis.set_tick_params(labelsize=15)  # 设置y轴字体大小
plt.title("Factor Analysis", fontsize="xx-large")
plt.ylabel("variable", fontsize="xx-large")  # 设置y轴标签
plt.savefig("旋转后的成分矩阵.jpg")

#12，根据问卷问项（观测变量），给因子命名。若热力图第一列中颜色最深的是3、4、5行，则去看看那些行对应的问项是什么，通过概括它们给因子
