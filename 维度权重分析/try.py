import pandas as pd
from factor_analyzer import FactorAnalyzer
from sklearn.datasets import load_iris

# 加载示例数据集（这里以鸢尾花数据集为例）
iris = load_iris()
X = pd.DataFrame(iris.data, columns=iris.feature_names)

# 创建并拟合因子分析模型
fa = FactorAnalyzer(n_factors=3, rotation='varimax')  # 指定因子个数和旋转方法
fa.fit(X)

# 获取旋转后的因子载荷矩阵
factor_loadings = pd.DataFrame(fa.loadings_, index=X.columns)
print("因子载荷矩阵：")
print(factor_loadings)

# 估计因子得分
factor_scores = fa.transform(X)
factor_scores_df = pd.DataFrame(factor_scores, columns=[f"Factor_{i}" for i in range(1, 4)])
print("\n因子得分：")
print(factor_scores_df)
