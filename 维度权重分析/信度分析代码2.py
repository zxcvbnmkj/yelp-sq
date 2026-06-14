#信度分析是用来检测同一个维度之中，几个问项之间的一致性
import pandas as pd


df = pd.read_csv("【感知值】保证性467.csv")


def calculate_cronbach_alpha(data):
    N = data.shape[0]  # 问卷样本数。即行数
    K = data.shape[1]  # 问题（项）的数量

    # 计算每个问题的方差
    item_variances = data.var(ddof=1)

    # 计算问题之间的协方差总和
    cov_sum = 0
    for i in range(K):
        for j in range(i + 1, K):
            cov_ij = data.iloc[:, i].cov(data.iloc[:, j])
            cov_sum += cov_ij

    # 计算Cronbach's Alpha系数
    cronbach_alpha = (K / (K - 1)) * (1 - (item_variances.sum() / (item_variances.sum() + cov_sum)))

    return cronbach_alpha

# group=["x6","x3"]
# cronbach_alpha = calculate_cronbach_alpha(df[group])
cronbach_alpha = calculate_cronbach_alpha(df)
print("Cronbach's Alpha系数：", cronbach_alpha)
