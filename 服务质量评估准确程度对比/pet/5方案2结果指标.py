"""
所有样本服务质量值的MAE值。和先按dim分割样本，求dim每一种取值下服务质量的MAE值，在求每一种dimMAE结果的均值。两种方法所得的值是不同的
"""
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np
import statistics

def normalize_metrics(metrics, min_values, max_values):
    # 正则化指标
    normalized_metrics = [(metric - min_value) / (max_value - min_value) for metric, min_value, max_value in zip(metrics, min_values, max_values)]
    return normalized_metrics


def compute_metrics(y_true, y_pred):
    # 将 y_true 和 y_pred 转换为 numpy 数组
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    # 计算 MAE, MSE, RMSE, MAPE, R2
    mae = mean_absolute_error(y_true, y_pred)
    # mape = np.mean(np.abs((y_true - y_pred) / np.abs(y_true))) * 100
    medae = np.median(np.abs(y_true - y_pred))

    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)


    print(mae, medae, mse, rmse)

    # 将三个指标正则化到0与1之间
    min_values = [0, 0, 0]  # 假设 MAE, RMSE, MAPE 的最小值都是 0
    max_values = [2, 2, 2]  # 假设 MAE, RMSE 的最大值是 1，MAPE 的最大值是 100
    metrics = [mae, rmse, medae]
    si = normalize_metrics(metrics, min_values, max_values)
    # print("si:",si)
    return mae, mse, rmse, medae,si



df=pd.read_csv(r"4方案2预测结果.csv")
df_true=pd.read_csv(r"./测试集/测试集.csv")

group=["维度标签","标签","SQdim"]
df_true=df_true[group]

# 使用 pd.concat 按列拼接
df = pd.concat([df, df_true], axis=1)

# 仅保留维度标签和SQdim值一致的行
df = df[df['SQdim'] == df['维度标签']]

df['sentiment_label'] = df['sentiment_label'].map({1: -2, 2:-1,3:0,4:1, 5: 2})

# y_pred_df有两列，分别是SQdim和期望实际差。共5行，第一列取值是1 2 3 4 5，第二列是期望实际差的列表值
y_pred_df = df.groupby('SQdim')['sentiment_label'].apply(list).reset_index()
# print(y_pred_df)
y_pred_list = y_pred_df['sentiment_label'].tolist()

y_ture_df = df.groupby('SQdim')['标签'].apply(list).reset_index()
# print(y_pred_df)
y_ture_list = y_ture_df['标签'].tolist()


mae_lsit=[]
mse_lsit=[]
rmse_lsit=[]
medae_lsit=[]
si_list=[]
for i in range(len(y_pred_list)):
    mae, mse, rmse, medae, si=compute_metrics(y_ture_list[i],y_pred_list[i])
    mae_lsit.append(mae)
    mse_lsit.append(mse)
    rmse_lsit.append(rmse)
    medae_lsit.append(medae)
    si_list.append(si)


mae_value = statistics.mean(mae_lsit)
medae_value = statistics.mean(medae_lsit)

mse_value = statistics.mean(mse_lsit)
rmse_value = statistics.mean(rmse_lsit)

si_value = np.mean(si_list)

# 保留小数点后三位
mae_value = f"{mae_value:.4f}"
medae_value = f"{medae_value:.4f}"
mse_value = f"{mse_value:.4f}"
rmse_value = f"{rmse_value:.4f}"
si_value = f"{si_value:.4f}"
print("各项数据的均值是",mae_value,medae_value,mse_value,rmse_value,si_value)
