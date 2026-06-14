def calculate_mape(actual, forecast):
    # 获取样本个数
    n = len(actual)
    # 总误差
    total_error = 0
    for i in range(n):
        # 真实值和预测值的误差绝对值/真实值的绝对值
        error = abs(actual[i] - forecast[i]) / abs(actual[i])
        total_error += error
    # 误差均值
    mape = total_error / n
    return mape

# 示例数据
# 实际值
actual_values = [10, 20, 30, 40, 50]
# 预测值
forecast_values = [12, 18, 28, 36, 48]

mape = calculate_mape(actual_values, forecast_values)
print("MAPE: ", mape)