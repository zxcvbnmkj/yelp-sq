import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd

# 创建数据框
data = pd.DataFrame({
    '0': [0.020158, 0.035006, 0.020490, 0.762345, 0.668769],
    '1': [0.021795, 0.688023, 0.734116, 0.093939, 0.105977],
    '2': [0.986392, 0.052141, 0.037753, 0.099473, 0.113911]
}, index=['x1', 'x2', 'x3', 'x4', 'x5'])
#'Tangibles', 'Reliability', 'Responsiveness', 'Assurance', 'Empathy'
# 创建热力图
plt.figure(figsize=(10, 6))
sns.heatmap(data, annot=True, cmap='YlGnBu', fmt=".3f",annot_kws={'size': 15})
# plt.title('Correlation Heatmap')
# plt.xlabel('Columns')
# plt.ylabel('Rows')
plt.show()
