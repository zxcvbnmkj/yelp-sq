import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv(r"C:\Users\张丽\Desktop\yelp\评价信息最全版本.csv")

# 假设df是你的DataFrame，SQdim代表维度列，用户期望评分列名为'用户期望评分'，stars列名为'stars'
# 使用groupby函数按照维度列分组，并计算用户期望评分和stars列的均值
mean_values = df.groupby('SQdim')[['用户期望评分', 'stars']].mean()

# 假设你已经选取了10个店铺，并计算了它们的['用户期望评分', 'stars']均值，存储在一个DataFrame中，命名为shop_means
# 以下是一个示例DataFrame
# shop_means = df.groupby('business_id')[['用户期望评分', 'stars']].mean().iloc[50:65]
# shop_means.to_csv("shop_IPA.csv")
shop_means=pd.read_csv("shop_IPA.csv")
#                           用户期望评分     stars
# business_id
# 5oafueHOyD6U-fspdX2sAQ  4.513250  5.000000
# 5sVtr2zo4dmNq0x5jA-q6g  3.503906  3.583333
# 5tL2vQVcXSil1nfRyQaBAg  3.719860  3.750000
# 6-M89OKbBXBJQCG0IFojEg  3.866130  4.200000
# 68gkUO3uC78aDdrhJLtXvA  2.823437  2.714286
# 6FRogdRVl2dZSx9FWUcmXA  3.667729  4.200000
# 6V7WbRdo84IXyQ4WaHACbQ  3.808377  4.384615
# 6bBgUZctPV4DFJzsl8GzXQ  4.510326  5.000000
# 6pWzOyWLzGRnE_9y32lGsA  3.542567  3.800000
# 73pgxxxvUHrbEVI4Og-wMg  2.573464  2.444444
# 75QUbMuySFh_rP6laH3Yww  4.283167  4.636364
# 7AoLGZZM4ljcRxmnPeB-ZQ  3.303164  3.285714
# 7J9JmSKGI4-01LXGDu6enQ  3.427713  4.200000
# 7UXkPJZykP-EEsIfw8DH_Q  3.588577  3.900000
# 7WrjEE_-vYr1qo3RBE_5nw  3.915064  4.428571
print(shop_means)
plt.rcParams['font.family'] = 'Times New Roman'
# 绘制IPA图
plt.figure(figsize=(8, 6))

# 使用星号标注维度，仅显示dim1到dim5的标签
dimensions_labels = ['Tangibles', 'Reliability', 'Responsiveness', 'Assurance', 'Empathy']
for i, (dim, values) in enumerate(mean_values.iterrows()):
    #s表示直径大小
    plt.scatter(values['stars'], values['用户期望评分'], color='green', marker='*', s=130, label=dimensions_labels[i])

    #ha='left', va='bottom'名字和实际位置正好相反
    if i ==4:
        #标签会位于星号的右上
        plt.text(values['stars'], values['用户期望评分'], dimensions_labels[i], fontsize=15, ha='left', va='bottom')
    else:
        #位于左下
        plt.text(values['stars'], values['用户期望评分'], dimensions_labels[i], fontsize=15, ha='right', va='top')

# 添加参考线
plt.axhline(y=mean_values['用户期望评分'].mean(), color='red', linestyle='--', linewidth=1, label='Average Performance')
plt.axvline(x=mean_values['stars'].mean(), color='red', linestyle='--', linewidth=1, label='Average Importance')


for shop, values in shop_means.iterrows():
    plt.scatter(values['stars'], values['用户期望评分'], color='blue', marker='o', label=shop)
# 添加标题和标签
# plt.title('Importance-Performance Analysis (IPA)')
plt.xlabel('Performance',fontsize=15)
plt.ylabel('Importance',fontsize=15)

# 显示图例
# plt.legend()

plt.savefig("IPA.jpg")
