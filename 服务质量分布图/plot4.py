import pandas as pd
from matplotlib import gridspec
import pandas as pd
import matplotlib.pyplot as plt
plt.rcParams['font.family'] = 'Times New Roman'
dataset=['../TV_Intermediate/6测试集.csv','../Tree_Intermediate/6测试集.csv','../pet_topics/用户期望得分获取/5测试集.csv','../Transport_Intermediate/6测试集.csv']
colorList=[
    ['#ec5001', '#FFDAB9'],  # 橙色系
    ['purple', '#E6E6FA'],  # 紫色系
    ['b', 'skyblue'],  # 蓝色系
    ['green', '#ADFF2F']   # 绿色系
]
label=['a','b','c','d']
# 创建画布和子图
# fig, axs = plt.subplots(1, 2, figsize=(10, 3))
fig, axs = plt.subplots(4, 2, figsize=(10, 15))
# 设置两个图所占比例。8：2
gs = gridspec.GridSpec(4, 2, width_ratios=[8, 2],height_ratios=[1,1,1,1],wspace=0,hspace=0.41)

for i in range(len(dataset)):
    data = pd.read_csv(dataset[i])
    if i==0:
        s=10
    elif i==1:
        s=5
    else:
        s=3
    # 绘制散点图走势图。color='r'可以换成红点
    axs[i,0] = plt.subplot(gs[i,0],sharey=plt.subplot(gs[i, 0]))
    axs[i,0].scatter(data.index, data['期望实际差'], color=colorList[i][0], marker='o', s=3)
    # axs[0].set_title('用户评分差走势散点图')
    axs[i,0].set_xlabel('sample index',fontsize=19)
    axs[i,0].set_ylabel('service quality value',fontsize=20)
    axs[i,0].grid(True)

    # 绘制分布图
    axs[i,1] = plt.subplot(gs[i,1],sharey=plt.subplot(gs[i, 1]))
    axs[i,1].hist(data['期望实际差'], bins=20, color=colorList[i][1], edgecolor='black',orientation='horizontal')
    axs[i,1].grid(True)
    # 隐藏y轴
    axs[i,1].set_yticks([])
    # 设置 x 轴坐标值显示在上方内侧
    # axs[i,1].xaxis.set_ticks_position('top')

    axs[i,0].text(0.55, -0.31, f"({label[i]})", transform=axs[i,0].transAxes, ha='center', va='center',fontsize=21)


# 调整子图间距
plt.tight_layout()

# 显示图形
plt.savefig("plot4.jpg")
plt.show()
