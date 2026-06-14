#第一列的是种子词，第二列的是主题词。需要知道每个主题（包含多个词）在不同维度种子词间的PMI总和
# 比如说0："['call', 'hire', 'customer', 'schedule', 'service', 'tree', 'job', 'trim', 'cut', 'appointment']"
# 中所有词在SERUQIAL维度Tangibles = ["equipment", "truck", "mower", "motor", "rake", "staff", "worker", "arborist", "landscaper",
#                    "serviceman", "appearance", "neatness", "ratingstated", "star", "yelp", "review"]
#上的PMI总分。
import pandas as pd

#做法：把Tangibles.txt放到一个二维列表中。找出第二列为['call', 'hire', 'customer', 'schedule', 'service', 'tree', 'job', 'trim', 'cut', 'appointment']的词语对应的PMI值（第三列）
#把值相加后除以Tangibles的种子词的长度

weidu_names_list=['Tangibles','Reliability','Responsiveness','Assurance','Empathy']

topic1=['cab', 'taxi', 'uber', 'customer', 'call', 'service', 'cancel', 'pickup', 'arrive', 'dispatch']
topic2=['airport', 'concourse', 'tsa', 'baggage', 'flight', 'travel', 'restaurant', 'shuttle', 'area', 'rental']
topic3=['airline', 'flight', 'airport', 'plane', 'fly', 'ticket', 'airways', 'cancel', 'gate', 'travel']
topic4=['parking', 'shuttle', 'park', 'airport', 'reservation', 'trip', 'travel', 'hotel', 'pickup', 'flight']
topic5=['customer', 'service', 'call', 'reservation', 'bus', 'limo', 'shuttle', 'pickup', 'refund', 'vehicle']
topic6=['limo', 'limousine', 'bus', 'service', 'hotel', 'wedding', 'customer', 'transportation', 'vehicle', 'drive']
topic7=['swamp', 'streetcar', 'orleans', 'plantation', 'gator', 'alligator', 'tour', 'trip', 'ferry', 'trolley']
topic8=['winery', 'wine', 'vineyard', 'visit', 'tasting', 'tour', 'trip', 'vine', 'barbara', 'limo']
topic9=['bus', 'megabus', 'greyhound', 'passenger', 'ticket', 'service', 'ride', 'travel', 'drive', 'train']
topic10=['amtrak', 'subway', 'train', 'transportation', 'rail', 'transit', 'bus', 'station', 'traffic', 'philadelphia']
topic11=['move', 'mover', 'freight', 'truck', 'crew', 'suburban', 'service', 'customer', 'deliver', 'hire']
topic12=['indy', 'airport', 'indianapolis', 'concourse', 'indiana', 'indygo', 'downtown', 'tsa', 'flight', 'restaurant']
topics=[topic1,topic2,topic3,topic4,topic5,topic6,topic7,topic8,topic9,topic10,topic11,topic12]
topic_names = [ 'topic1', 'topic2', 'topic3', 'topic4', 'topic5', 'topic6', 'topic7', 'topic8','topic9','topic10', 'topic11','topic12']


table=[]

#第一层循环
for weidu_index in range(len(weidu_names_list)):
    column = []
    # print("当前是文件：",weidu_names_list[weidu_index])
    # 打开文件。weidu_list[weidu_index]取出的不是变量名，而是变量对应的列表值
    file_path = f"{weidu_names_list[weidu_index]}.txt"
    with open(file_path, 'r') as file:
        lines = file.readlines()
    # 创建二维列表
    data_list = []
    for line in lines:
        line = line.strip().split()
        data_list.append([line[0], line[1], float(line[2])])
    # 打印结果
    # print(data_list[1:10])

    #第二次循环
    # topics是二维列表。topic_index初始是0
    for topic_index in range(len(topics)):
        weidu_sum_PMI = 0
        # print("当前是主题：",topic_names[topic_index])
        count=0
        for i in data_list:
            if i[1] in topics[topic_index]:
                # print(i[2])
                weidu_sum_PMI+=i[2]
                count+=1
        # print("count:",count)
        # print("除数：",len(weidu_list[weidu_index])*len(topics[topic_index]))
        # print("当前主题对应的维度的PMI总和是:",weidu_sum_PMI)
        # print("维度种子词长度是：",len(weidu_list[weidu_index]),"主题词长度是：",len(topics[topic_index]))
        #一般来说，PMI值个数是len(weidu_list[weidu_index])*len(topics[topic_index])。但有些搭配没有PMI，所以实际的count会小一些
        # weidu_PMI=weidu_sum_PMI/float(len(weidu_list[weidu_index])*len(topics[topic_index]))
        if count==0:
            # 这表示维度和主题相互独立
            print("count是0",topics[topic_index])
            count=1
        weidu_PMI=weidu_sum_PMI/float(count)
        weidu_PMI = f"{weidu_PMI:.3f}"
        column.append(weidu_PMI)
        # print("平均PMI是：",weidu_PMI)
    table.append(column)
df = pd.DataFrame(table).T
df.columns = ['Tangibles','Reliability','Responsiveness','Assurance','Empathy']
# 配置显示设置，确保所有行和列都能显示
pd.set_option('display.max_rows', None)  # 不省略行
pd.set_option('display.max_columns', None)  # 不省略列
pd.set_option('display.width', None)  # 自动调整宽度
pd.set_option('display.max_colwidth', None)  # 不省略列内容

print(df)

