#第一列的是种子词，第二列的是主题词。需要知道每个主题（包含多个词）在不同维度种子词间的PMI总和
# 比如说0："['call', 'hire', 'customer', 'schedule', 'service', 'tree', 'job', 'trim', 'cut', 'appointment']"
# 中所有词在SERUQIAL维度Tangibles = ["equipment", "truck", "mower", "motor", "rake", "staff", "worker", "arborist", "landscaper",
#                    "serviceman", "appearance", "neatness", "ratingstated", "star", "yelp", "review"]
#上的PMI总分。

#做法：把Tangibles.txt放到一个二维列表中。找出第二列为['call', 'hire', 'customer', 'schedule', 'service', 'tree', 'job', 'trim', 'cut', 'appointment']的词语对应的PMI值（第三列）
#把值相加后除以Tangibles的种子词的长度
Tangibles = ["equipment", "truck", "mower", "motor", "rake", "staff", "worker", "arborist", "landscaper",
                   "serviceman", "appearance", "ratingstated", "star", "yelp", "review"]
Reliability = ["punctual", "emergency", "reliable", "quality", "history", "invoice", "bill",
                   "contract"]
Responsiveness = ["hire", "maintenance", "delivery", "inspection", "seeding", "fertilizer", "spraying",
                      "irrigation", "pruning", "lawn", "yard", "cutting", "removal", "pest",
                      "wasp", "ant", "moving", "furniture"]
Assurance = ["trust", "relax","service", "courteous", "warranty", "professional","dishonest", "disrespectful", "trespass"]
Empathy = ["appeal", "care", "anticipation", "word", "call", "refund", "complaint",
               "grateful", "recommendation", "miscommunication"]
weidu_list=[Tangibles,Reliability,Responsiveness,Assurance,Empathy]
weidu_names_list=['Tangibles','Reliability','Responsiveness','Assurance','Empathy']

topic1=['call', 'hire', 'customer', 'schedule', 'service', 'tree', 'job', 'trim', 'cut', 'appointment']
topic2=['tree', 'arborist', 'trim', 'firewood', 'prune', 'branch', 'oak', 'cut', 'job', 'removal']
topic3=['lawn', 'grass', 'yard', 'weed', 'backyard', 'sprinkler', 'service', 'landscape', 'customer', 'job']
topic4=['nursery', 'garden', 'plant', 'tree', 'flower', 'shop', 'variety', 'staff', 'area', 'grow']
topic5=['billing', 'service', 'customer', 'payment', 'contract', 'scam', 'refund', 'cancel', 'bill', 'complaint']
topic6=['treehouse', 'treehouses', 'party', 'tree', 'camp', 'birthday', 'adventure', 'trampoline', 'house', 'child']
topic7=['review', 'refund', 'ratingstated', 'yelp', 'company', 'miscommunication', 'dishonest', 'call', 'office', 'word']
topic8=['gutter', 'roof', 'call', 'lawnlandscaping', 'repair', 'clean', 'cleaning', 'trim', 'cleanly', 'job']
topic9=['mower', 'lawn', 'customer', 'warranty', 'repair', 'service', 'motor', 'briggs', 'deliver', 'purchase']
topics=[topic1,topic2,topic3,topic4,topic5,topic6,topic7,topic8,topic9]
topic_names = [ 'topic1', 'topic2', 'topic3', 'topic4', 'topic5', 'topic6', 'topic7', 'topic8','topic9']

#第一层循环
for weidu_index in range(len(weidu_list)):
    print("当前是文件：",weidu_names_list[weidu_index])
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
    for topic_index in range(len(topics)):
        weidu_sum_PMI = 0
        print("当前是主题：",topic_names[topic_index])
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
        weidu_PMI=weidu_sum_PMI/float(count)
        print("平均PMI是：",weidu_PMI)



"""
当前是文件： Tangibles
当前是主题： topic1
平均PMI是： 1.7146710976296815
当前是主题： topic2
平均PMI是： 2.123604508564443
当前是主题： topic3
平均PMI是： -0.07431057457400647
当前是主题： topic4
平均PMI是： 1.3516244011184446
当前是主题： topic5
平均PMI是： 0.30806983934843857
当前是主题： topic6
平均PMI是： 0.750188466718281
当前是主题： topic7
平均PMI是： 3.531973265793028
当前是主题： topic8
平均PMI是： 0.6361961817037313
当前是主题： topic9
平均PMI是： -0.5616058362795422
当前是文件： Reliability
当前是主题： topic1
平均PMI是： 1.5781278442406697
当前是主题： topic2
平均PMI是： -2.0624095739999793
当前是主题： topic3
平均PMI是： -2.1566093551493974
当前是主题： topic4
平均PMI是： 0.5511816826741434
当前是主题： topic5
平均PMI是： 0.28910745962380974
当前是主题： topic6
平均PMI是： 0.08919614318962354
当前是主题： topic7
平均PMI是： -0.12599623721691697
当前是主题： topic8
平均PMI是： 0.916197853800203
当前是主题： topic9
平均PMI是： 1.126790991726693
当前是文件： Responsiveness
当前是主题： topic1
平均PMI是： 7.170146302130336
当前是主题： topic2
平均PMI是： 0.5641986014807243
当前是主题： topic3
平均PMI是： 7.710888776621482
当前是主题： topic4
平均PMI是： 1.4441205543153794
当前是主题： topic5
平均PMI是： 7.985329746434319
当前是主题： topic6
平均PMI是： -0.7185332327654079
当前是主题： topic7
平均PMI是： 0.8361841414220117
当前是主题： topic8
平均PMI是： -0.39920722075620074
当前是主题： topic9
平均PMI是： -1.9443171842524147
当前是文件： Assurance
当前是主题： topic1
平均PMI是： 0.9803656715301885
当前是主题： topic2
平均PMI是： 1.8532320861144589
当前是主题： topic3
平均PMI是： 3.662957763995528
当前是主题： topic4
平均PMI是： 1.8390604885896722
当前是主题： topic5
平均PMI是： 1.0010069698271784
当前是主题： topic6
平均PMI是： 0.8598980888160462
当前是主题： topic7
平均PMI是： 4.37190837800241
当前是主题： topic8
平均PMI是： -1.1847803832742172
当前是主题： topic9
平均PMI是： 3.2444908373759307
当前是文件： Empathy
当前是主题： topic1
平均PMI是： 1.981894868721895
当前是主题： topic2
平均PMI是： -2.1372775496227963
当前是主题： topic3
平均PMI是： 3.2911679990063676
当前是主题： topic4
平均PMI是： 0.30119011354789504
当前是主题： topic5
平均PMI是： 3.3149591046991422
当前是主题： topic6
平均PMI是： -0.5904164329629674
当前是主题： topic7
平均PMI是： 0.6977160717785618
当前是主题： topic8
平均PMI是： -0.0942471352862506
当前是主题： topic9
平均PMI是： 3.3157995963356623
"""