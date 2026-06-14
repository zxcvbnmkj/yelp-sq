import pandas as pd

#计算店铺评分的加权平均使。
#data元组类型(32,32,32,32,32)
#SCORE_MAP元组类型 = (0,2.5,5,7.5,10).总和15
def Avg(data, scoreMap):
    totalScore = float(sum(d * s for d, s in zip(data, scoreMap)))
    # totalScore = float(sum(d for d in data))
    totalN = sum(data)
    return totalScore / totalN

#p是好评率，n是总评价数
def Wilson(p, n, maxScore):
    p = float(p)
    K = 1.96 # 95% confidence level
    #计算威尔逊区间的下限
    _K2_div_n = (K ** 2) / n
    pmin = (p + _K2_div_n / 2.0 - K*((p*(1-p)/n + _K2_div_n/n/4.0)**0.5)) / (1 + _K2_div_n)
    #pmin * maxScore等于最终的威尔逊评分
    return pmin * maxScore

def WilsonAvgP(n):
    totalP = 0.0
    totalN = 0
    p = 0.01
    while True:
        #totalP一直累加威尔逊评分
        totalP += Wilson(p, n, 1)
        #totalN则是计数，累加了几个威尔逊评分
        totalN += 1
        p += 0.01
        if p >= 1: break
    return totalP / totalN

def Bayesian(C, M, n, s):
    return (C*M + n*s) / (n + C)

if __name__ == '__main__':
    #样本修正值。当整个数据集都是少样本时，都只有十几个时，会使得置信区间很宽。
    #威尔逊评分一定会小于好评率。因为减了下区间。
    xiuzheng=50
    # 读取 shop_id2.csv 文件
    data = pd.read_csv('shop_id2.csv')
    # 创建空字典用于存储结果
    DATA = {}
    # 遍历每一行数据，提取 review_star_num 值并组成元组
    for index, row in data.iterrows():
        business_id = row['business_id']
        review_star_num = tuple(map(int, row['review_star_num'].split()))
        # 根据 business_id 构建字典
        DATA[business_id] = review_star_num

    #5分制
    SCORE_MAP = (1,2,3,4,5)
    #最高分
    # MAX_SCORE = 10
    MAX_SCORE = 5
    result = {} # key : avgScore, wilsonScore, wilsonRank
    #C是冷门店铺的填充样本量（每家店铺的最少样本量）
    # C = 64
    #取所有店铺的均值
    C = data['review_count'].mean()
    # print(C)
    #12.288770053475936
    #M 可以看作是期望评分。
    M = WilsonAvgP(C) * MAX_SCORE
    #k是店铺id，v是(2 1 0 0 20)
    for k,v in DATA.items():
        #店铺样本总数
        n = sum(v)+xiuzheng
        #avgScore / MAX_SCORE代表好评率
        #店铺平均分
        avgScore = Avg(v,SCORE_MAP)
        wilsonScore = Wilson(avgScore / MAX_SCORE, n, MAX_SCORE)
        wilsonRank = Bayesian(C, M, n, wilsonScore)
        #key是店铺编号，值则是元组(平均分，威尔逊评分，贝叶斯修正)
        result[k] = (avgScore, wilsonScore, wilsonRank)
    result_df = pd.DataFrame(result).T

    result_df.columns = ['平均分', '威尔逊评分', '贝叶斯修正']

    # result_df['business_id'] = result_df.index
    # result_df.to_csv("威尔逊等评分try2.csv", index=False)
    # 合并数据
    merged_data = pd.merge(data, result_df, left_on='business_id', right_index=True)
    merged_data.to_csv("merged_3.csv",index=False)