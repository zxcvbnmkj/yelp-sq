# def Avg(data,scoreMap):
#     totalScore = float(sum(map(lambda t:t[0]*t[1], map(None,data,scoreMap))))
#     totalN = sum(data)
#     return totalScore / totalN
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
    #A到H表示产品名称。数字则表示不同星级评价的个数
    DATA = {
        "A" : (32,32,32,32,32),
        "B" : (50,25,10,25,50),
        "C" : (320,320,320,320,320),
        "D" : (500,250,100,250,500),
        "E" : (0,0,1,0,0),
        "F" : (10,0,5,0,10),
        "G" : (10,10,10,10,10),
        "H" : (100,50,20,50,100),
        }
    #表示每个星级代表的分数。十分制则如下:
    # SCORE_MAP = (0,2.5,5,7.5,10)
    #5分制
    SCORE_MAP = (1,2,3,4,5)
    #最高分
    # MAX_SCORE = 10
    MAX_SCORE = 5
    result = {} # key : avgScore, wilsonScore, wilsonRank
    C = 64
    #M表示所有店铺的总平均分。贝叶斯修正时才用到
    M = WilsonAvgP(C) * MAX_SCORE
    for k,v in DATA.items():
        #样本总数
        n = sum(v)
        #avgScore / MAX_SCORE代表好评率
        #店铺平均分
        avgScore = Avg(v,SCORE_MAP)
        wilsonScore = Wilson(avgScore / MAX_SCORE, n, MAX_SCORE)
        wilsonRank = Bayesian(C, M, n, wilsonScore)
        result[k] = (avgScore, wilsonScore, wilsonRank)#k是key名，循环中依次是A、B、C、D...。值则是元组(平均分，威尔逊评分，贝叶斯修正)
    #{'A': (3.0, 2.613017023723404, 2.4431324444851437), 'B': (3.0, 2.613017023723404, 2.4431324444851437), 'C': (3.0, 2.8789152271140694, 2.8458192951631243), 'D': (3.0, 2.8789152271140694, 2.8458192951631243), 'E': (3.0, 0.38558509479406966, 1.9933004440572548), 'F': (3.0, 2.0369563892563667, 2.023627567419513), 'G': (3.0, 2.3090594551379686, 2.1458940046125083), 'H': (3.0, 2.7272153411000364, 2.6090829503149457)}
    print(result)

    # for k in sorted(result.keys()):
    #     v = result[k]
    #     print(k,":","%.2f" % v[0]," ","%.2f" % v[1]," ","%.2f" % v[2])
    # 将result转换为DataFrame

    #不加.T则是[3 rows x 8 columns]。字典转换为df默认key作为列，因为一般值都是很长的list
    #          A         B         C  ...         F         G         H
    # 0  3.000000  3.000000  3.000000  ...  3.000000  3.000000  3.000000
    # 1  2.613017  2.613017  2.878915  ...  2.036956  2.309059  2.727215
    # 2  2.443132  2.443132  2.845819  ...  2.023628  2.145894  2.609083
    result_df = pd.DataFrame(result).T
    print(result_df)
    #      0         1         2
    # A  3.0  2.613017  2.443132
    # B  3.0  2.613017  2.443132
    # C  3.0  2.878915  2.845819
    # D  3.0  2.878915  2.845819
    # E  3.0  0.385585  1.993300
    # F  3.0  2.036956  2.023628
    # G  3.0  2.309059  2.145894
    # H  3.0  2.727215  2.609083
    #不能加'business_id'进去，因为df实际只有3列，第一列不过是显示的提示
    # result_df.columns = ['avgScore', 'wilsonScore', 'wilsonRank']


"""
十分制：
A : 5.00   4.23   4.18
B : 5.00   4.23   4.18
C : 5.00   4.76   4.73
D : 5.00   4.76   4.73
E : 5.00   0.55   3.98
F : 5.00   3.18   3.79
G : 5.00   3.66   3.87
H : 5.00   4.46   4.39

五分制：
A : 3.00   2.61   2.44
B : 3.00   2.61   2.44
C : 3.00   2.88   2.85
D : 3.00   2.88   2.85
E : 3.00   0.39   1.99
F : 3.00   2.04   2.02
G : 3.00   2.31   2.15
H : 3.00   2.73   2.61
"""