#!/usr/bin/python
# -*- coding: utf-8 -*-
"""
@author:kou
@date:2014-11
"""

from __future__ import division
from collections import defaultdict, Counter
import sys

import pandas as pd
import math

#定义一个非常小的值用于PMI计算
LOG_LIM = 1E-300
#定义标点符号，用来分割句子
# endtag = ['。/w', '？/w', '！/w', '；/w', '?/w', '!/w', './w']


# endtag = ['./m', '!/m', '?/m', '。/w', '？/w', '！/w', '；/w', '，/w', ',/w']
# endtag = [ '。/PU', '？/PU', '！/PU', './PU']
# endtag = ['但是/c','就是/d','只是/c','不过/c','可是/c','但/c']






def buidl_samp(get_doc_list, get_term_dict):
    """
    tag word weather show in each line
    """
    doc_num = len(get_doc_list)
    term_num = len(get_term_dict)
    get_show_info = [[] * 1 for i in range(term_num + 1)]  # 记录每个词的出现信息
    for i in range(doc_num):
        line = get_doc_list[i]  # 一段评论
        word_and_tag = line.split()  # 获得单个词
        for term_info in word_and_tag:
            temp = term_info.split('/')
            if len(temp) != 2:
                continue
            if len(temp[1]) == 0 or temp[1] == ' ':
                continue
            word = temp[0]
            if get_term_dict.has_key(word):
                term_id = get_term_dict[word]
                # if i not in get_show_info[term_id]:   #记录单词在第i句话中出现,多次出现算一次
                get_show_info[term_id].append(i)
            else:
                print
                'can\'t find!'
    return get_show_info


def pair(w1, w2):
    return (min(w1, w2), max(w1, w2))


def build_samp_xy(get_doc_list, get_term_dict):
    doc_num = len(get_doc_list)
    term_num = len(get_term_dict)
    px = defaultdict(list)
    pxy = defaultdict(list)
    for i in range(doc_num):
        line = get_doc_list[i]  # 一段评论
        word_and_tag = line.split()  # 获得单个词
        sent = list(set(word_and_tag))
        for j in range(len(sent)):  # 遍历短句中的每一个单词
            px[sent[j]].append(i)
            for k in range(j + 1, len(sent)):
                pxy[pair(sent[j], sent[k])].append(i)  # 单词共现+1
    return px, pxy


def getPMI(w1, w2, N):
    common = len(pxy[pair(w1, w2)]) + 1
    if len(px[w1]) == 0:
        print
        'w1', w1
        exit
    if len(px[w2]) == 0:
        print
        'w2', w2
        exit
    if float(common) == 0:
        print
        'c', common
        exit
    return math.log(2, float(common) * N / (len(px[w1]) * len(px[w2])))


def getpmi_xy(px, pxy, term_dict, N,weidu,seed_words,topic_words):
    fr = open(weidu, 'w')
    #pw是种子词
    for pw in seed_words:
        # for w in term_dict:
        for w in topic_words:
            common = len(pxy[pair(pw, w)]) + 1
            # print("common",common)
            #3个if是为了避免分母为0
            if len(px[pw]) == 0:
                # print("px pw生效")
                # print 'pw',pw
                continue
            if len(px[w]) == 0:
                # print("pxw生效")
                # print 'w',w
                continue
            #common不可能为0
            if float(common) == 0:
                # print("common生效")
                continue
            if (len(px[pw]) * len(px[w]))==100:
                continue
            # print("(len(px[pw]) * len(px[w]))",(len(px[pw]) * len(px[w])))
            getpmi = math.log(2, float(common) * N / (len(px[pw]) * len(px[w])))
            fr.write(pw + ' ' + w + '  ' + str(getpmi) + '\n')

    fr.close()


def get_pmi(show_info, term_dict, posdic, negdic, doc_term_list):
    """
    get everywords' pmi value to seedwords
    """
    sum_line = len(doc_term_list)  # 获得语料数
    sum_term = len(term_dict) + 1  # 获得单词数
    poslist = []
    neglist = []
    for word in posdic:
        posword_id = term_dict[word]  # 获得积极种子词的编号
        poslist.append(posword_id)  # 积极种子词的编号列表
    getpospmi = [[0] * sum_term for i in range(len(poslist))]
    for word in negdic:
        negword_id = term_dict[word]
        neglist.append(negword_id)  # 消极词的编号
    getnegpmi = [[0] * sum_term for i in range(len(neglist))]
    for i in range(len(poslist)):
        posword = poslist[i]  # 对其中的每个pos的词遍历
        for everyword in range(1, sum_term):
            if everyword == posword:  # 如果是单词本身，不计算PMI值
                continue
            tempset_pw = set(show_info[posword])  # 分别查看两个词的出现信息
            tempset_ew = set(show_info[everyword])
            # 取交集，一起出现的次数
            inter = list(tempset_pw.intersection(tempset_ew))
            common = len(inter) + 1  # 防止出现0
            pos_num = len(list(show_info[posword]))  # 积极的词出现的次数
            other_num = len(list(show_info[everyword]))  # 其他单词出现的次数
            if pos_num == 0 or other_num == 0:
                continue
            res = (common * sum_line) / (pos_num * other_num)
            pmi = math.log(2, res)
            getpospmi[i][everyword] = pmi

    for i in range(len(neglist)):
        negword = neglist[i]
        for everyword in range(1, sum_term):
            if everyword == negword:
                continue
            tempset_nw = set(show_info[negword])
            tempset_ew = set(show_info[everyword])
            inter = list(tempset_nw.intersection(tempset_ew))
            common = len(inter) + 1
            neg_num = len(list(show_info[negword]))
            other_num = len(list(show_info[everyword]))
            if neg_num == 0 or other_num == 0:
                continue
            res = (common * sum_line) / (neg_num * other_num)
            pmi = math.log(res)
            getnegpmi[i][everyword] = pmi
    return getpospmi, getnegpmi, poslist, neglist


def get_so(pospmi, negpmi, poslist, neglist, term_dict, word_tag, id_dict):
    """
    get sentiment orientation value of each word
    """
    so_value = [0.0] * (len(term_dict) + 1)  # 初始化情感得分
    for word in term_dict:  # 遍历每个单词,如果是种子词，则跳过
        if term_dict[word] in poslist or term_dict[word] in neglist:
            continue
        term_id = term_dict[word]
        tag = word_tag[word]
        if tag.startswith('a'):
            p_value = 1
        elif tag.startswith('v'):
            p_value = 0
        elif tag.startswith('n'):
            p_value = 0
        else:
            p_value = 0
        sump = 0
        sumn = 0
        for pos in range(len(poslist)):
            # sump += pospmi[poslist.index(pos)][term_id]
            sump += pospmi[pos][term_id]
        for neg in range(len(neglist)):
            sumn += negpmi[neg][term_id]
            # sumn += negpmi[neglist.index(neg)][term_id]
        so_value[term_id] = p_value * (sump - 1.2 * sumn)
        # so_value[term_id] = (sump-sumn)
        # print so_value[term_id]
    # print 'so',so_value
    return so_value


def generate_senti(so_value, index_dict):
    """
    get words' sentiment according to sentiment orientation value
    """
    posdict = {}
    negdict = {}
    for i in range(1, len(so_value)):
        word = index_dict[i]
        score = so_value[i]
        if score > 0:  # 得分大于0，则为积极的
            posdict.update({word: score})
        elif score < 0:  # 得分小于0，则为消极的
            score = 0 - score
            negdict.update({word: score})
        else:  # 否则为中性或者为种子词，不考虑
            continue

    poslist = sorted(posdict.iteritems(), key=lambda posdict: posdict[1],
                     reverse=True)
    neglist = sorted(negdict.iteritems(), key=lambda negdict: negdict[1],
                     reverse=True)
    fr = open('sovalue.txt', 'w')
    for item in poslist:
        fr.write(item[0] + '\t' + str(item[1]) + '\n')
    for item in neglist:
        fr.write(item[0] + '\t' + str(item[1]) + '\n')

    fpos = open('respos.txt', 'w')
    fneg = open('resneg.txt', 'w')
    for item in poslist:
        fpos.write(item[0] + '\t' + str(item[1]) + '\n')
    for item in neglist:
        fneg.write(item[0] + '\t' + str(item[1]) + '\n')


def tsplit(string, delimiters):
    """Behaves str.split but supports multiple delimiters."""
    delimiters = tuple(delimiters)
    stack = [string, ]
    for delimiter in delimiters:
        for i, substring in enumerate(stack):
            substack = substring.split(delimiter)
            stack.pop(i)
            for j, _substring in enumerate(substack):
                stack.insert(i + j, _substring)
    return stack


if __name__ == '__main__':
    Tangibles = [
    'driver', 'vehicle',  'transportation', 'limo',
    'bus', 'shuttle', 'car', 'ticket',
    'station', 'clean', 'lot','cab','taxi','uber','airport','concourse','shuttle','restaurant','plane','gate','hotel',
    'vehicle','limousine','streetcar','ferry','trolley','megabus','train','amtrak', 'subway',  'rail', 'transit','truck',
    'ratingstated', 'star', 'yelp', 'review'
]

    Reliability= [
    'arrival', 'promise', 'ride',
    'flight', 'pickup',  'confirm', 'cancel', 'schedule',
    'reservation', 'delay', 'refund' ,'arrive','rental', 'transportation','traffic','hire',
    'punctual', 'emergency', 'reliable', 'quality', 'history', 'invoice', 'bill','contract'
]

    Responsiveness = [
    'call', 'help', 'assist', 'answer', 'request', 'support',
    'quick', 'wait', 'customer', 'need', 'find', 'respond',
    'make', 'fix','reservation','trip','dispatch','pickup','baggage','travel', 'trip','transportation','drive',
    'visit','freight',
    'hire', 'service','maintenance', 'delivery', 'inspection'
]


    Assurance = [
    'driver', 'experience', 'expert', 'safe',
    'confidence', 'staff',
    'security', 'reliable', 'well', 'area', 'cancel','swamp',
    'trust', 'relax', 'service', 'courteous', 'warranty', 'professional', 'dishonest', 'disrespectful','trespass','perfect',
    'unprofessional'
]

    Empathy = [
    'customer', 'friendly', 'helpful', 'care', 'nice', 'good',
    'respect', 'attention', 'person', 'ask', 'recommend',
    'listen', 'want', 'understand', 'support','passenger', 'ride','crew',
    'appeal', 'care', 'anticipation', 'word', 'call', 'refund', 'complaint','grateful', 'recommendation', 'miscommunication',
    'well'
]

    topic_words=['cab', 'taxi', 'uber', 'customer', 'call', 'service', 'cancel', 'pickup', 'arrive', 'dispatch','airport', 'concourse', 'tsa', 'baggage', 'flight', 'travel', 'restaurant', 'shuttle', 'area', 'rental','airline',  'plane', 'fly', 'ticket', 'airways', 'gate','parking','park', 'reservation', 'trip', 'hotel','bus', 'limo',  'refund', 'vehicle','limousine',  'wedding',  'transportation', 'drive','swamp', 'streetcar', 'orleans', 'plantation', 'gator', 'alligator', 'tour', 'ferry', 'trolley','winery', 'wine', 'vineyard', 'visit', 'tasting',  'vine', 'barbara','megabus', 'greyhound', 'passenger', 'ride',   'train','amtrak', 'subway',  'rail', 'transit',  'station', 'traffic', 'philadelphia','move', 'mover', 'freight', 'truck', 'crew', 'suburban','deliver', 'hire','indy',  'indianapolis', 'indiana', 'indygo', 'downtown']
    # 构造词典
    #读取文档至doc_list中
    df = pd.read_csv(r"..\..\文本预处理\data\Transport_processed.csv", engine='python')
    doc_list = df.processed_text.to_list()
    term_list = []

    # 将所有文档中的单词提取到一个列表中
    for doc in doc_list:
        words = doc.split()
        term_list.extend(words)

    # 使用Counter函数统计每个单词的出现次数
    term_counts = Counter(term_list)

    term_set = set()

    # 遍历词频统计结果，将符合条件的单词添加到term_set中
    for term, count in term_counts.items():
        if count >= 5:
            term_set.add(term)

    term_set = sorted(term_set, key=lambda x: x[0])
    term_set = list(term_set)

    # 构建词袋
    term_dict = dict(zip(term_set, range(1, len(term_set) + 1)))
    id_dict = {}

    for k, v in term_dict.items():
        id_dict.update({v: k})

    # 构建vocab.txt
    with open('my_dict.txt', 'w') as f:
        # 遍历字典的键值对，将其逐行写入文件
        for key, value in term_dict.items():
            f.write(f"{key}: {value}\n")

    # 读取词典
    # term_dict={}
    # with open('my_dict.txt', 'r') as f:
    #     for line in f:
    #         # 假设每行的格式是 "word: ID"
    #         term, term_id = line.strip().split(": ")
    #         term_dict[term] = int(term_id)

    sent_list = []
    # #把文档按句子拆分并存储在subsent.txt文件中
    f_sent = open('subsent.txt', 'w')
    for doc in doc_list:
        temp = tsplit(doc.strip(), ('。/PU', '！/PU', '；/PU', '？/PU', '!/PU', './PU', '?/PU'))
        if len(temp) == 0:
            continue
        for i in temp:
            if len(i.strip()) != 0:
                sent_list.append(i)  # 切分子句
                f_sent.write(i + '\n')
    f_sent.close()
    # 从本地读取该文件
    # with open('subsent.txt', 'r', encoding='utf-8') as f_sent:
    #     for line in f_sent:
    #         # 去掉每行末尾的换行符，并将句子添加到列表中
    #         sent_list.append(line.strip())
    #单词单独出现的概率和共现概率
    px, pxy = build_samp_xy(sent_list, term_dict)
    weidu_list=[Tangibles,Reliability,Responsiveness,Assurance,Empathy]
    weidu_file_list=["Tangibles.txt","Reliability.txt","Responsiveness.txt","Assurance.txt","Empathy.txt"]


    for i in range(0,len(weidu_list)):
        #不需要加后缀txt
        weidu_file=f"{weidu_file_list[i]}"
        getpmi_xy(px, pxy, term_dict, len(sent_list),weidu_file,weidu_list[i],topic_words)

#因为预处理时移除了一些标点，使得单词间没有空格。有些词会连在一起看起来像新词。所以要去掉低频词