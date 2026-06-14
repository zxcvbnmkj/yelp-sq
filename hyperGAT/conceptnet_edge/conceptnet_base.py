import itertools
from collections import OrderedDict
from typing import List

from ..conceptnet_edge.utils2.conceptnet import ConceptNetLocalInterface
from ..conceptnet_edge.utils2.extract import WordExtractor, WordExtractorOld

# from utils2.conceptnet import ConceptNetLocalInterface
# from utils2.extract import WordExtractor, WordExtractorOld
from graphviz import Digraph

"""
意思解释
https://github.com/commonsense/conceptnet5/wiki/Relations
一共35个
对称关系：（7个）
Antonym - 反义词
DistinctFrom - 不同于

EtymologicallyRelatedTo - 词源相关
LocatedNear - 位于附近【桌子和凳子】
RelatedTo - 相关于【有共同起源：folkmusiikki ↔ folk music】
SimilarTo - 类似于【mixer ↔ food processor】
Synonym - 同义词


不对称关系：（28个）
AtLocation - 在位置
CapableOf - 能够【 刀→切割】
Causes - 引起【运动->出汗】
CausesDesire - 引起欲望【people->love】
CreatedBy - 由...创建【蛋糕→烘焙】
DefinedAs - 定义为【和平-->没有战争】
DerivedFrom - 源自【pocketbook → book 钱包→书】
Desires - 渴望【people->love】
Entails - 意味着
ExternalURL - 外部网址
FormOf - ...的形式【词形变化slept → sleep 】
HasA - 拥有【bird → wing翅膀，与part of意思相反】
HasContext - 具有上下文
HasFirstSubevent - 具有第一个子事件
HasLastSubevent - 具有最后一个子事件
HasPrerequisite - 具有先决条件
HasProperty - 具有属性【A具有B作为属性; A可以被描述为B。，冰-->冷】
InstanceOf - 实例
IsA - 是一个【car → vehicle; Chicago → city】
MadeOf - 由...制成
MannerOf - ...的方式
MotivatedByGoal - 受目标驱使
ObstructedBy - 被阻碍
PartOf - 是...的一部分【gearshift → car 换档→汽车】
ReceivesAction - 接受行动
SenseOf - 意义
SymbolOf - 象征【红色-->激情】
UsedFor - 用于
"""

"""
词意接近：【正相关】
EtymologicallyRelatedTo - 词源相关
LocatedNear - 位于附近
RelatedTo - 相关于【有共同起源：folkmusiikki ↔ folk music】
SimilarTo - 类似于【mixer ↔ food processor】
Synonym - 同义词
HasSubevent
DefinedAs


词意相反
Antonym - 反义词
ObstructedBy


对称词
DistinctFrom - 不同于【red ↔ blue; August ↔ September】


词性变化
FormOf


泛化与包含
IsA
HasA

HasFirstSubevent
HasLastSubevent
HasPrerequisite
SymbolOf


PartOf

用途、引起
CapableOf
Causes
MotivatedByGoal
Desires 
CreatedBy
DerivedFrom

固有位置
LocatedNear
AtLocation
"""

class ConceptNetTokenizer(object):
    def __init__(self, ngram, return_words=30):

        # self._correct_relations = set([
        #     'CapableOf',
        #     'UsedFor',
        #     'Causes',
        #     'CausesDesire',
        #     'CreatedBy',
        #     'MotivatedByGoal',
        #     'ReceivesAction',
        #     'HasSubevent',
        #     'HasFirstSubevent',
        #     'HasLastSubevent',
        #     'HasPrerequisite',
        #     'MadeOf',
        #     'LocatedNear',
        #     'AtLocation',
        #     'Entails',  # Deprecated
        # ])

        #提取关键词的窗口大小和返回词语个数。这里指定提取几个，只要输入有那么长，就一定会返回几个
        #若句子只要10个字，指定返回30，此时也会进行关键词筛选不全部返回
        self.extractor = WordExtractor(ngram=ngram, return_words=return_words)
        # self.extractor = WordExtractorOld()
        self.concept = ConceptNetLocalInterface()

    #从输入文本中提取中重要短语
    def get_important_phrases(self, text: str) -> List[str]:
        #提取关键词
        phrases = self.extractor(text)
        #如果没有提取到任何关键词，就进行备用处理：选取前10个词作为关键词
        if len(phrases) == 0:
            phrases.extend([self.extractor.lemmatize(t) for t in text.split() if len(t) > 1][:10])
        return set(phrases)


    def get_relations(self, phrase_1, phrase_2) -> List[str]:
        return self.concept(phrase_1, phrase_2)

    def affordance_parse(self, goal,vocab_dic):
        relation_pairs=[]
        #OrderedDict.fromkeys用来快速创建一个有序字典
        goal_phrases = list(OrderedDict.fromkeys(self.get_important_phrases(goal)))
        print("关键词是：",goal_phrases)

        #遍历所有的关键词，先组合成无重复的词语对
        keyword_pairs = list(itertools.combinations(goal_phrases, 2))
        for pair in keyword_pairs:
            goal_phrase, goal_phrase2 = pair
            #两个词之间的关系。可能会提取出重复的关系所以加set
            relations=set(self.get_relations(goal_phrase, goal_phrase2))
            #relations是一个集合，if relations:这样判断它是否为空
            # if relations:
                # print("两个词语间的关系是:",relations)
            #检查一下,要转换的单词是否位于词语字典中
            if goal_phrase in vocab_dic and goal_phrase2 in vocab_dic:
                # 把单词转换为ids
                goal_phrase_idx = vocab_dic[goal_phrase]
                goal_phrase_idx2 = vocab_dic[goal_phrase2]
            else:
                continue


            for r in relations:
                #最广泛的关系
                if r=="RelatedTo":
                    r=0
                #对称关系。红和绿、猫和狗
                #有距离、反义、阻碍
                elif r=="DistinctFrom" or r=="Antonym" or r=="ObstructedBy":
                    r=1
                #近义词
                elif r=="EtymologicallyRelatedTo" or r=="SimilarTo" or r=="Synonym" or r=="DefinedAs" or r=="Entails":
                    r=2
                #位置相关
                elif r=="LocatedNear" or r=="AtLocation":
                    r=3
                #泛化与包含
                elif r=="IsA" or r=="HasA" or r=="SymbolOf" or r=="PartOf" or r=="SenseOf ":
                    r=4
                #用途与引起
                elif r=="CapableOf" or r=="Causes" or r=="MotivatedByGoal" or r=="Desires" or r=="CreatedBy" or r=="DerivedFrom" or r=="UsedFor" or r=="MadeOf":
                    r=5
                else:
                    #如果都不存在就不构造三元组
                    continue


                pair=(goal_phrase_idx, goal_phrase_idx2, r)
                relation_pairs.append(pair)
        # print("抽取出关系对<头、尾、关系>：",relation_pairs)


        # # 创建一个空字典
        # relation_dict = {}
        # # 遍历关系对列表
        # for head, tail, relation in relation_pairs:
        #     # 如果关系已经在字典中，则将头尾节点添加到对应关系的值列表中
        #     if relation in relation_dict:
        #         relation_dict[relation].append(head)
        #         relation_dict[relation].append(tail)
        #     # 如果关系不在字典中，则将关系作为键，头尾节点作为值列表的第一个元素添加到字典中
        #     else:
        #         relation_dict[relation] = [head, tail]
        # print(relation_dict)
        relation_dict=self.tuples_to_dict(relation_pairs)

        return relation_dict
    #如果是类内函数,必须要加self作为参数,否则会报错,该函数只接受一个参数,但是输入了2个参数.实际上只传入了一个,但是self是隐形传入的
    def tuples_to_dict(self,tuples_list):
        relations_dict = {}
        for tuple_item in tuples_list:
            head, tail, relation = tuple_item
            if head not in relations_dict:
                relations_dict[head] = [relation]
            else:
                relations_dict[head].append(relation)

            if tail not in relations_dict:
                relations_dict[tail] = [relation]
            else:
                relations_dict[tail].append(relation)

        # 去重
        for key in relations_dict:
            relations_dict[key] = list(set(relations_dict[key]))
        # print(relations_dict)

        return relations_dict


    def view(self,relation_pairs):

        # 创建有向图对象
        dot = Digraph()

        # 添加节点和边以及边标签
        for head, tail, relation in relation_pairs:
            dot.node(head)
            dot.node(tail)
            dot.edge(head, tail, label=relation)

        # 设置图形属性
        dot.attr(size='8,6')
        dot.view()
        # 保存并显示图形
        # dot.render('relation_graph', format='png', view=True)






if __name__ == '__main__':
    aaa = ConceptNetTokenizer(ngram=1, return_words=30)

    bbb = aaa.affordance_parse(
        "We had several quotes, with Pete and Ron's being the best of those I considered reputable. When i told Arbour Bay I was going with Pete and Ron they told me I would be in good hands. Had 2 very large oaks, one inaccessible from the front yard, one less than 2 feet from my roof edge taken down with a crane. I left for work in the A.M. and when I got home at 4 the trees were gone. Minimal damage from the heavy equipment in my yard. Will definitely recommend to friends and neighbors.",vocab_dic=None)
    # aaa.view(bbb)
