# positive_words = [
#     "Excellent",
#     "Great",
#     "Wonderful",
#     "Friendly",
#     "Helpful",
#     "Professional",
#     "Thorough",
#     "Efficient",
#     "Clean",
#     "Knowledgeable",
#     "Caring",
#     "Compassionate",
#     "Reliable",
#     "Responsive",
#     "Empathetic"
# ]
#
# negative_words = [
#     "Poor",
#     "Bad",
#     "Unprofessional",
#     "Rude",
#     "Incompetent",
#     "Disappointing",
#     "Unreliable",
#     "Slow",
#     "Dirty",
#     "Inconsistent",
#     "Unresponsive",
#     "Insensitive",
#     "Negligent"
# ]
#
# # -*- coding:utf-8 -*-
# import pandas as pd
# from harvesttext import HarvestText
#
# dataset_text=pd.read_csv(r"./方案1训练集.csv")
# data_list=dataset_text["processed_text"].values
# #句子被空格分隔不要紧，不影响的（HarvestSO-PMI要求的是["句子","句子"]的形式，但是有空格也可以）
#
#
# ht = HarvestText()
#
# sent_dict = ht.build_sent_dict(data_list, min_times=3, pos_seeds=positive_words, neg_seeds=negative_words,
#                                    scale="+-1")
# pos_words=[]
# neg_words=[]
#
# pos_words2=[]
# neg_words2=[]
# for key in sent_dict:
#     if sent_dict[key]>0.2:
#         pos_words.append(key)
#     #改成0.05吧
#     elif sent_dict[key]<-0.2:
#         neg_words.append(key)
# #所有的正负词
# # print(pos_words)
# # print(neg_words)
#
# postags = postagger.postag(pos_words)
# for i in range(len(pos_words)):
#     if postags[i] in ['a','v']:
#         pos_words2.append(pos_words[i])
#
#
# # postags = postagger.postag(neg_words)
# # for word,postag in zip(neg_words,postags):
# #     if postag in ['a','v']:
# #         neg_words2.append(word)
# #经过属性过滤后的
# # print(pos_words2)
# # print(neg_words2)
#
#
# #把种子词也添加上。两个列表可以用+
# pos_words2=list(set(pos_words2+positive_words))
# #负面词就不过滤词性了
# neg_words2=list(set(neg_words+negative_words))
#
# p="\n".join(pos_words2)
# n="\n".join(neg_words2)
# with open(r".\积极领域情感词.txt", 'w', encoding="utf-8") as file:
#     file.write(p)
# with open(r".\消极领域情感词.txt", 'w', encoding="utf-8") as file:
#     file.write(n)
#
#
#
#
#
#
import pandas as pd
from textblob import TextBlob
df_test=pd.read_csv(r"./测试集/测试集.csv")
data_list=df_test["processed_text"].values
# 创建 TextBlob 对象
# text = "I am so happy with this amazing service!"

sentiment_label=[]
for i in data_list:
    blob = TextBlob(i)
    # 获取情感极性和主观性
    polarity = blob.sentiment.polarity
    # subjectivity = blob.sentiment.subjectivity
    sentiment_label.append(polarity)
    print(f"Polarity: {polarity}")

df = pd.DataFrame({
    'processed_text': data_list,
    'sentiment_label': sentiment_label
})
df.to_csv("方案3测试集.csv",index=False)