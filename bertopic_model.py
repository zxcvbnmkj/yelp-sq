#用法说明
#https://www.51cto.com/article/679535.html
#https://github.com/MaartenGr/BERTopic
# -*- coding: utf-8 -*-d
from bertopic import BERTopic
import pandas as pd
import urllib3
import os
os.environ['FORKSERVER'] = '1'

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)


random_seed=42
# !!!更换数据集时注意修改此处
topic_num=12
mode="kmeans"

# df = pd.read_csv(r"C:\Users\张丽\Desktop\yelp\文本预处理\data\Tree_Service_processed.csv", engine='python')
# df = pd.read_csv(r"C:\Users\张丽\Desktop\yelp\文本预处理\data\pet_sitting_processed.csv", engine='python')
# df = pd.read_csv(r"C:\Users\张丽\Desktop\yelp\文本预处理\data\TV_processed.csv", engine='python')
df = pd.read_csv(r"C:\Users\张丽\Desktop\yelp\文本预处理\data\Transport_processed.csv", engine='python')


#使用微调后的BERT模型进行文本表征
from bertopic.representation import KeyBERTInspired
# Fine-tune your topic representations
representation_model = KeyBERTInspired()

#在创建BERTopic实例时添加参数umap，可以设置随机种子，使每一次生成结果一样
from umap import UMAP
umap_model = UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric='cosine', random_state=random_seed)

#比起nr_topics（先创建主题再合并主题）参数更好，也是控制主题数量的
# from hdbscan import HDBSCAN#集群模型，通过min_cluster_size控制主题数，值越大创建的主题越少
# hdbscan_model = HDBSCAN(min_cluster_size=50, metric='euclidean', cluster_selection_method='eom', prediction_data=True)


#nr_topics可以指定主题个数
# model = BERTopic(verbose=True,nr_topics=7,language='multilingual',embedding_model="SentenceTransformers")
#主题数(nr_topics)是一个指定主题数量的上限，实际主题数可能会因为算法收敛而少于nr_topics。language参数默认为英语，应该指定为多语言
#当生成的主题数不够时（一直少于指定主题），加入n_gram_range=(1, 3)，这样可以使主题数变多（但也有副作用，会使得主题变乱，提取效果变差）
#！！！当nr_topics=7时，生成的主题一直是6个（0-5）.指定为8时才生成7个主题

#聚类方法3,与此同时创建BERTopic时需要添加参数,hdbscan_model=cluster_model
# from sklearn.cluster import AgglomerativeClustering
# cluster_model = AgglomerativeClustering(n_clusters=15)
from sklearn.cluster import KMeans
# 不设置聚类的话默认为8
cluster_model = KMeans(n_clusters=topic_num)


#!!!text或processed_text字段需要切换。换成df中有的列
docs = df.processed_text.to_list()

#参数为language='english'时默认使用all-MiniLM-L6-v2嵌入模型，如果指定了embedding_model参数则language参数失效
#不使用预嵌入
embedding_model = r"D:\Pythonnnn\1resource\all-MiniLM-L6-v2"
#取消掉了的参数：nr_topics=topic_num
model = BERTopic(verbose=True,representation_model=representation_model,embedding_model=embedding_model,umap_model=umap_model,hdbscan_model=cluster_model)
topics, probabilities = model.fit_transform(docs)
# docs_topic_index=pd.DataFrame(topics,columns=['docs_topic'])
# docs_topic_index.to_csv("docs_topic_index.csv",index=False)
#[0, 3, 2, -1, 4, 4, -1, 0, 1, 4, -1, -1, 2, 7, 7, -1, 3, 0, 11, 0, 4....]
# print(topics)
#[0.97658312 1.         1.         ... 0.         0.         1.        ]
# print(probabilities)。即每个文档属于该主题的可能性

#使用预嵌入。
# sentence_model = SentenceTransformer(r"D:\Pythonnnn\1resource\all-MiniLM-L6-v2")
# embeddings = sentence_model.encode(docs, show_progress_bar=True)
# #可选：nr_topics=30指定最大主题数。top_n_words=20指定主题下关键词显示个数
# model = BERTopic(verbose=True,representation_model=representation_model,umap_model=umap_model,nr_topics="auto",hdbscan_model=cluster_model)
# topics, probabilities = model.fit_transform(docs,embeddings)

#编号为-1的主题引用所有异常值文档，通常被忽略
#生成了67个topic，无法全部打印出来



topic_info=model.get_topic_info()
group=["Topic","Representation"]
topic_info=topic_info[group]
# topic_info.to_csv(f"topic_info_{random_seed}_{topic_num}_{mode}.csv",index=False)
topic_info.to_csv(f"./Transport_Intermediate/topic_info_{random_seed}_{topic_num}_{mode}.csv",index=False)
"""
列有Topic,Count,Name,Representation,Representative_Docs一共5个。分别是
主题编号从-1起始，，主题名字（使用编号+前几个关键词命名），主题关键词，该主题的代表文档
"""
# #查看第几个主题的详情。topic0是list类型，不能使用csv
# topic0=model.get_topic(0)
# # topic0.to_csv("topic0.csv",index=False)
# print(topic0)#可以看到该主题下关键词所占的权重
# #称呼：反映了每个关键词对于特定主题的贡献程度
# #[('great', 0.03196762585465513), ('job', 0.027193333796788666), ('work', 0.026392886632698894), ('crew', 0.02538317922449441), ('price', 0.024123881850897557), ('professional', 0.02410968385149081), ('recommend', 0.021953897979330908), ('good', 0.017157363703601644), ('highly', 0.01691250559129015), ('guy', 0.016870288900722438)]
# topic1=model.get_topic(1)
# print(topic1)



#查看各个文档的信息，它们隶属于编号几的主题
document_info=model.get_document_info(docs)
document_info.to_csv(f"./Transport_Intermediate/document_info_{random_seed}_{topic_num}_{mode}.csv",index=False)


#存储主题模型。存储为safetensors形式
# model.save(f"./topic_model_save_{random_seed}_{topic_num}_{mode}", serialization="safetensors", save_ctfidf=True,save_embedding_model=embedding_model)
# model.save(f"./pet_topics/topic_model_{random_seed}_{topic_num}_{mode}", serialization="safetensors", save_ctfidf=True,save_embedding_model=embedding_model)
model.save(f"./Transport_Intermediate/topic_model_{random_seed}_{topic_num}_{mode}", serialization="safetensors", save_ctfidf=True,save_embedding_model=embedding_model)





## Load from directory
# loaded_model = BERTopic.load("path/to/my/model_dir")





#计算一致性
# import gensim.corpora as corpora
# from gensim.models.coherencemodel import CoherenceModel
# documents = pd.DataFrame({"Document": docs,"Topic": topics})
# documents_per_topic = documents.groupby(['Topic'], as_index=False).agg({'Document': ' '.join})
# cleaned_docs = model._preprocess_text(documents_per_topic.Document.values)
#
# # Extract vectorizer and analyzer from BERTopic
# vectorizer = model.vectorizer_model
# analyzer = vectorizer.build_analyzer()
#
# # Extract features for Topic Coherence evaluation
# words = vectorizer.get_feature_names_out()
# tokens = [analyzer(doc) for doc in cleaned_docs]
# dictionary = corpora.Dictionary(tokens)
# corpus = [dictionary.doc2bow(token) for token in tokens]
# topic_words = [[words for words, _ in model.get_topic(topic)]
#                for topic in range(len(set(topics))-1)]
#
# # Evaluate
# coherence_model = CoherenceModel(topics=topic_words,
#                                  texts=tokens,
#                                  corpus=corpus,
#                                  dictionary=dictionary,
#                                  coherence='u_mass')
# coherence = coherence_model.get_coherence()
# print(coherence)