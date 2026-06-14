"""
更新模型时，是不会覆盖模型的。更新后的模型需要额外存储
"""
import os

import numpy as np

os.environ['FORKSERVER'] = '1'
import pandas as pd
from bertopic import BERTopic
import gensim.corpora as corpora
from gensim.models.coherencemodel import CoherenceModel


if __name__ == '__main__':
    # 树木服务数据集使用的是C:\Users\张丽\Desktop\yelp\tree_topics\topic_model_save_42_10\topics.json
    topic_model = BERTopic.load("./tree_topics/topic_model_save_42_10")
    # topic_model = BERTopic.load("./TV_Intermediate/topic_model_42_7_kmeans")
    # topic_model = BERTopic.load("./Transport_Intermediate/topic_model_42_12_kmeans")


    # （1）打印每个主题中的关键词及其权重。然后复制粘贴存进42_12_kmeans_主题关键词和权重.txt文件中
    # 如果主题13不存在，但不会报错，而是显示Flase
    # 如果主题个数是12，则要写range(0,11)
    # for i in range(0,11):
    #     print("当前编号是：",i)
    #     topic = topic_model.get_topic(i)
    #     print(topic)

    topic = topic_model.get_topic(0)
    print(topic)
    # df = pd.read_csv(r"C:\Users\张丽\Desktop\yelp\文本预处理\data\Tree_Service_processed.csv", engine='python')
    # docs = df.processed_text.to_list()
    topics, probabilities = topic_model.fit_transform(docs)

    # (2)处理主题中的-1，以及属于-1的文档
    # pet_sitting数据集就没有
    # df = pd.read_csv(r"./文本预处理/data/pet_sitting_processed.csv", engine='python')
    # docs = df.processed_text.to_list()

    # #其实probs一共有9列，0到8。只是原来的主题编号+1了，异常topic-1依旧存在。
    # topics, probs = topic_model.transform(docs)
    # #删除第0列（即topic=-1的概率），取其他概率最大的topic为文档的最终主题
    # probs_without_first_column = np.delete(probs, 0, axis=1)
    # # 确认删除后的形状
    # print("删除第0列后的形状：", probs_without_first_column.shape)
    # #最大topic的阈值
    # probability_threshold = 0.000001
    # new_topics = [np.argmax(prob) if max(prob) >= probability_threshold else -2 for prob in probs_without_first_column]
    # new_topics_df=pd.DataFrame(new_topics,columns=["topics"])
    # new_topics_df.to_csv("42_10_new_topics2.csv",index=False)

    # new_topics=pd.read_csv("42_10_new_topics2.csv")

    # new_topics=pd.read_csv(r"./pet_topics/updated_topics.csv")
    #
    # new_topics=new_topics["topics"].values.tolist()
    # # #更新模型
    # topic_model.update_topics(docs, new_topics)

    # # Update topic frequencies
    # documents = pd.DataFrame({"Document": docs, "Topic": new_topics})
    # topic_model._update_topic_size(documents)
    # 模型更新后不需要另外存储，更新后的会覆盖原来的文件


    #绘制一致性曲线
    # topics=pd.read_csv(r"C:\Users\张丽\Desktop\yelp\docs_topic_index.csv")
    # #即使df中只有1列，也不能不写["docs_topic"]。这样生成的列表会是[[0],[3],[5]...]这样的。因为行会被当做一个一维列表
    # topics=topics["docs_topic"].values.tolist()
    # # Preprocess Documents
    # documents = pd.DataFrame({"Document": docs,"Topic": topics})
    # documents_per_topic = documents.groupby(['Topic'], as_index=False).agg({'Document': ' '.join})
    # cleaned_docs = topic_model._preprocess_text(documents_per_topic.Document.values)
    #
    # # Extract vectorizer and analyzer from BERTopic
    # vectorizer = topic_model.vectorizer_model
    # analyzer = vectorizer.build_analyzer()
    #
    # # Extract features for Topic Coherence evaluation
    # words = vectorizer.get_feature_names_out()
    # tokens = [analyzer(doc) for doc in cleaned_docs]
    # dictionary = corpora.Dictionary(tokens)
    # corpus = [dictionary.doc2bow(token) for token in tokens]
    # topic_words = [[words for words, _ in topic_model.get_topic(topic)]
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


    #热力图
    # topic0 = model.get_topic(0, top_n=20)
    # print(topic0)
    # fig =model.visualize_heatmap()
    # fig.write_html("aaa.html")
    #
    # fig.write_html("path/to/file.html")





    # 文档分布散点图
    # from sentence_transformers import SentenceTransformer
    # from umap import UMAP
    # # df = pd.read_csv(r"C:\Users\张丽\Desktop\yelp\文本预处理\data\Tree_Service_processed.csv", engine='python')
    # # docs = df.processed_text.to_list()
    # sentence_model = SentenceTransformer(r"D:\Pythonnnn\1resource\all-MiniLM-L6-v2")
    # embeddings = sentence_model.encode(docs, show_progress_bar=True)
    # reduced_embeddings = UMAP(n_neighbors=10, n_components=2, min_dist=0.0, metric='cosine').fit_transform(embeddings)
    # fig=topic_model.visualize_documents(docs,reduced_embeddings=reduced_embeddings)
    # fig.write_html("SERVQUAL.html")

