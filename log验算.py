# import pandas as pd
# from sklearn.feature_extraction.text import CountVectorizer
#
# # 加载原始语料库
# df_corpus = pd.read_csv(r"C:\Users\张丽\Desktop\yelp\文本预处理\data\Tree_Service_processed.csv", engine='python')
# corpus = df_corpus['processed_text'].tolist()  # 假设列名为 processed_text
#
# # 加载 BERTopic 输出的文档-主题映射
# df_topics = pd.read_csv(r"C:\Users\张丽\Desktop\yelp\tree_topics\document_info_42_10.csv")
# topic0_docs = df_topics[df_topics['Topic'] == 0]['Document'].tolist()  # 主题0的文档
#
#
# # 使用 CountVectorizer 统计主题0中 "call" 的词频
# vectorizer = CountVectorizer(vocabulary=["call"])  # 仅针对 "call" 统计
# X_topic0 = vectorizer.fit_transform([doc for doc in corpus if doc in topic0_docs])
# TF_tz = X_topic0.sum()  # "call" 在主题0的词频
# print(f"TF_{{t,z}} (call 在主题0的词频): {TF_tz}")
#
#
# X_global = vectorizer.fit_transform(corpus)
# TF_t = X_global.sum()  # "call" 在整个语料库的总词频
# print(f"TF_t (call 的总词频): {TF_t}")
#
#
# # 计算主题0中每篇文档的单词数
# topic0_word_counts = [len(doc.split()) for doc in corpus if doc in topic0_docs]
# A_z = sum(topic0_word_counts) / len(topic0_word_counts)  # 平均单词数
# print(f"A_z (主题0的平均单词数): {A_z}")
#
#
# import numpy as np
#
# # 等于15
# c_tf_idf = 0.3972
# calculated_log = np.log(1 + A_z / TF_t)  # 自然对数
# calculated_c_tf_idf = TF_tz * calculated_log
# print(f"验证 c-TF-IDF 计算值: {calculated_c_tf_idf}")
#
#
import re
from typing import List, Tuple, Mapping

import numpy as np
import pandas as pd
from bertopic import BERTopic
from bertopic.vectorizers import ClassTfidfTransformer
from sklearn.feature_extraction.text import CountVectorizer


def _preprocess_text(documents: np.ndarray) -> List[str]:
    """ Basic preprocessing of text

    Steps:
        * Replace \n and \t with whitespace
        * Only keep alpha-numerical characters
    """
    cleaned_documents = [doc.replace("\n", " ") for doc in documents]
    cleaned_documents = [doc.replace("\t", " ") for doc in cleaned_documents]
    cleaned_documents = [re.sub(r'[^A-Za-z0-9 ]+', '', doc) for doc in cleaned_documents]
    cleaned_documents = [doc if doc != "" else "emptydoc" for doc in cleaned_documents]
    return cleaned_documents
def _c_tf_idf(documents_per_topic: pd.DataFrame,
              fit: bool = True,
              partial_fit: bool = False):
    documents = _preprocess_text(documents_per_topic.Document.values)
    vectorizer_model =CountVectorizer(ngram_range=(1, 1))

    vectorizer_model.fit(documents)
    X = vectorizer_model.transform(documents)

    words = vectorizer_model.get_feature_names_out()

    # topic_model = BERTopic.load("./tree_topics/topic_model_save_42_10")

    # # 默认不启用加权（所有词乘数为 1）
    multiplier = None

    ctfidf_model =ClassTfidfTransformer()

    # test_ctfidf_model = topic_model.ctfidf_model.fit(X, multiplier=multiplier)
    test_ctfidf_model = ctfidf_model.fit(X, multiplier=multiplier)

    c_tf_idf = test_ctfidf_model.transform(X)

    return c_tf_idf, words

def _top_n_idx_sparse(matrix, n: int) -> np.ndarray:

    indices = []
    for le, ri in zip(matrix.indptr[:-1], matrix.indptr[1:]):
        n_row_pick = min(n, ri - le)
        values = matrix.indices[le + np.argpartition(matrix.data[le:ri], -n_row_pick)[-n_row_pick:]]
        values = [values[index] if len(values) >= index + 1 else None for index in range(n)]
        indices.append(values)
    return np.array(indices)

def _top_n_values_sparse(matrix, indices: np.ndarray) -> np.ndarray:
    top_values = []
    for row, values in enumerate(indices):
        scores = np.array([matrix[row, value] if value is not None else 0 for value in values])
        top_values.append(scores)
    return np.array(top_values)

def _extract_words_per_topic(words: List[str],
                             documents: pd.DataFrame,
                             c_tf_idf= None,
                             calculate_aspects: bool = True,representation_model=None) -> Mapping[str,
                                                                        List[Tuple[str, float]]]:

    top_n_words=10
    labels = sorted(list(documents.Topic.unique()))
    labels = [int(label) for label in labels]

    # Get at least the top 30 indices and values per row in a sparse c-TF-IDF matrix
    # 从 稀疏的 c-TF-IDF 矩阵 中提取每个主题（即矩阵的每一行）的前 N 个最重要的关键词及其对应的权重分数
    top_n_words = max(top_n_words, 30)
    indices =_top_n_idx_sparse(c_tf_idf, top_n_words)
    scores = _top_n_values_sparse(c_tf_idf, indices)
    sorted_indices = np.argsort(scores, 1)
    indices = np.take_along_axis(indices, sorted_indices, axis=1)
    scores = np.take_along_axis(scores, sorted_indices, axis=1)

    # Get top 30 words per topic based on c-TF-IDF score
    topics = {label: [(words[word_index], score)
                      if word_index is not None and score > 0
                      else ("", 0.00001)
                      for word_index, score in zip(indices[index][::-1], scores[index][::-1])
                      ]
              for index, label in enumerate(labels)}

    representation_model = KeyBERTInspired()
    topic_model = BERTopic.load("./tree_topics/topic_model_save_42_10")

    topics = representation_model.extract_topics(topic_model,documents, c_tf_idf, topics)

    topics = {label: values[:top_n_words] for label, values in topics.items()}

    return topics

from bertopic.representation import KeyBERTInspired



documents = pd.read_csv(r"C:\Users\张丽\Desktop\yelp\tree_topics\document_info_42_10.csv")
documents_per_topic = documents.groupby(['Topic'], as_index=False).agg({'Document': ' '.join})
# print(documents_per_topic)
c_tf_idf_, words = _c_tf_idf(documents_per_topic)
# print(c_tf_idf_)
# print(words)
topic_representations_ = _extract_words_per_topic(words, documents,c_tf_idf_)
print(topic_representations_)
import pickle

# 存储 c_tf_idf_
# with open('c_tf_idf.pkl', 'wb') as f:
#     pickle.dump(c_tf_idf_, f)
#
# # 存储 words
# with open('test_words.pkl', 'wb') as f:
#     pickle.dump(words, f)