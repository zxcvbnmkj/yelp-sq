import pickle

import pandas as pd

# 读取 c_tf_idf_
with open('c_tf_idf.pkl', 'rb') as f:
    c_tf_idf_ = pickle.load(f)

# 读取 words(17241个，应该是所有单词的编号)
with open('test_words.pkl', 'rb') as f:
    words = pickle.load(f)
#
# print(c_tf_idf_)

# 提取 Topic_0 和 Topic_1 的非零词及其分数
topics_data = {}
for topic_idx in [1]:  # 仅处理前两个主题
    row = c_tf_idf_[topic_idx]
    # 获取非零词的索引和分数
    word_indices = row.indices
    word_scores = row.data
    # 映射到实际单词
    topic_words = [(words[idx], score) for idx, score in zip(word_indices, word_scores)]
    # 按分数降序排序
    topic_words_sorted = sorted(topic_words, key=lambda x: x[1], reverse=True)
    topics_data[f"Topic_{topic_idx}"] = topic_words_sorted

# 转换为 DataFrame（每行一个主题，列是排名前N的词和分数）
max_words_per_topic = max(len(words) for words in topics_data.values())
data = {
    **{
        f"Word_{i+1}": [] for i in range(max_words_per_topic)
    },
    **{
        f"Score_{i+1}": [] for i in range(max_words_per_topic)
    }
}
for topic, word_scores in topics_data.items():
    for i, (word, score) in enumerate(word_scores):
        data[f"Word_{i+1}"].append(word)
        data[f"Score_{i+1}"].append(score)
    # 填充不足部分（如果两个主题的词数不同）
    for j in range(len(word_scores), max_words_per_topic):
        data[f"Word_{j+1}"].append("")
        data[f"Score_{j+1}"].append(0.0)

df = pd.DataFrame(data, index=["Topic_1"])


df.to_csv("topics_0_1_keywords.csv", encoding='utf-8-sig')