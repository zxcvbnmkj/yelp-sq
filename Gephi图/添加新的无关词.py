import pandas as pd
import random
import nltk
nltk.download('punkt')

# 读取Tree_Service_processed.csv文件
tree_service_df = pd.read_csv(r"C:\Users\张丽\Desktop\yelp\文本预处理\data\Tree_Service_processed.csv")

# 分词函数
def tokenize_sentence(sentence):
    return nltk.word_tokenize(sentence)

# 对每个句子进行分词
tokenized_sentences = tree_service_df['processed_text'].apply(tokenize_sentence)

# 将分词后的结果展平成词列表
words = [word for sentence_words in tokenized_sentences for word in sentence_words]

# 从词列表中随机选择15个词
random_words = random.sample(words, 15)

# 读取'带-1.csv'文件
original_df = pd.read_csv('带-1.csv')

# 获取已有的Label列表
existing_labels = original_df['Label'].tolist()

# 找出添加的词中没有出现在原始数据中的词
new_words = [word for word in random_words if word not in existing_labels]

# 构建要添加的新数据
new_data = pd.DataFrame({
    'Id': range(len(existing_labels), len(existing_labels) + len(new_words)),
    'Label': new_words,
    'Modularity Class': 99,
    'PageRank': 0.2
})

# 将新数据添加到原始数据中
updated_df = pd.concat([original_df, new_data], ignore_index=True)

# 将更新后的数据写入'带-1.csv'文件
updated_df.to_csv('带非关键词的节点.csv', index=False)
