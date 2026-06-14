import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC


df=pd.read_csv(r"方案1训练集.csv")
df_test=pd.read_csv(r"./测试集/测试集.csv")

# 方案1训练集.csv中的文本已经经过预处理，无需再此处理，注释这段代码
# # 1. 文本预处理函数
# def preprocess_text(text):
#     # 转小写
#     text = text.lower()
#
#     # 去除数字和标点符号
#     text = re.sub(r'[^a-z\s]', '', text)
#
#     # 分词
#     words = nltk.word_tokenize(text)
#
#     # 去除停用词
#     stop_words = set(stopwords.words('english'))
#     words = [word for word in words if word not in stop_words]
#
#     # 词形还原
#     lemmatizer = WordNetLemmatizer()
#     words = [lemmatizer.lemmatize(word) for word in words]
#
#     return ' '.join(words)
#
#
# # 2. 对评论数据进行预处理
# df['processed_text'] = df['review'].apply(preprocess_text)


# 3. TF-IDF提取训练集、测试集的特征
tfidf_vectorizer = TfidfVectorizer(max_features=5000)  # 设置最大特征数
X_train= tfidf_vectorizer.fit_transform(df['processed_text'])

# 错误用法，会把tfidf_vectorizer变成测试集特征，覆盖掉训练集的
# X_test= tfidf_vectorizer.fit_transform(df_test['processed_text'])
# 正确用法：对测试集进行转换（使用训练集上已拟合的词汇表）
X_test = tfidf_vectorizer.transform(df_test['processed_text'])

# 4. 准备情感和维度标签数据
y_train_sen= df['label']
y_train_dim=df["SQdim"]

#创建机器学习模型实例
model = SVC(kernel='linear', C=1.0, random_state=42)

# 训练和预测情感极性
model.fit(X_train, y_train_sen)
y_pred_sen = model.predict(X_test)

# 训练和预测维度
model.fit(X_train, y_train_dim)
y_pred_dim = model.predict(X_test)

# 把预测的情感、维度信息加到df_test中（过滤掉df_test的部分列）
group=["processed_text"]
df_test=df_test[group]
df_test['sentiment_label'] = y_pred_sen
df_test['dim_label'] = y_pred_dim

df_test.to_csv("2方案1预测结果.csv",index=False)