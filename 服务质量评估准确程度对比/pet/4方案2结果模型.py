"""
集成算法使用RSM（Random Subspace Method，随机子空间方法），以随机树（Random Tree）模型作为子分类器
"""
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier, BaggingClassifier
from sklearn.tree import DecisionTreeClassifier

df=pd.read_csv(r"方案1训练集.csv")
df_test=pd.read_csv(r"./测试集/测试集.csv")
tfidf_vectorizer = TfidfVectorizer(max_features=5000)  # 设置最大特征数
X_train= tfidf_vectorizer.fit_transform(df['processed_text'])

# 错误用法，会把tfidf_vectorizer变成测试集特征，覆盖掉训练集的
# X_test= tfidf_vectorizer.fit_transform(df_test['processed_text'])
# 正确用法：对测试集进行转换（使用训练集上已拟合的词汇表）
X_test = tfidf_vectorizer.transform(df_test['processed_text'])

# 4. 准备情感和维度标签数据
y_train_sen= df['stars']


# 尽量采取sklearn中有的方法
# 3. 创建随机树分类器的集成模型（通过 BaggingClassifier）
# 使用 DecisionTreeClassifier 作为基分类器[以DT代替RT]
base_classifier = DecisionTreeClassifier(random_state=42)
# 使用 BaggingClassifier 来模拟 RSM（Random Subspace Method）
model = BaggingClassifier(estimator=base_classifier, n_estimators=50, random_state=42)

# 训练和预测情感极性
model.fit(X_train, y_train_sen)
y_pred_sen = model.predict(X_test)



# 把预测的情感、维度信息加到df_test中（过滤掉df_test的部分列）
group=["processed_text"]
df_test=df_test[group]
df_test['sentiment_label'] = y_pred_sen


df_test.to_csv("4方案2预测结果.csv",index=False)