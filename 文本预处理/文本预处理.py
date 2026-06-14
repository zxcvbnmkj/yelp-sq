import nltk
from nltk.stem import WordNetLemmatizer
import numpy as np
import pandas as pd
import re

# df=pd.read_csv(r"C:\Users\张丽\Desktop\yelp\data\类别评论\Tree_Services.csv")
# df=pd.read_csv(r"C:\Users\张丽\Desktop\yelp\data\类别评论\pet_sitting.csv")
# df=pd.read_csv(r"C:\Users\张丽\Desktop\yelp\data\类别评论\Television_Service_Providers.csv")
df=pd.read_csv(r"C:\Users\张丽\Desktop\yelp\data\类别评论\Transport.csv")


print("初始长度",len(df))

#去重
df=df.drop_duplicates(subset=["text"],inplace=False)
#去空
#只要有一个空值就删除，axis=0表示删除行
df.dropna(axis=0, how='any', subset=None, inplace=True)
def get_wordnet_pos(treebank_tag):
    """
    将词性标注结果映射到WordNet词性
    """
    if treebank_tag.startswith('J'):
        return 'a'  # 形容词
    elif treebank_tag.startswith('V'):
        return 'v'  # 动词
    elif treebank_tag.startswith('N'):
        return 'n'  # 名词
    elif treebank_tag.startswith('R'):
        return 'r'  # 副词
    else:
        return None


from nltk.corpus import stopwords
#使用nltk默认停用词
stop_words = stopwords.words('english')
#.update方法添加停用词，.discard方法去除停用词
# stop_words.update(['.', ',', '"', '?', '%', '!', ':', ';', '(', ')', '[', ']', '{', '}'])

#词性还原
lemmatizer = WordNetLemmatizer()


def preprocess(mytext):
    #英文大写转换为小写
    mytext=mytext.lower()

    #过滤掉特殊字符、标点
    #只保留数字、小写英文字母
    mytext = re.sub("([^\u0030-\u0039\u0061-\u007a ])", '', mytext)
    #只保留小写英文、汉字。过滤掉数字。也会过滤掉表情、颜文字
    # mytext = re.sub("([^\u0061-\u007a\u4e00-\u9fa5])", '', mytext)

    #分词
    tokens = nltk.word_tokenize(mytext)
    #去除停用词
    #原本的句子
    #'big shout out to cecile for helping us load our plywood as we got ready for irma thanks so much'
    #去除停用词
    #['big', 'shout', 'cecile', 'helping', 'us', 'load', 'plywood', 'got', 'ready', 'irma', 'thanks', 'much']
    tokens = [w for w in tokens if not w in stop_words]
    #词性识别
    pos_tags = nltk.pos_tag(tokens)
    lemmatized_tokens = []
    for token, pos in pos_tags:
        #防止us变成u。但是为啥thanks不会去掉s
        if token.endswith("us"):
            lemmatized_token = token
        else:
            wordnet_pos = get_wordnet_pos(pos) or 'n'  # 获取WordNet词性
            #如果在词性还原时，不指定当前单词的词性（即仅传入参数1），那此方法会默认为名词。对于一些加ing、ed的动词或其他词语
            #是不会还原的，无法识别，仅名词还原的效果最好。
            #因此，我们在这指定词性。但是此方法只能识别4-5种固定词性，nltk.pos_tag解析的词性则十分丰富。因此使用了自定义函数get_wordnet_pos
            #进行映射。无法映射的一律则视为名词
            lemmatized_token = lemmatizer.lemmatize(token, pos=wordnet_pos)  # 进行词形还原
        lemmatized_tokens.append(lemmatized_token)
    return ' '.join(lemmatized_tokens)
    #['big', 'shout', 'cecile', 'help', 'u', 'load', 'plywood', 'get', 'ready', 'irma', 'thanks', 'much']

df2 = pd.DataFrame(columns=['processed_text'])
#最后的一版再添加进去
df2["stars"]=df["stars"]
df2["review_id"]=df["review_id"]
df2["business_id"]=df["business_id"]
df2["time"]=df["time"]
df2["user_id"]=df["user_id"]
df2["processed_text"] = df.text.apply(preprocess)

#删去预处理后为空的行
#之前一直删不了空行是因为，空行中存在着''，需要把它替换成np.nan
df2.replace("",np.nan,inplace=True)
df2.dropna(axis=0, how='any', subset=None, inplace=True)
print("处理后长度",len(df2))
# df2.to_csv(r"data/Tree_Service_processed.csv",index=False)
df2.to_csv(r"data/Transport_processed.csv",index=False)


#初始长度 32945
# 处理后长度 30888
#有一些评论同时属于Tree和园艺的店铺类型，所以会有重合