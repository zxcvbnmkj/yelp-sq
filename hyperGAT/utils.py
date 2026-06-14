import scipy.sparse as sp
from nltk.corpus import stopwords
from collections import Counter
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from gensim.utils import *

from hyperGAT.conceptnet_edge.conceptnet_base import ConceptNetTokenizer


def clean_str(string):
    """
    Tokenization/string cleaning for all datasets except for SST.
    Original taken from https://github.com/yoonkim/CNN_sentence/blob/master/process_data.py
    """
    string = re.sub(r"[^A-Za-z0-9(),!?\'\`]", " ", string)
    string = re.sub(r"\'s", " \'s", string)
    string = re.sub(r"\'ve", " \'ve", string)
    string = re.sub(r"n\'t", " n\'t", string)
    string = re.sub(r"\'re", " \'re", string)
    string = re.sub(r"\'d", " \'d", string)
    string = re.sub(r"\'ll", " \'ll", string)
    string = re.sub(r",", " , ", string)
    string = re.sub(r"!", " ! ", string)
    string = re.sub(r"\(", " \( ", string)
    string = re.sub(r"\)", " \) ", string)
    string = re.sub(r"\?", " \? ", string)
    string = re.sub(r"\s{2,}", " ", string)
    return string.strip().lower()


def clean_str_simple_version(string, dataset):

    string = re.sub(r"\\", "", string)
    string = re.sub(r"\'", "", string)
    string = re.sub(r"\"", "", string)
    return string.strip().lower()


def show_statisctic(clean_docs):
    min_len = 10000
    aver_len = 0
    max_len = 0 
    num_sentence = sum([len(i) for i in clean_docs])
    ave_num_sentence = num_sentence*1.0/len(clean_docs)

    for doc in clean_docs:
        for sentence in doc:
            temp = sentence
            aver_len = aver_len + len(temp)

            if len(temp) < min_len:
                min_len = len(temp)
            if len(temp) > max_len:
                max_len = len(temp)

    aver_len = 1.0 * aver_len / num_sentence

    print('min_len_of_sentence : ' + str(min_len))
    print('max_len_of_sentence : ' + str(max_len))
    print('min_num_of_sentence : ' + str(min([len(i) for i in clean_docs])))
    print('max_num_of_sentence : ' + str(max([len(i) for i in clean_docs])))
    print('average_len_of_sentence: ' + str(aver_len))
    print('average_num_of_sentence: ' + str(ave_num_sentence))
    print('Total_num_of_sentence : ' + str(num_sentence))

    return max([len(i) for i in clean_docs])


def clean_document(doc_sentence_list, dataset):

    stop_words = stopwords.words('english')
    stop_words = set(stop_words)
    stemmer = WordNetLemmatizer()

    word_freq = Counter()

    for doc_sentences in doc_sentence_list:
        for sentence in doc_sentences:
            temp = word_tokenize(clean_str(sentence))
            temp = ' '.join([stemmer.lemmatize(word) for word in temp])

            words = temp.split()
            for word in words:
                word_freq[word] += 1

    highbar = word_freq.most_common(10)[-1][1]
    clean_docs = []
    for doc_sentences in doc_sentence_list:
        clean_doc = []
        count_num = 0
        for sentence in doc_sentences:
            temp = word_tokenize(clean_str(sentence))
            temp = ' '.join([stemmer.lemmatize(word) for word in temp])

            words = temp.split()
            doc_words = []
            for word in words:
                if dataset == 'mr':
                    if not word in stop_words:
                        doc_words.append(word)
                elif (word not in stop_words) and (word_freq[word] >= 5) and (word_freq[word] < highbar):
                    doc_words.append(word)

            clean_doc.append(doc_words)
            count_num += len(doc_words)

            if dataset == '20ng' and count_num > 2000:
                break
            
        clean_docs.append(clean_doc)

    return clean_docs

#使用random来分割数据集
def split_validation(train_set, valid_portion, SEED):
    np.random.seed(SEED)

    train_set_x = [i for i,j in train_set]
    train_set_y = [j for i,j in train_set]

    if valid_portion == 0.0:
        return (train_set_x, train_set_y)

    n_samples = len(train_set_x)
    sidx = np.arange(n_samples, dtype='int32')
    np.random.shuffle(sidx)
    n_train = int(np.round(n_samples * (1. - valid_portion)))
    valid_set_x = [train_set_x[s] for s in sidx[n_train:]]
    valid_set_y = [train_set_y[s] for s in sidx[n_train:]]
    train_set_x = [train_set_x[s] for s in sidx[:n_train]]
    train_set_y = [train_set_y[s] for s in sidx[:n_train]]

    return (train_set_x, train_set_y), (valid_set_x, valid_set_y)



class Data():
    def __init__(self, data, max_num_sentence, keywords_dic, num_categories, LDA = True,KG=False,topic_num=9,KG_dataset_relation_pairs=None):
        #data是一个长度为2的元组。data[0]存储文本的ids，datap[1]存储标签
        self.inputs = data[0]
        #inputs是一个三维列表，第一维是整个数据集的样本数，第二个是句子，第三个是单词的ids
        self.length = len(self.inputs)
        self.targets = np.asarray(data[1])
        self.keywords = keywords_dic
        self.LDA = LDA
        self.KG=KG
        self.num_categories = num_categories
        self.topic_num=topic_num
        self.kg_num=6
        self.KG_dataset_relation_pairs=KG_dataset_relation_pairs

    def generate_batch(self, batch_size, shuffle =True):
        #开启shuffle，来保证
        if shuffle:
            #创建一个和样本总数一样大的随机数array
            shuffled_arg = np.arange(self.length)
            np.random.shuffle(shuffled_arg)
            # self.inputs = self.inputs[shuffled_arg]
            self.inputs = [self.inputs[i] for i in shuffled_arg]
            self.targets = self.targets[shuffled_arg]

        n_batch = int(self.length / batch_size)
        if self.length % batch_size != 0:
            n_batch += 1
        slices = np.split(np.arange(n_batch * batch_size), n_batch)
        slices[-1] = slices[-1][:(self.length - batch_size * (n_batch - 1))]
        return slices

    #iList是批次中的样本编号（是连续的）
    def get_slice(self, iList):
        #ilist:[1,2,3,4]
        # inputs, targets = self.inputs[iList], self.targets[iList]
        inputs = [self.inputs[i] for i in iList]
        targets = [self.targets[i] for i in iList]
        items, n_node, HT, alias_inputs, node_masks, node_dic = [], [], [], [], [], []
        #inputs是三维列表，u_input是二维列表，每一句话放在了一个列表中
        #将u_input的子列表展开为一个一维列表 temp_s，然后对其进行去重，得到 temp_l
        for u_input in inputs:
            temp_s = []
            for s in u_input:
                temp_s += s
            #去重。如果句子中一个单词出现2+次，仅记录一个节点
            temp_l = list(set(temp_s))
            #temp_dic是temp_l的索引，从0开始。temp_l=[9,525,20....]，temp_dic就是{9:0,525:1....}。每一个样本的节点编号都从0开始
            temp_dic = {temp_l[i]: i for i in range(len(temp_l))}
            #节点是一个二维向量，第一维是样本数，第二维是去重之后的单词新编号
            n_node.append(temp_l)
            #这是未去重但使用了新编号的
            alias_inputs.append([temp_dic[i] for i in temp_s])
            #所有样本的节点编号。node_dic是一个列表，里面是元素是字典
            node_dic.append(temp_dic)

        #计算节点和边的最大数量
        max_n_node = np.max([len(i) for i in n_node])
        #因为一句话就是一个超边，所以计算input中有几个句子
        num_edge = [len(i) for i in inputs]

        #每一句话的超边都加上LDA的分类数？？
        if self.LDA==False:
            self.topic_num=0

        if self.KG==False:
            self.kg_num=0

        num_edge = [i + self.kg_num+self.topic_num for i in num_edge]

        #最大边数
        max_n_edge = max(num_edge)

        #最长句子长度
        max_se_len = max([len(i) for i in alias_inputs])

        for idx in range(len(inputs)):
            #取出一个样本
            u_input = inputs[idx]
            #取出该样本的节点对应的列表
            node = n_node[idx]
            #(max_n_node - len(node)是需要填充的长度，然后把这一部分全设置为0
            items.append(node + (max_n_node - len(node)) * [0])
            #行，列，值
            rows = []
            cols = []
            vals = []

            #在循环中对每个输入进行处理，构建了稀疏邻接矩阵
            #s是每个句子
            for s in range(len(u_input)):
                #i是每个词语
                for i in np.arange(len(u_input[s])):
                    #u_input[s][i]是二维列表中寻找值的方法，锁定了单个词语
                    if u_input[s][i] == 0:
                        continue
                    #[40, 63, 47, 35, 10, 48, 82, 17, 12, 36, 77, 76, 75, 31, 36, 51, 0, 25, 24, 13, 32, 5, 37, 28, 83, 12, 76, 58, 63, 47, 78, 72, 54, 26, 3, 55, 67, 44, 85, 7, 71, 64, 67, 60, 46, 47, 57, 47, 43, 8, 18, 3, 29, 27, 3, 73, 49, 22, 30, 50, 42, 31, 47, 21, 74, 66, 81, 9, 23, 92, 88, 3, 1, 93, 34, 69, 56, 38, 47, 6, 70, 79, 15, 2, 47, 39, 4, 80, 86, 33, 53, 19, 42, 47, 65, 14, 3, 90, 53, 80, 41, 63, 47, 35, 61, 11, 3, 89, 59, 91, 68, 73, 62, 84, 5, 87, 20, 16, 45, 52]。输入的节点编号表示法，列表长度99，其中是0到98数字均出现了
                    rows.append(node_dic[idx][u_input[s][i]])
                    #构造边。s是句子的编号
                    cols.append(s)
                    #边存在则为1
                    vals.append(1.0)

            if len(cols) == 0:
                s = 0
            else:
                s = max(cols) + 1

            if self.LDA:
                #i是指该样本中节点的ids。【ids是一直没有改变过的，只是构造节点时去重了，并存储了每个样本的节点编号】
                for i in node:
                    #self.keywords就是preprocess中的keywords_dic变量。里面是ids:[主题编号]
                    #如果节点对应的单词有无在键值对的key中
                    if i in self.keywords:
                        #取出节点i对应的主题。可能是2+个主题。temp是一个列表
                        temp = self.keywords[i]
                        #node_dic是列表,ids负责找到其中的样本对应的node字典，i则是取出该节点在样本中对应的编号来（每个样本都从0起始）
                        #若temp等于[0,6]即这个单词同时属于0和6两个主题。此时只有边是要变化的，节点和值都不用变化，所以只需要复制
                        rows += [node_dic[idx][i]]*len(temp)
                        cols += [topic + s for topic in temp]
                        #*len(temp)表示把[1.0]复制几份
                        vals += [1.0]*len(temp)
            if self.KG:
                for i in node:
                    # self.keywords就是preprocess中的keywords_dic变量。里面是ids:[主题编号]
                    # 如果节点对应的单词有无在键值对的key中
                    if i in self.KG_dataset_relation_pairs[idx]:
                        # 取出节点i对应的主题。可能是2+个主题
                        temp = self.KG_dataset_relation_pairs[idx][i]
                        # node_dic是列表,ids负责找到其中的样本对应的node字典，i则是取出该节点在样本中对应的编号来（每个样本都从0起始）
                        rows += [node_dic[idx][i]] * len(temp)
                        cols += [r + s+self.kg_num for r in temp]
                        vals += [1.0] * len(temp)
                                
            #创建一个稀疏矩阵，vals 是非零元素的值，(rows, cols) 是这些值对应的行列索引
            u_H = sp.coo_matrix((vals, (rows, cols)), shape=(max_n_node, max_n_edge))
            #将稀疏矩阵 u_H 转置为稠密矩阵，并将其添加到 HT 列表中。
            HT.append(np.asarray(u_H.T.todense()))
            
            alias_inputs[idx] = [j for j in range(max_n_node)]
            #节点掩码
            node_masks.append([1 for j in node] + (max_n_node - len(node)) * [0])


        return alias_inputs, HT, items, targets, node_masks
