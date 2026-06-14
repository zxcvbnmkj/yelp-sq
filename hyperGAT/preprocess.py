import json

import pandas as pd
from sklearn.model_selection import train_test_split

from hyperGAT.conceptnet_edge.conceptnet_base import ConceptNetTokenizer
from utils import show_statisctic, clean_document, clean_str_simple_version
from collections import Counter
import numpy as np
import pickle
from nltk import tokenize
from sklearn.utils.class_weight import compute_class_weight

def normalize_weights(weights):
    min_val = np.min(weights)
    max_val = np.max(weights)
    normalized_weights = (weights - min_val) / (max_val - min_val)
    return normalized_weights



def read_file(dataset, LDA=True,KG=False,creat_vocab_dic=True,use_kg_path=False):
	#读取文档中所有内容+按照句子分割文本，将一个文本用二维列表存储
	doc_sentence_list = []
	df = pd.read_csv(r'C:\Users\张丽\Desktop\yelp\data\类别评论\Tree_Services.csv')
	# df=df[:20]
	doc_content_list_original = df['text'].tolist()
	# 对每个文本进行分句处理
	for doc in doc_content_list_original:
		doc_sentence_list.append(tokenize.sent_tokenize(clean_str_simple_version(doc, dataset)))

	#去除停用词，词还原，词频统计。处理后的doc_content_list是三维列表。样本-->句子-->单词。原本它与直接从df中读取的doc_content_list_original
	#名字相同。会把它覆盖
	doc_content_list = clean_document(doc_sentence_list, dataset)

	max_num_sentence = show_statisctic(doc_content_list)

	labels = df['stars'].tolist()
	#标签映射
	labels = np.array(labels)-1
	# list_original = [(content, label) for content, label in zip(doc_content_list, labels)]


	if creat_vocab_dic:
		print("正在创建vocab_dic文件")
		word_freq = Counter()
		word_set = set()
		for doc_words in doc_content_list:
			for words in doc_words:
				for word in words:
					#所有出现过的单词的“集合”
					word_set.add(word)
					#单词频率，索引是单词，输出是评率
					word_freq[word] += 1
		#为每个单词创造编号
		vocab_dic = {}
		for i in word_set:
			vocab_dic[i] = len(vocab_dic) + 1
		with open('vocab_dic.json', 'w') as json_file:
			json.dump(vocab_dic, json_file)
	else:
		print("正在加载vocab_dic文件")
		with open('vocab_dic.json', 'r') as json_file:
			vocab_dic = json.load(json_file)


	doc_list=[]
	#把文本转换为ids，把标签进行映射
	for doc in doc_content_list:
		temp_doc = []
		for sentence in doc:
			temp = []
			for word in sentence:
				temp.append(vocab_dic[word])
			temp_doc.append(temp)
		doc_list.append(temp_doc)

	#这两个都是列表且长度相同，把它们合并为长度为2的元组。不能把它输入train_test_split中，然后参数2写labels，会显示长度不匹配
	# datas=(doc_list,labels)


	#按照8：1：1的比例分割为训练集、验证集、测试集。首先按8：2的比例分割出训练集和验证_测试集。再按1：1的比例拆分验证集、测试集
	#输入的doc_train_list是整体的数据，也包括标签
	X_train, X_valid_test,y_train,y_valid_test = train_test_split(doc_list, labels, test_size=0.20, random_state=0)
	X_valid, X_test, y_valid, y_test = train_test_split(X_valid_test, y_valid_test, test_size=0.5, random_state=0)


	keywords_dic = {}
	if LDA:
		keywords_dic_original = pickle.load(open('TreeServices_LDA.p', "rb" ))
		# print(keywords_dic_original)
		#这里表示该单词属于哪一个类别
		#{'tree': [0], 'wa': [0, 6], 'job': [0], 'work': [0], 'great': [0], 'service': [0, 6], 'recommend': [0], 'yard': [0], 'time': [0, 6], 'crew': [0], 'fruit': [1], 'beaver': [1], 'tropical': [1], 'stihl': [1], 'javier': [1], 'lemon': [1], 'nv': [1], 'jenes': [1], 'dementia': [1], 'gosnell': [1], 'drain': [2], 'orlando': [2], 'veteran': [2], 'metropolitan': [2], 'gail': [2], 'willey': [2], 'drainage': [2], 'thomas': [2], 'sheldon': [2], 'flooring': [2], 'kingkiner': [3], 'chad': [3], 'ping': [3], 'keith': [3], 'fireplace': [3], 'economy': [3], 'horticulture': [3], 'byron': [3], 'palo': [3], 'mask': [3], 'nick': [4], 'party': [4], 'kid': [4], 'jake': [4], 'activity': [4], 'rich': [4], 'roy': [4], 'bartlett': [4], 'zip': [4], 'yall': [4], 'asplundh': [5], 'natural': [5], 'power': [5], 'consistently': [5], 'pa': [5], 'massey': [5], 'gamma': [5], 'human': [5], 'renew': [5], 'http': [5], 'lawn': [6], 'company': [6], 'called': [6], 'said': [6], 'told': [6], 'day': [6], 'come': [6], 'corys': [7], 'cory': [7], 'autumn': [7], 'climber': [7], 'farm': [7], 'tenant': [7], 'carney': [7], 'damien': [7], 'branching': [7], 'proved': [7], 'juan': [8], 'cary': [8], 'crabgrass': [8], 'jose': [8], 'lee': [8], 'rebecca': [8], 'corey': [8], 'jonathan': [8], 'giroud': [8], 'dane': [8]}
		for i in keywords_dic_original:
			if i in vocab_dic:
				keywords_dic[vocab_dic[i]] = keywords_dic_original[i]
		print(keywords_dic)
		#该ids属于哪一个类别
		#{2930: [0], 312: [0], 1264: [0], 2156: [0, 6], 1375: [0], 4621: [0], 1283: [0, 6], 3259: [0], 2678: [1], 950: [1], 4767: [1], 2022: [1], 4103: [1], 1570: [1], 844: [1], 366: [1], 4502: [1], 1042: [2], 309: [2], 2639: [2], 3521: [2], 4539: [2], 1974: [2], 3457: [2], 3029: [2], 2968: [2], 3218: [3], 2834: [3], 1516: [3], 776: [3], 2842: [3], 75: [3], 233: [3], 2760: [3], 708: [3], 109: [3], 3450: [4], 4322: [4], 184: [4], 3951: [4], 2612: [4], 2654: [4], 1703: [4], 4395: [4], 101: [4], 4485: [4], 1262: [5], 2843: [5], 4027: [5], 2093: [5], 1825: [5], 1845: [5], 2743: [5], 982: [5], 1116: [5], 2922: [5], 4420: [6], 3650: [6], 2443: [6], 2807: [6], 2046: [6], 892: [6], 2138: [6], 4639: [7], 3158: [7], 3668: [7], 489: [7], 2063: [7], 3217: [7], 3122: [7], 3284: [7], 1940: [7], 653: [7], 842: [8], 3319: [8], 2311: [8], 2521: [8], 1102: [8], 4592: [8], 4749: [8], 2577: [8], 2965: [8], 2380: [8]}

	if KG:
		if use_kg_path:
			with open('dataset_relation_pairs.pkl', 'rb') as f:
				dataset_relation_pairs = pickle.load(f)
		else:
			dataset_relation_pairs=[]
			cnt = ConceptNetTokenizer(ngram=1, return_words=20)
			for doc_content in doc_content_list_original:
				#一维列表，元素是三元组，其中头尾节点转换为了ids
				relation_pairs=cnt.affordance_parse(doc_content,vocab_dic)
				#二维列表
				dataset_relation_pairs.append(relation_pairs)
				with open('dataset_relation_pairs.pkl', 'wb') as f:
					pickle.dump(dataset_relation_pairs, f)


	# class_weights = compute_class_weight(class_weight='balanced', classes=np.unique(labels), y=labels)
	#该函数compute_class_weight输出的权重是[ 0.76255949  5.28205128 12.01666667  4.08498584  0.31532911]
	# normalized_weights = normalize_weights(class_weights)
	#正则化后的权重是: [0.03822045 0.42445764 1.         0.32215605 0.        ]
	#有一类权重会很小，设置接近于0.此时这种求权重方法不可用
	# print("正则化后的权重是:",normalized_weights)
	class_weights=None
	#读取的原始文本，训练集、验证集、测试集。
	return doc_content_list, (X_train,y_train), (X_valid,y_valid),(X_test,y_test), vocab_dic, max_num_sentence, keywords_dic, class_weights,dataset_relation_pairs


def loadGloveModel(gloveFile, vocab_dic, matrix_len):
	print("Loading Glove Model")
	f = open(gloveFile,'r',encoding='utf-8')
	gloveModel = {}
	glove_embedding_dimension = 0
	for line in f:
		splitLine = line.split()
		word = splitLine[0]
		glove_embedding_dimension = len(splitLine[1:])
		embedding = np.array([float(val) for val in splitLine[1:]])
		gloveModel[word] = embedding
	
	words_found = 0
	weights_matrix = np.zeros((matrix_len, glove_embedding_dimension))
	weights_matrix[0] = np.zeros((glove_embedding_dimension, ))
	
	for word in vocab_dic:
		if word in gloveModel:
			weights_matrix[vocab_dic[word]] = gloveModel[word]
			words_found += 1
		else:
			weights_matrix[vocab_dic[word]] = gloveModel['the']

	print("Total ", len(vocab_dic), " words")
	print("Done.",words_found," words loaded from", gloveFile)

	return weights_matrix
