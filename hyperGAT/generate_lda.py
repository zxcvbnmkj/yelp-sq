import argparse
import pickle

import pandas as pd

from utils import clean_str, clean_str_simple_version, show_statisctic, clean_document
from nltk import tokenize
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation



def display_topics(model, feature_names, no_top_words):
	keywords_dic = {}
	for topic_idx, topic in enumerate(model.components_):
		print("Topic %d:" % (topic_idx))
		klist = [feature_names[i] for i in topic.argsort()[:-no_top_words - 1:-1]]
		print(" ".join(klist))
		for k in klist:
			if not k in keywords_dic:
				keywords_dic[k] = []
			keywords_dic[k].append(topic_idx)
	return keywords_dic

def Generate_LDA(dataset):
	doc_sentence_list = []
	df = pd.read_csv(r'C:\Users\张丽\Desktop\yelp\data\类别评论\Tree_Services.csv')
	doc_content_list = df['text'].tolist()
	# 对每个文本进行分句处理
	for doc in doc_content_list:
		doc_sentence_list.append(tokenize.sent_tokenize(clean_str_simple_version(doc, dataset)))

	# Remove the rare words
	doc_content_list = clean_document(doc_sentence_list, dataset)
	
	doc_list = []
	for doc in doc_content_list:
		temp = ''
		for sen in doc:
			temp += (' '.join(sen) + ' ')
		doc_list.append(temp)

	vectorizer = CountVectorizer(stop_words='english',max_df=0.98)
	vector = vectorizer.fit_transform(doc_list)
	feature_names = vectorizer.get_feature_names_out()
	lda = LatentDirichletAllocation(n_components=args.topics,learning_method='online',learning_offset=50.,random_state=0).fit(vector)

	keywords_dic = display_topics(lda, feature_names, args.topn)
	print(len(keywords_dic))
	print(keywords_dic)

	pickle.dump(keywords_dic, open('TreeServices_LDA.p', "wb" ) )


if __name__ == '__main__':
	parser = argparse.ArgumentParser()
	parser.add_argument('--dataset', default='mr', help='dataset name: 20ng/R8/R52/ohsumed/mr')
	parser.add_argument('--topn', type=int, default=10, help='top n keywords')
	parser.add_argument('--topics', type=int,default=9, help='number of topics')
	args = parser.parse_args()
	print(args)

	Generate_LDA(args.dataset)

"""
Topic 0:
tree wa job work great service recommend yard time crew
Topic 1:
fruit beaver tropical stihl javier lemon nv jenes dementia gosnell
Topic 2:
drain orlando veteran metropolitan gail willey drainage thomas sheldon flooring
Topic 3:
kingkiner chad ping keith fireplace economy horticulture byron palo mask
Topic 4:
nick party kid jake activity rich roy bartlett zip yall
Topic 5:
asplundh natural power consistently pa massey gamma human renew http
Topic 6:
wa service lawn company called time said told day come
Topic 7:
corys cory autumn climber farm tenant carney damien branching proved
Topic 8:
juan cary crabgrass jose lee rebecca corey jonathan giroud dane
87
{'tree': [0], 'wa': [0, 6], 'job': [0], 'work': [0], 'great': [0], 'service': [0, 6], 'recommend': [0], 'yard': [0], 'time': [0, 6], 'crew': [0], 'fruit': [1], 'beaver': [1], 'tropical': [1], 'stihl': [1], 'javier': [1], 'lemon': [1], 'nv': [1], 'jenes': [1], 'dementia': [1], 'gosnell': [1], 'drain': [2], 'orlando': [2], 'veteran': [2], 'metropolitan': [2], 'gail': [2], 'willey': [2], 'drainage': [2], 'thomas': [2], 'sheldon': [2], 'flooring': [2], 'kingkiner': [3], 'chad': [3], 'ping': [3], 'keith': [3], 'fireplace': [3], 'economy': [3], 'horticulture': [3], 'byron': [3], 'palo': [3], 'mask': [3], 'nick': [4], 'party': [4], 'kid': [4], 'jake': [4], 'activity': [4], 'rich': [4], 'roy': [4], 'bartlett': [4], 'zip': [4], 'yall': [4], 'asplundh': [5], 'natural': [5], 'power': [5], 'consistently': [5], 'pa': [5], 'massey': [5], 'gamma': [5], 'human': [5], 'renew': [5], 'http': [5], 'lawn': [6], 'company': [6], 'called': [6], 'said': [6], 'told': [6], 'day': [6], 'come': [6], 'corys': [7], 'cory': [7], 'autumn': [7], 'climber': [7], 'farm': [7], 'tenant': [7], 'carney': [7], 'damien': [7], 'branching': [7], 'proved': [7], 'juan': [8], 'cary': [8], 'crabgrass': [8], 'jose': [8], 'lee': [8], 'rebecca': [8], 'corey': [8], 'jonathan': [8], 'giroud': [8], 'dane': [8]}

"""