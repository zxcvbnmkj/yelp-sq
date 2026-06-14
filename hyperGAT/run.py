import argparse
import logging

from utils import  Data
from preprocess import *
from model import *
import random
import warnings


warnings.filterwarnings('ignore') 

def create_logger():
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter(
        '%(asctime)s - %(levelname)s - %(message)s')
    file_handler = logging.FileHandler(
        filename=f"./顺序超边.log")
    file_handler.setFormatter(formatter)
    file_handler.setLevel(logging.INFO)
    logger.addHandler(file_handler)
    return logger
logger = create_logger()

parser = argparse.ArgumentParser()
parser.add_argument('--dataset', default='mr', help='dataset name')
parser.add_argument('--batchSize', type=int, default=16, help='input batch size')
parser.add_argument('--hiddenSize', type=int, default=100, help='hidden state size')
#词向量维度
# parser.add_argument('--initialFeatureSize', type=int, default=300, help='initial size')
parser.add_argument('--initialFeatureSize', type=int, default=25, help='initial size')

parser.add_argument('--epoch', type=int, default=30, help='the number of epochs to train for')
parser.add_argument('--lr', type=float, default=0.005, help='learning rate')
parser.add_argument('--dropout', type=float, default=0.45, help='dropout rate')
parser.add_argument('--lr_dc', type=float, default=0.1, help='learning rate decay rate')
parser.add_argument('--lr_dc_step', type=int, default=3, help='the number of steps after which the learning rate decay')
parser.add_argument('--l2', type=float, default=1e-6, help='l2 penalty')
parser.add_argument('--rand', type=int, default=27, help='rand_seed')
parser.add_argument('--normalization', action='store_true', help='add a normalization layer to the end')
parser.add_argument('--use_LDA',type=bool, default=False, help='use LDA to construct semantic hyperedge')
parser.add_argument('--use_KG',type=bool, default=False, help='use KG to construct semantic hyperedge')
parser.add_argument('--creat_vocab_dic',type=bool, default=False, help='use KG to construct semantic hyperedge')
parser.add_argument('--use_kg_path',type=bool, default=True, help='use KG to construct semantic hyperedge')
parser.add_argument('--topic_num', type=int, default=9)



args = parser.parse_args()
print(args)


SEED = args.rand
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)



def main():
	#读取文件
	doc_content_list, train_data, valid_data,test_data, vocab_dic, max_num_sentence, keywords_dic, class_weights,KG_dataset_relation_pairs = read_file(args.dataset, args.use_LDA,args.use_KG,args.creat_vocab_dic,args.use_kg_path)
	pre_trained_weight = []
	#获取词嵌入文件,为什么要限定mr
	if args.dataset == 'mr':
		# gloveFile = 'data/glove.6B.300d.txt'
		gloveFile=r"D:\Pythonnnn\ABSA-PyTorch-songyouwei\glove.twitter.27B.25d.txt"
		pre_trained_weight = loadGloveModel(gloveFile, vocab_dic, len(vocab_dic)+1)


	#几分类问题
	num_categories =5
	
	train_data = Data(train_data, max_num_sentence, keywords_dic, num_categories, args.use_LDA,args.use_KG,args.topic_num,KG_dataset_relation_pairs)
	valid_data = Data(valid_data, max_num_sentence, keywords_dic, num_categories, args.use_LDA,args.use_KG,args.topic_num,KG_dataset_relation_pairs)
	test_data = Data(test_data, max_num_sentence,  keywords_dic, num_categories, args.use_LDA,args.use_KG,args.topic_num,KG_dataset_relation_pairs)


	model = trans_to_cuda(DocumentGraph(args, pre_trained_weight, class_weights, len(vocab_dic)+1, num_categories))

	for epoch in range(args.epoch):
		logger.info(f'当前是轮数是: {epoch}')
		logger.info('训练集开始...')
		train_model(model, train_data, args,logger=logger)
		logger.info("验证集开始")
		test_model(model, valid_data, args, "valid",logger=logger)
		logger.info('测试集开始')
		test_model(model, test_data, args, 'test',logger=logger)

		

if __name__ == '__main__':

	main()