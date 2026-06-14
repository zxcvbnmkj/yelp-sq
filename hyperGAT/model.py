from torch.nn import Module, Parameter
import torch.nn.functional as F
from sklearn import metrics

from hyperGAT.Focal_Loss import focal_loss
from layers import *
from tqdm import tqdm

def trans_to_cuda(variable):
    if torch.cuda.is_available():
        # return variable.cuda()
        return variable.cpu()
    else:
        return variable



class HGNN_ATT(nn.Module):
    def __init__(self, input_size, n_hid, output_size, dropout=0.3):
        super(HGNN_ATT, self).__init__()
        self.dropout = dropout
        #第一层卷积
        self.gat1 = HyperGraphAttentionLayerSparse(input_size, n_hid, dropout=self.dropout, alpha=0.2, transfer = False, concat=True)
        #第二层卷积
        self.gat2 = HyperGraphAttentionLayerSparse(n_hid, output_size, dropout=self.dropout, alpha=0.2, transfer = True, concat=False)
        
    def forward(self, x, H):   
        x = self.gat1(x, H)
        x = F.dropout(x, self.dropout, training=self.training)
        x = self.gat2(x, H)

        return x


class DocumentGraph(Module):
    def __init__(self, opt, pre_trained_weight, class_weights, n_node, n_categories):
        super(DocumentGraph, self).__init__()
        self.hidden_size = opt.hiddenSize
        self.n_node = n_node
        self.n_categories = n_categories
        self.batch_size = opt.batchSize
        self.dropout = opt.dropout    
        self.initial_feature = opt.initialFeatureSize
        self.normalization = opt.normalization
        self.dataset = opt.dataset


        self.embedding = nn.Embedding(self.n_node+1, self.initial_feature, padding_idx=0)
        self.layer_normH = nn.LayerNorm(self.hidden_size, eps=1e-6)
        if self.normalization:
            self.layer_normC = nn.LayerNorm(self.n_categories, eps=1e-6)

        self.prediction_transform = nn.Linear(self.hidden_size, self.n_categories, bias=True)  

        self.reset_parameters()

        if opt.dataset == 'mr':
            pre_trained_weight = torch.FloatTensor(pre_trained_weight)
            self.embedding = nn.Embedding.from_pretrained(pre_trained_weight, freeze = False, padding_idx = 0)

        self.hgnn = HGNN_ATT(self.initial_feature, self.initial_feature, self.hidden_size, dropout = self.dropout)

        self.class_weights = class_weights
        print(self.class_weights)
        #[0.2,0.2,0.2,0.2,0.2]是各类权重平等。
        self.class_weights=[0.2,0.23,0.25,0.23,0.09]
        # self.loss_function = nn.CrossEntropyLoss(weight = trans_to_cuda(torch.Tensor(self.class_weights).float()))
        self.loss_function =focal_loss(alpha=self.class_weights,num_classes=self.n_categories)
        self.optimizer = torch.optim.Adam(self.parameters(), lr=opt.lr, weight_decay=opt.l2)
        self.scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer, step_size=opt.lr_dc_step, gamma=opt.lr_dc)
        
        
    #模型参数初始化
    def reset_parameters(self):
        stdv = 1.0 / math.sqrt(self.hidden_size)
        for weight in self.parameters():
            weight.data.uniform_(-stdv, stdv)
        
    #计算每个节点的预测得分。首先根据节点的特征和节点掩码计算加权平均值，然后通过全连接层和归一化层（如果启用）得到最终的预测得分。
    def compute_scores(self, inputs, node_masks):
        #使用掩码进行数据增强
        hidden = inputs * node_masks.view(node_masks.shape[0], -1, 1).float()
        b = torch.sum(hidden * node_masks.view(node_masks.shape[0], -1, 1).float(),-2)/torch.sum(node_masks,-1).repeat(hidden.shape[2],1).transpose(0,1)          
        b = self.layer_normH(b)           
        b = self.prediction_transform(b)

        pred = b

        if self.normalization:
            pred = self.layer_normC(b)
        
        return pred

    def forward(self, inputs, HT):
        
        hidden = self.embedding(inputs)
        #开始图卷积
        nodes = self.hgnn(hidden, HT)
        return nodes


def forward(model, alias_inputs, HT, items, targets, node_masks):

    alias_inputs = trans_to_cuda(torch.Tensor(alias_inputs).long())
    items = trans_to_cuda(torch.Tensor(items).long())
    HT = trans_to_cuda(torch.Tensor(HT).float())
    node_masks = trans_to_cuda(torch.Tensor(node_masks).float())

    node = model(items, HT)
    get = lambda i: node[i][alias_inputs[i]]
    seq_hidden = torch.stack([get(i) for i in torch.arange(len(alias_inputs)).long()])
    return targets, model.compute_scores(seq_hidden, node_masks)


def train_model(model, train_data, opt,logger=None):
    train_pred = []
    train_labels = []
    model.scheduler.step()
    model.train()
    total_loss = 0.0#【【0，1，2，3，4】，【5，6，7，8，9】，【11，12】】
    slices = train_data.generate_batch(opt.batchSize, True)
    #step是批数.因为slices是二维列表slices[step]=【0，1，2，3，4】
    for step in tqdm(range(len(slices)), total=len(slices), ncols=70, leave=False, unit='b'):
        i = slices[step]
        alias_inputs, HT, items, targets, node_masks = train_data.get_slice(i)
        model.optimizer.zero_grad()
        #这里使用的是函数forward，而非类中的
        targets, scores = forward(model, alias_inputs, HT, items, targets, node_masks)
        targets = trans_to_cuda(torch.Tensor(targets).long())
        loss = model.loss_function(scores, targets)
        loss.backward()
        model.optimizer.step()
        total_loss += loss

        pre_indices = scores.topk(1)[1]
        train_labels += list(targets)
        train_pred += list(trans_to_cuda(pre_indices).detach().numpy())

    logger.info('Loss:\t%.4f' % (total_loss))
    logger.info(metrics.classification_report(train_labels, train_pred, digits=4))




def test_model(model, test_data, opt, mode='valid',logger=None):
    model.eval()

    test_pred = []
    test_labels = []
    #测试集顺序无需打乱。训练集样本打乱了
    slices = test_data.generate_batch(10, False)
    for step in tqdm(range(len(slices)), total=len(slices), ncols=70, leave=False, unit='b'):
        i = slices[step]
        alias_inputs, HT, items, targets, node_masks = test_data.get_slice(i)
        targets, scores = forward(model, alias_inputs, HT, items, targets, node_masks)
        pre_indices = scores.topk(1)[1]
        test_labels += list(targets)
        test_pred += list(trans_to_cuda(pre_indices).detach().numpy())

    details = metrics.classification_report(test_labels, test_pred, digits=4)
    #返回计数 (normalize=False)。
    acc = metrics.accuracy_score(test_labels, test_pred)
    logger.info(metrics.classification_report(test_labels, test_pred, digits=4))
    #此处汇报宏平均和微平均
    # print("Macro average Test Precision, Recall and F1-Score...")
    # print(metrics.precision_recall_fscore_support(test_labels, test_pred, average='macro'))
    # print("Micro average Test Precision, Recall and F1-Score...")
    # print(metrics.precision_recall_fscore_support(test_labels, test_pred, average='micro'))
