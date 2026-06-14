# import itertools
# goal_phrases = ['goal', 'action', 'desire', 'outcome']
#
# # keyword_pairs = list(itertools.permutations(goal_phrases, 2))
# # print(keyword_pairs)
#
#
# keyword_pairs2 = list(itertools.combinations(goal_phrases, 2))
# print(keyword_pairs2)

#1,使用2个for循环。会组合成完全一样的对，比如('goal', 'goal')，需要if key1==key2:continue
#2，itertools.permutations仅仅去掉一样的对，依然存在重复
#3，itertools.combinations完全无重复

# 2：[('goal', 'action'), ('goal', 'desire'), ('goal', 'outcome'), ('action', 'goal'), ('action', 'desire'), ('action', 'outcome'), ('desire', 'goal'), ('desire', 'action'), ('desire', 'outcome'), ('outcome', 'goal'), ('outcome', 'action'), ('outcome', 'desire')]
# 3：[('goal', 'action'), ('goal', 'desire'), ('goal', 'outcome'), ('action', 'desire'), ('action', 'outcome'), ('desire', 'outcome')]


import networkx as nx
import matplotlib.pyplot as plt

# 定义关系对列表
relation_pairs = [
    ("foot", "yard", "PartOf"),
    ("foot", "yard", "AtLocation"),
    ("foot", "yard", "RelatedTo"),
    # 还可以添加更多关系对
]

# 创建一个有向图
G = nx.MultiDiGraph()

# 添加关系对作为图的边
for head, tail, relation in relation_pairs:
    G.add_edge(head, tail, relation=relation)

# 绘制图形
plt.figure(figsize=(8, 6))
pos = nx.spring_layout(G)  # 定义节点位置
nx.draw(G, pos, with_labels=True, node_size=3000, node_color="skyblue", font_size=12, font_weight="bold", arrowsize=20)

# 添加边标签
for u, v, key, data in G.edges(keys=True, data=True):
    edge_label = data['relation']
    x = (pos[u][0] + pos[v][0]) / 2  # 计算标签位置
    y = (pos[u][1] + pos[v][1]) / 2
    plt.text(x, y, edge_label, fontsize=10, ha='center', va='center')

plt.title("Relation Graph")
plt.show()

