import scipy.sparse as sp
"""这个函数的第一个参数是一个元组 (vals, (rows, cols))，
其中 vals 是一个包含非零元素值的列表，(rows, cols) 是一个元组，其中包含了两个列表，
分别表示非零元素的行索引和列索引。"""
rows = [0, 1, 2, 0, 1, 3]
cols = [0, 1, 2, 3, 3, 4]
vals = [1, 2, 3, 4, 5, 6]

#这是稀疏矩阵的创造方式，只需要给出有值位置的坐标即可。
#即（0，0）处值为1，（1，1）处值为2，（2，2）处值为3.。。。（3，4）处值为6

# 最大节点数和最大边数
max_n_node = 5
max_n_edge = 6

# 构造稀疏矩阵 u_H
u_H = sp.coo_matrix((vals, (rows, cols)), shape=(max_n_node, max_n_edge))

# 打印稀疏矩阵 u_H
print(u_H.toarray())

"""
[[1 0 0 4 0 0]
 [0 2 0 5 0 0]
 [0 0 3 0 0 0]
 [0 0 0 0 6 0]
 [0 0 0 0 0 0]]

"""