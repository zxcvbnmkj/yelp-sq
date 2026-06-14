import pandas as pd

#①把贝叶斯修正后的店铺期望分合并到review文件中
df = pd.read_csv('../文本预处理/data/Transport_processed.csv')
df_shop=pd.read_csv('../Transport_Intermediate/3shop_with_WilsonScore.csv')
df = pd.merge(df, df_shop[['business_id', '贝叶斯修正']], on='business_id', how='left')
# 重命名列。原名:新名
df = df.rename(columns={'贝叶斯修正': '贝叶斯修正所得店铺期望值'})

#②获取用户平均评分
yelp_user_df = pd.read_csv('../data/csv_data/yelp_user.csv')

df = pd.merge(df, yelp_user_df[['user_id', 'average_stars']], on='user_id', how='left')
# 重命名列
df = df.rename(columns={'average_stars': 'user_average_stars'})


#③计算用户期望评分
df['用户期望评分'] = df['user_average_stars'] + df['贝叶斯修正所得店铺期望值']

a=1
b=5
# 正则化处理，将用户期望评分的范围投影到[1,5]
min_expectation = df['用户期望评分'].min()
max_expectation = df['用户期望评分'].max()

df['用户期望评分'] = a + (df['用户期望评分'] - min_expectation) * ((b-a) / (max_expectation - min_expectation))
df['期望实际差'] = df['stars'] - df['用户期望评分']
# 将数据保存到新的 CSV 文件
df.to_csv("../Transport_Intermediate/4含期望和期望实际差的评论.csv", index=False)