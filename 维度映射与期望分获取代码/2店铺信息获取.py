"""
用户评论只有1到5分。店铺评分有0.5
"""
import pandas as pd

# （1）从评论csv中获取business_id及其评论的分布、店铺评论总数、店铺得分。执行完这一段代码后可得
# business_id,star_distribution,total_reviews,stars
# qgs5dFhPKMp0G4XENH7iRg,5 1 0 0 1,7,1.5
# aw5_yvamDVIZTu8jQzxjqA,0 0 1 0 22,23,5.0

# ①从评论.csv中得到店铺id
# df=pd.read_csv(r"C:\Users\张丽\Desktop\yelp\文本预处理\data\pet_sitting_processed.csv")
df=pd.read_csv(r"C:\Users\张丽\Desktop\yelp\文本预处理\data\Transport_processed.csv")
shop_id_list=df["business_id"].values.tolist()
#去重
shop_id_list = list(set(shop_id_list))
#该服务的店铺一共多少家： 1356
# print("该服务的店铺一共多少家：",len(shop_id_list))

shop_id_df=pd.DataFrame(shop_id_list,columns=["business_id"])


# ②得到店铺的评论得分分布
# 统计每个 business_id 下不同评分的评论数量。
#.unstack() 用于将上一步得到的多级索引的 Series 转换成一个新的 DataFrame，其中一级索引是原先的分组列，二级索引是之前的值。这样做可以更方便地对数据进行处理和分析。
#fill_value 参数就是用来填充这些缺失值的
star_counts = df.groupby(['business_id', 'stars']).size().unstack(fill_value=0)
# print(star_counts)
# stars                    1  2  3  4   5
# business_id
# -N-fTC5nrer-EyfO8knytA   2  1  0  0   2
# -QNDs5_RUTut9p-9p3ZjuQ   4  0  0  0   1
# -WyB2NOCgroAXIsRjmcw8w   3  0  0  0   8
# -XattEF9LvIcbVxMYJIU7Q   8  1  0  0   0
# -Zo2hRj1PXPeTPkdApdkxQ   3  0  0  0   3

# 这个代码的作用是把star_counts这种df变成字符串，作为shop_id_df中的一列
shop_id_df['star_distribution'] = shop_id_df['business_id'].apply(
    #x是business_id
    lambda x: ' '.join(str(star_counts.loc[x, star]) for star in [1,2,3,4,5])
)

# ③得到店铺下的评论总数。（yelp_business.csv也有review_count列，但是这个列和star_distribution有冲突，不等于star_distribution的和而比这个值小）
# 因此还是使用累计评论分布得到总评论数
shop_id_df['total_reviews'] = shop_id_df['business_id'].apply(
    lambda x: star_counts.loc[x].sum()
)

# ④从yelp_business文件中获取出店铺的得分
yelp_business_df = pd.read_csv('../data/csv_data/yelp_business.csv')
shop_id_df = pd.merge(shop_id_df, yelp_business_df[['business_id', 'stars']], on='business_id', how='left')

shop_id_df.to_csv("../Transport_Intermediate/2shop_id.csv",index=False)


