import pandas as pd

# df=pd.read_csv(r"C:\Users\张丽\Desktop\yelp\document_info_42_10.csv")
# group=["Topic","Probability","Document"]
# df[group].to_csv("Document.csv",index=False)

df=pd.read_csv(r"Document.csv")
# 统计 Topic 为 -1 的行数
for i in range(-1,9):
    count_negative_topic = len(df[df["Topic"] == i])
    print(f"Topic 为 {i} 的行数：", count_negative_topic)


# Topic 为 -1 的行数： 3994
# Topic 为 0 的行数： 1136
# Topic 为 1 的行数： 861
# Topic 为 2 的行数： 804
# Topic 为 3 的行数： 208
# Topic 为 4 的行数： 105
# Topic 为 5 的行数： 48
# Topic 为 6 的行数： 15
# Topic 为 7 的行数： 13
# Topic 为 8 的行数： 12
