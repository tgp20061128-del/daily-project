"""Week 5 (Day 28-34): 线代/概率/numpy/pandas/EDA/特征工程，用真实资讯数据练。"""
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

# Day 28 线代：矩阵运算+特征值直观（PCA 的根基）
A = np.array([[2.0, 1.0], [1.0, 2.0]])
vals, vecs = np.linalg.eig(A)
print("eigenvalues", vals)  # 3,1：沿 (1,1) 拉伸3倍、(1,-1) 不变

# Day 29 概率/贝叶斯手算：垃圾邮件过滤的原理
# P(垃圾|含'免费') = P(含'免费'|垃圾)P(垃圾)/P(含'免费')
p_spam, p_word_spam, p_word = 0.3, 0.8, 0.3
print("bayes", round(p_word_spam * p_spam / p_word, 3))  # 0.8

# Day 30-32 pandas 清洗+EDA：真实 news.jsonl
rows = [json.loads(l) for l in Path("data/news.jsonl").read_text().splitlines() if l.strip()]
df = pd.DataFrame(rows)
df["published"] = pd.to_datetime(df["published"], errors="coerce", utc=True)
df["title_len"] = df["title"].str.len()
df["summary_len"] = df["summary"].fillna("").str.len()
print(df.shape)
print(df["source"].value_counts().to_dict())
print(df[["title_len", "summary_len"]].describe().round(1).to_dict())
print("missing published:", int(df["published"].isna().sum()))

# Day 33 特征工程：缺失填充/类别编码/缩放
feat = pd.DataFrame({
    "title_len": df["title_len"],
    "summary_len": df["summary_len"].fillna(0),
    "source_code": df["source"].astype("category").cat.codes,
})
scaled = (feat - feat.mean()) / feat.std(ddof=0)
print("scaled mean~0:", scaled.mean().round(6).tolist())
feat.to_csv("data/news_features.csv", index=False)
print("features saved", feat.shape)
