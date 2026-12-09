"""Week 6 (Day 35-41): sklearn 全流程——用标题预测资讯来源（真实160条）。"""
import json
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

rows = [json.loads(l) for l in Path("data/news.jsonl").read_text().splitlines() if l.strip()]
X = [r["title"] + " " + (r.get("summary") or "") for r in rows]
y = np.array([r["source"] for r in rows])
cv = StratifiedKFold(5, shuffle=True, random_state=42)

for name, clf in [("LogReg", LogisticRegression(max_iter=1000)),
                  ("NaiveBayes", MultinomialNB()),
                  ("RandomForest", RandomForestClassifier(n_estimators=200, random_state=42))]:
    pipe = Pipeline([("tfidf", TfidfVectorizer(max_features=2000, ngram_range=(1, 2))), ("clf", clf)])
    scores = cross_val_score(pipe, X, y, cv=cv)
    print(name, "CV acc", round(scores.mean(), 3), "+-", round(scores.std(), 3))

# Day 37 聚类+PCA
vec = TfidfVectorizer(max_features=500).fit_transform(X)
km = KMeans(n_clusters=4, n_init=10, random_state=42).fit(vec)
print("cluster sizes", np.bincount(km.labels_).tolist())
pca = PCA(n_components=2, random_state=42).fit(vec.toarray())
print("PCA var ratio", pca.explained_variance_ratio_.round(3).tolist())

# 训练最终模型并保存（Day 41 部署为 API 用）
import pickle
final = Pipeline([("tfidf", TfidfVectorizer(max_features=2000, ngram_range=(1, 2))),
                  ("clf", LogisticRegression(max_iter=1000))]).fit(X, y)
Path("data").mkdir(exist_ok=True)
with open("data/source_clf.pkl", "wb") as f:
    pickle.dump(final, f)
print("saved data/source_clf.pkl; demo:", final.predict(["New open-source LLM released on the Hub"])[0])
