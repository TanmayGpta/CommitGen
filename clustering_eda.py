import json
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

print("Loading training data for exploratory clustering...")
# We use the first 3000 training samples to keep it fast
texts = []
try:
    with open('./data/train_commits.jsonl', 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i >= 3000: break
            texts.append(json.loads(line)['message'])
except FileNotFoundError:
    # Fallback to validation data if train isn't found
    with open('./data/val_commits.jsonl', 'r', encoding='utf-8') as f:
        for line in f: texts.append(json.loads(line)['message'])

print(f"Extracted {len(texts)} commit messages. Converting text to vectors (TF-IDF)...")
# Ignore common English words, focus on the top 500 tech terms
vectorizer = TfidfVectorizer(max_features=500, stop_words='english')
X = vectorizer.fit_transform(texts)

print("Running K-Means algorithm to find 3 distinct clusters...")
num_clusters = 3
kmeans = KMeans(n_clusters=num_clusters, random_state=42, n_init=10)
clusters = kmeans.fit_predict(X)

print("Squashing dimensions with PCA to draw the graph...")
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X.toarray())

# Let's find out what the clusters actually represent
print("\nTop terms per cluster:")
order_centroids = kmeans.cluster_centers_.argsort()[:, ::-1]
terms = vectorizer.get_feature_names_out()
for i in range(num_clusters):
    top_terms = [terms[ind] for ind in order_centroids[i, :5]]
    print(f"Cluster {i}: {', '.join(top_terms)}")

print("\nDrawing the scatter plot...")
plt.figure(figsize=(10, 7))
colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
labels = ['Cluster 0 (Refactor/Update)', 'Cluster 1 (Fix/Bug)', 'Cluster 2 (Add/Feature)']

for i in range(num_clusters):
    plt.scatter(X_pca[clusters == i, 0], X_pca[clusters == i, 1], 
                c=colors[i], label=labels[i], alpha=0.6, edgecolors='w', s=50)

plt.title("K-Means Clustering of Git Commit Messages (TF-IDF + PCA)", fontsize=14)
plt.xlabel("PCA Component 1")
plt.ylabel("PCA Component 2")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.5)

plt.savefig("cluster_analysis.png", dpi=300, bbox_inches="tight")
print("SUCCESS! Saved 'cluster_analysis.png' to your folder.")