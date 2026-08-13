import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

data = pd.read_csv("customer_data.csv")

features = ["Annual_Income", "Purchase_Frequency", "Total_Spend", "Website_Visits"]
X = StandardScaler().fit_transform(data[features])

scores = {}
for k in range(2, 7):
    model = KMeans(n_clusters=k, random_state=17, n_init=10)
    labels = model.fit_predict(X)
    scores[k] = silhouette_score(X, labels)

best_k = max(scores, key=scores.get)
model = KMeans(n_clusters=best_k, random_state=17, n_init=10)
data["Cluster"] = model.fit_predict(X)

# Give the clusters readable names using average spending
cluster_spend = data.groupby("Cluster")["Total_Spend"].mean().sort_values()
ordered = cluster_spend.index.tolist()

names = {}
if len(ordered) >= 3:
    names[ordered[0]] = "Budget Customers"
    names[ordered[1]] = "Regular Customers"
    names[ordered[-1]] = "Premium Customers"

for c in data["Cluster"].unique():
    names.setdefault(c, f"Customer Group {c+1}")

data["Segment"] = data["Cluster"].map(names)

print("Best number of clusters:", best_k)
print("Silhouette score:", round(scores[best_k], 3))
print("\nCustomer segments:")
print(data.groupby("Segment")[features].mean().round(2))

data.to_csv("customer_segmented_data.csv", index=False)
