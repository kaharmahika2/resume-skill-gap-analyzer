import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.feature_extraction.text import TfidfVectorizer

os.makedirs("models", exist_ok=True)

# 1. Generate Synthetic Training Data
# Features: [tfidf_sim (0-1), skill_overlap_ratio (0-1), missing_ratio (0-1), num_skills (1-15)]
np.random.seed(42)
N = 1200

tfidf_sim = np.random.uniform(0.1, 0.95, N)
overlap_ratio = np.random.uniform(0.0, 1.0, N)
missing_ratio = 1.0 - overlap_ratio
num_skills = np.random.randint(2, 16, N)

# Ground truth logic with realistic variance
latent_score = (0.45 * tfidf_sim) + (0.40 * overlap_ratio) - (0.15 * missing_ratio) + np.random.normal(0, 0.08, N)
y = (latent_score >= 0.40).astype(int)

X = np.column_stack([tfidf_sim, overlap_ratio, missing_ratio, num_skills])
feature_names = ["tfidf_similarity", "skill_overlap_ratio", "missing_skills_ratio", "candidate_skill_count"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 2. Fit Supervised Classifiers
lr = LogisticRegression(random_state=42).fit(X_train, y_train)
rf = RandomForestClassifier(n_estimators=100, random_state=42).fit(X_train, y_train)
svm = SVC(probability=True, kernel='linear', random_state=42).fit(X_train, y_train)

# Evaluation Output
y_pred_lr = lr.predict(X_test)
print("=== Logistic Regression Metrics ===")
print(classification_report(y_test, y_pred_lr, target_names=["No-Fit", "Fit"]))

# Save Classifiers
joblib.dump(lr, "models/logistic_regression.pkl")
joblib.dump(rf, "models/random_forest.pkl")
joblib.dump(svm, "models/svm.pkl")

# 3. K-Means & PCA on Skill Embeddings
with open("skills_dataset.json") as f:
    taxonomy = json.load(f)

all_skills = [s for cat in taxonomy.values() for s in cat]
vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
skill_vecs = vectorizer.fit_transform(all_skills).toarray()

# Cluster skills into 5 domains
kmeans = KMeans(n_clusters=5, random_state=42, n_init='auto').fit(skill_vecs)
pca = PCA(n_components=2, random_state=42).fit(skill_vecs)

joblib.dump(vectorizer, "models/skill_vectorizer.pkl")
joblib.dump(kmeans, "models/kmeans.pkl")
joblib.dump(pca, "models/pca.pkl")
joblib.dump(all_skills, "models/skill_vocab.pkl")

# 4. k-NN on Standard Job Role Archetypes
role_archetypes = {
    "Backend Engineer": [0.85, 0.80, 0.15, 8],
    "Frontend Engineer": [0.80, 0.75, 0.20, 7],
    "DevOps Engineer": [0.75, 0.70, 0.25, 6],
    "Data Scientist": [0.88, 0.82, 0.10, 9],
    "Fullstack Engineer": [0.78, 0.72, 0.22, 11]
}
role_names = list(role_archetypes.keys())
role_features = np.array(list(role_archetypes.values()))

knn = NearestNeighbors(n_neighbors=3, metric="euclidean").fit(role_features)
joblib.dump(knn, "models/knn.pkl")
joblib.dump(role_names, "models/role_names.pkl")

print("\nModels successfully trained and saved into 'backend/models/'")