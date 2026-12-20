import io
import json
import joblib
import spacy
import numpy as np
from typing import Optional
from pypdf import PdfReader
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from spacy.matcher import PhraseMatcher
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = FastAPI(title="Skill Gap Analyzer API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def read_root():
    return {
        "status": "healthy",
        "service": "AI Resume-Job Skill Gap Analyzer API",
        "docs_url": "http://127.0.0.1:8000/docs"
    }

# Load NLP components & trained artifacts
nlp = spacy.load("en_core_web_sm")
with open("skills_dataset.json") as f:
    taxonomy = json.load(f)

all_skills = [s for cat in taxonomy.values() for s in cat]
matcher = PhraseMatcher(nlp.vocab, attr="LOWER")
for skill in all_skills:
    matcher.add("SKILLS", [nlp.make_doc(skill)])

lr_model = joblib.load("models/logistic_regression.pkl")
rf_model = joblib.load("models/random_forest.pkl")
svm_model = joblib.load("models/svm.pkl")
knn_model = joblib.load("models/knn.pkl")
role_names = joblib.load("models/role_names.pkl")
pca_model = joblib.load("models/pca.pkl")
kmeans_model = joblib.load("models/kmeans.pkl")
skill_vectorizer = joblib.load("models/skill_vectorizer.pkl")

def extract_text_from_pdf(file_bytes: bytes) -> str:
    """Extracts plain text from an uploaded PDF stream."""
    try:
        reader = PdfReader(io.BytesIO(file_bytes))
        extracted_text = ""
        for page in reader.pages:
            text = page.extract_text()
            if text:
                extracted_text += text + " "
        return extracted_text.strip()
    except Exception as e:
        print(f"PDF extraction error: {e}")
        return ""

def extract_skills(text: str):
    doc = nlp(text)
    matches = matcher(doc)
    extracted = set()
    for _, start, end in matches:
        extracted.add(doc[start:end].text.strip())
    
    normalized = set()
    for item in extracted:
        for ref in all_skills:
            if item.lower() == ref.lower():
                normalized.add(ref)
    return normalized

@app.post("/api/analyze")
async def analyze(
    resume_text: Optional[str] = Form(None),
    job_description: Optional[str] = Form(None),
    resume_file: Optional[UploadFile] = File(None),
    job_file: Optional[UploadFile] = File(None),
    selected_model: str = Form("Logistic Regression")
):
    # 1. Resolve Resume Text (PDF file takes priority if uploaded)
    final_resume_text = resume_text or ""
    if resume_file and resume_file.filename:
        file_bytes = await resume_file.read()
        extracted = extract_text_from_pdf(file_bytes)
        if extracted:
            final_resume_text = extracted

    # 2. Resolve Job Description Text (PDF file takes priority if uploaded)
    final_job_text = job_description or ""
    if job_file and job_file.filename:
        file_bytes = await job_file.read()
        extracted = extract_text_from_pdf(file_bytes)
        if extracted:
            final_job_text = extracted

    if not final_resume_text.strip() or not final_job_text.strip():
        return {
            "error": "Both resume and job description content are required (via text or PDF upload)."
        }

    # 3. NLP Extraction
    resume_skills = extract_skills(final_resume_text)
    job_skills = extract_skills(final_job_text)

    # 4. Set Operations
    matched_skills = sorted(list(resume_skills.intersection(job_skills)))
    missing_skills = sorted(list(job_skills.difference(resume_skills)))

    # 5. TF-IDF & Cosine Similarity
    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform([final_resume_text, final_job_text])
    sim_score = float(cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0])

    overlap_ratio = len(matched_skills) / max(len(job_skills), 1)
    missing_ratio = len(missing_skills) / max(len(job_skills), 1)
    features = np.array([[sim_score, overlap_ratio, missing_ratio, len(resume_skills)]])

    # 6. Supervised Classification
    if selected_model == "Random Forest":
        active_clf = rf_model
    elif selected_model == "SVM":
        active_clf = svm_model
    else:
        active_clf = lr_model

    prob = float(active_clf.predict_proba(features)[0][1])
    is_fit = bool(prob >= 0.5)

    # 7. XAI Feature Importance
    feature_names = ["TF-IDF Similarity", "Skill Overlap Ratio", "Missing Ratio", "Total Resume Skills"]
    if hasattr(active_clf, "coef_"):
        raw_importances = active_clf.coef_[0]
    else:
        raw_importances = active_clf.feature_importances_

    xai_data = [
        {"feature": name, "impact": float(round(val * features[0][idx], 4))}
        for idx, (name, val) in enumerate(zip(feature_names, raw_importances))
    ]

    # 8. k-NN Nearest Archetype
    distances, indices = knn_model.kneighbors(features)
    nearest_roles = [
        {"role": role_names[idx], "distance": float(round(dist, 3))}
        for dist, idx in zip(distances[0], indices[0])
    ]

    # 9. K-Means & PCA Coordinates
    matched_vecs = skill_vectorizer.transform(matched_skills).toarray() if matched_skills else np.empty((0, 2))
    missing_vecs = skill_vectorizer.transform(missing_skills).toarray() if missing_skills else np.empty((0, 2))

    points = []
    if len(matched_vecs) > 0:
        pts = pca_model.transform(matched_vecs)
        for s, (x, y) in zip(matched_skills, pts):
            points.append({"skill": s, "x": float(round(x, 3)), "y": float(round(y, 3)), "status": "Matched"})
    if len(missing_vecs) > 0:
        pts = pca_model.transform(missing_vecs)
        for s, (x, y) in zip(missing_skills, pts):
            points.append({"skill": s, "x": float(round(x, 3)), "y": float(round(y, 3)), "status": "Missing"})

    return {
        "match_score": round(sim_score * 100, 1),
        "fit_probability": round(prob * 100, 1),
        "is_fit": is_fit,
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
        "xai_breakdown": xai_data,
        "nearest_roles": nearest_roles,
        "pca_points": points
    }