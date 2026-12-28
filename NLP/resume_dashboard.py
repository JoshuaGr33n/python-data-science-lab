import re
import spacy
import pdfplumber
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import nltk
import string
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import streamlit as st




### Step 2: Parsing Resumes from PDFs
# Read and extracting resume content from PDF files.
def extract_text_from_pdf(pdf_path):
    with pdfplumber.open(pdf_path) as pdf:
        text = ""
        for page in pdf.pages:
            text += page.extract_text()
    return text
from pathlib import Path

resume_dir = Path("resumes/")

# Retrieve all PDF files in the resumes directory
pdf_resumes = sorted(resume_dir.glob("*.pdf"))

parsed_resumes = []
candidates = []

# Using SpaCy to tokenize and preprocess text fields.
# Load spaCy model for NLP processing
nlp = spacy.load("en_core_web_lg")

# Preprocess text (remove stop words, punctuation, and lowercase)
def preprocess_text(text):
    # Tokenize the text using spaCy
    doc = nlp(text)
    # Remove stop words, punctuation, and return cleaned tokens
    tokens = [token.text.lower() for token in doc if token.text not in stopwords.words('english') and token.text not in string.punctuation]
    return " ".join(tokens)

def extract_skills(text):
    # You can enhance this list with domain-specific skills
    skill_keywords = ["python", "java", "c++", "sql", "html", "css", "javascript", "machine learning", "data analysis", "deep learning", "pandas", "tensorflow", "aws", "docker", "kubernetes"]
    skills = [skill for skill in skill_keywords if skill in text.lower()]
    return skills

def extract_experience(text):
    experience = []
    # Use NER to identify companies and positions
    doc = nlp(text)
    for ent in doc.ents:
        if ent.label_ == "ORG":
            experience.append(f"Company: {ent.text}")
        if ent.label_ == "GPE" or ent.label_ == "LOC":
            experience.append(f"Location: {ent.text}")
        if ent.label_ == "DATE":
            experience.append(f"Year of Experience: {ent.text}")
    return experience

def extract_education(text):
    # Extract educational background using NER or regex for degree types
    education = []
    # Common degrees to look for (can be expanded)
    degrees = ["bachelor", "master", "phd", "mba", "bsc", "msc", "mba", "engineering"]
    for degree in degrees:
        if degree in text.lower():
            education.append(f"Degree: {degree}")
    
    # Also using NER for institutions and graduation years
    doc = nlp(text)
    for ent in doc.ents:
        if ent.label_ == "ORG":  # Institution
            education.append(f"University: {ent.text}")
        if ent.label_ == "DATE":  # Graduation year
            education.append(f"Graduation Year: {ent.text}")
    
    return education


# Streamlit UI
st.title("🖥️ AI-Powered Resume Screening System")
st.write("Upload resumes and specify job descriptions to rank candidates.")

# Upload resumes
uploaded_files = st.file_uploader("Upload Resumes (PDF format)", accept_multiple_files=True, type=["pdf"])

# Job description input
job_description = st.text_area("Enter Job Description", "")


# Submit button
submit_button = st.button("Submit")


if submit_button:
    if uploaded_files and job_description:
        # Extract text from uploaded PDFs
        resumes = []
        for file in uploaded_files:
            text = extract_text_from_pdf(file)
            resumes.append(text)

        # Convert parsed data into DataFrame
        resumes_df = pd.DataFrame({
            "Name": [f"Candidate {i+1}" for i in range(len(resumes))],
            "Resume_Text": resumes
        })

        # Extract structured information: skills, experiences, and education
        resumes_df["Skills"] = resumes_df["Resume_Text"].apply(extract_skills)
        resumes_df["Experience"] = resumes_df["Resume_Text"].apply(extract_experience)
        resumes_df["Education"] = resumes_df["Resume_Text"].apply(extract_education)

        # Preprocess text (remove stop words, punctuation, and lowercase)
        resumes_df["Resume_Text"] = resumes_df["Resume_Text"].apply(preprocess_text)

        # Preprocessing and Vectorization for similarity calculation
        tfidf_vectorizer = TfidfVectorizer()
        tfidf_matrix = tfidf_vectorizer.fit_transform(resumes_df["Resume_Text"].to_list() + [job_description])

        # Split vectors
        resume_vectors = tfidf_matrix[:-1]
        job_vector = tfidf_matrix[-1:]

        # Similarity Scores
        similarity_scores = cosine_similarity(resume_vectors, job_vector).flatten()

        # Add scores to DataFrame
        resumes_df["Relevance_Score"] = similarity_scores

        # Display Ranked Resumes
        ranked_resumes = resumes_df.sort_values(by="Relevance_Score", ascending=False)
        st.write("Ranked Resumes:")
        st.table(ranked_resumes[["Name", "Relevance_Score"]])

        # Visualization
        st.bar_chart(ranked_resumes.set_index("Name")["Relevance_Score"])

        # Display structured information for each candidate
        st.write("Candidate Details:")
        for index, row in ranked_resumes.iterrows():
            st.subheader(f"Candidate {index + 1}")
            st.write(f"**Skills**: {', '.join(row['Skills'])}")
    else:
        st.error("Please upload resumes and enter a job description before submitting.")


