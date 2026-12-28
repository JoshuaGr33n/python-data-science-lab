"""
AI-Powered Resume Screening System - Streamlit dashboard.

Uses the same parsing, extraction and ranking steps as
AI_Powered_Resume_Screening_System.ipynb.

Run from the NLP folder:
    streamlit run resume_dashboard.py
"""
import re

import altair as alt
import pandas as pd
import pdfplumber
import spacy
import streamlit as st
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

SKILL_KEYWORDS = [
    "python", "java", "c++", "sql", "html", "css", "javascript", "machine learning", "data analysis",
    "deep learning", "pandas", "numpy", "scikit-learn", "tensorflow", "pytorch", "keras",
    "tableau", "power bi", "excel", "spark", "hadoop", "aws", "docker", "kubernetes",
]

# Alternative spellings that should count as the same skill
SKILL_ALIASES = {
    "sql": r"(?:my|postgre|t-)?sql(?:ite3?)?",  # SQL, MySQL, PostgreSQL, SQLite, T-SQL
    "power bi": r"power\s?bi",
    "scikit-learn": r"scikit[-\s]?learn|sklearn",
}

DEGREE_PATTERNS = {
    "PhD": r"\bph\.?\s?d\b|\bdoctorate\b",
    "MBA": r"\bmba\b",
    "Master's": r"\bmaster|\bm\.s\.|\bm\.?sc\b|\bms\s+in\b",
    "Bachelor's": r"\bbachelor|\bb\.s\.|\bb\.?sc\b|\bbs\s+in\b|\bb\.a\.",
}


# ---------------------------------------------------------------- cached resources
@st.cache_resource
def load_nlp():
    """Load the spaCy model once; Streamlit reruns the script on every interaction."""
    return spacy.load("en_core_web_lg")


@st.cache_resource
def load_stop_words():
    return set(stopwords.words("english"))


nlp = load_nlp()
stop_words = load_stop_words()


# ---------------------------------------------------------------- processing steps
def extract_text_from_pdf(pdf_file):
    with pdfplumber.open(pdf_file) as pdf:
        text = ""
        for page in pdf.pages:
            # extract_text() returns None for pages with no text layer
            text += page.extract_text() or ""
    return text


def preprocess_text(text):
    """Lowercase, remove stop words, punctuation and whitespace."""
    doc = nlp(text)
    tokens = [
        token.text.lower()
        for token in doc
        if token.text.lower() not in stop_words and not token.is_punct and not token.is_space
    ]
    return " ".join(tokens)


def extract_skills(text):
    """Skills from SKILL_KEYWORDS that appear as whole words ("java" won't match "javascript")."""
    text = text.lower()
    return [
        skill for skill in SKILL_KEYWORDS
        if re.search(rf"(?<![\w+#])(?:{SKILL_ALIASES.get(skill, re.escape(skill))})(?![\w+#])", text)
    ]


def extract_experience_years(text):
    """Largest 'N years' / 'N+ years' figure stated in the resume, or None."""
    years = [int(n) for n in re.findall(r"(\d{1,2})\+?\s*(?:years|yrs)\b", text, flags=re.IGNORECASE)]
    return max(years) if years else None


def extract_education(text):
    """Degree levels mentioned in the resume."""
    return [degree for degree, pattern in DEGREE_PATTERNS.items()
            if re.search(pattern, text, flags=re.IGNORECASE)]


def rank_resumes(names, texts, job_description):
    """Rank resumes by TF-IDF cosine similarity to the job description."""
    df = pd.DataFrame({"Candidate": names, "Resume_Text": texts})

    # Extract from the original text (spaCy NER and regex need the original casing and symbols)
    df["Skills"] = df["Resume_Text"].apply(extract_skills)
    df["Experience_Years"] = df["Resume_Text"].apply(extract_experience_years)
    df["Education"] = df["Resume_Text"].apply(extract_education)

    # Clean the resumes and the job description the same way before comparing them
    df["Clean_Text"] = df["Resume_Text"].apply(preprocess_text)
    clean_job_description = preprocess_text(job_description)

    tfidf_matrix = TfidfVectorizer().fit_transform(df["Clean_Text"].to_list() + [clean_job_description])
    df["Relevance_Score"] = cosine_similarity(tfidf_matrix[:-1], tfidf_matrix[-1:]).flatten()

    return df.sort_values(by="Relevance_Score", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------- Streamlit UI
st.title("🖥️ AI-Powered Resume Screening System")
st.write("Upload resumes and enter a job description to rank candidates.")

uploaded_files = st.file_uploader("Upload Resumes (PDF format)", accept_multiple_files=True, type=["pdf"])
job_description = st.text_area("Enter Job Description", "")
submit_button = st.button("Submit")

if submit_button:
    if uploaded_files and job_description.strip():
        with st.spinner("Reading and ranking resumes..."):
            names = [file.name.rsplit(".", 1)[0] for file in uploaded_files]
            texts = [extract_text_from_pdf(file) for file in uploaded_files]
            ranked = rank_resumes(names, texts, job_description)

        empty = ranked.loc[ranked["Resume_Text"].str.strip() == "", "Candidate"].to_list()
        if empty:
            st.warning("No text could be read from: " + ", ".join(empty)
                       + ". These may be scanned images, which need OCR.")

        st.subheader("Ranked Resumes")
        table = ranked[["Candidate", "Relevance_Score", "Experience_Years"]].copy()
        table.index = range(1, len(table) + 1)
        table["Relevance_Score"] = table["Relevance_Score"].round(3)
        st.table(table)

        # Altair keeps the bars in score order (st.bar_chart sorts candidates alphabetically)
        chart = (
            alt.Chart(ranked)
            .mark_bar(color="steelblue")
            .encode(
                x=alt.X("Relevance_Score:Q", title="Relevance score (cosine similarity)"),
                y=alt.Y("Candidate:N", sort="-x", title=None),
                tooltip=["Candidate", alt.Tooltip("Relevance_Score:Q", format=".3f")],
            )
            .properties(title="Resume Relevance to the Job Description", height=40 * len(ranked) + 40)
        )
        st.altair_chart(chart, use_container_width=True)

        st.subheader("Candidate Details")
        for rank, row in ranked.iterrows():
            with st.expander(f"{rank + 1}. {row['Candidate']} (score {row['Relevance_Score']:.3f})"):
                st.write(f"**Skills:** {', '.join(row['Skills']) or 'None found'}")
                years = row["Experience_Years"]
                st.write(f"**Experience:** {f'{int(years)}+ years' if pd.notna(years) else 'Not stated'}")
                st.write(f"**Education:** {', '.join(row['Education']) or 'Not found'}")
    else:
        st.error("Please upload resumes and enter a job description before submitting.")
