import streamlit as st
import matplotlib.pyplot as plt

from utils import extract_text
from skills import skills_list

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="AI Resume Screening System", layout="wide")

st.title("📄 AI Resume Screening System")

resume = st.file_uploader("Upload Resume (PDF)", type=["pdf"])
job_description = st.text_area("Paste Job Description")

if resume and job_description:

    # ----------------------------
    # Extract Resume Text
    # ----------------------------
    resume_text = extract_text(resume)

    # ----------------------------
    # Calculate Resume Match Score
    # ----------------------------
    documents = [resume_text, job_description]

    tfidf = TfidfVectorizer()
    matrix = tfidf.fit_transform(documents)

    similarity = cosine_similarity(matrix[0], matrix[1])[0][0]
    score = round(similarity * 100, 2)

    # ----------------------------
    # Resume Match Score
    # ----------------------------
    st.subheader("📊 Resume Match Score")

    st.progress(score / 100)
    st.success(f"Resume Match Score: {score}%")

    # ----------------------------
    # Resume Strength
    # ----------------------------
    st.subheader("⭐ Resume Strength")

    if score >= 80:
        st.success("Excellent Resume ⭐⭐⭐⭐⭐")
    elif score >= 60:
        st.info("Good Resume ⭐⭐⭐⭐")
    elif score >= 40:
        st.warning("Average Resume ⭐⭐⭐")
    else:
        st.error("Needs Improvement ⭐⭐")

    # ----------------------------
    # Analysis Summary
    # ----------------------------
    resume_lower = resume_text.lower()
    job_lower = job_description.lower()

    matched = []
    missing = []

    for skill in skills_list:
        if skill in resume_lower and skill in job_lower:
            matched.append(skill)
        elif skill in job_lower:
            missing.append(skill)

    st.subheader("📈 Analysis Summary")

    col1, col2, col3 = st.columns(3)

    col1.metric("Match Score", f"{score}%")
    col2.metric("Matched Skills", len(matched))
    col3.metric("Missing Skills", len(missing))

    # ----------------------------
    # Resume Preview
    # ----------------------------
    st.subheader("📄 Resume Preview")

    st.text_area(
        "Extracted Resume Text",
        resume_text[:1000],
        height=250
    )

    # ----------------------------
    # Skills Section
    # ----------------------------
    col1, col2 = st.columns(2)

    with col1:

        st.subheader("✅ Matching Skills")

        if matched:
            for skill in matched:
                st.success(skill)
        else:
            st.info("No matching skills found.")

    with col2:

        st.subheader("❌ Missing Skills")

        if missing:
            for skill in missing:
                st.error(skill)
        else:
            st.success("No missing skills.")

    # ----------------------------
    # ATS Recommendations
    # ----------------------------
    st.subheader("💡 ATS Recommendations")

    if missing:
        st.warning("Consider adding these skills to improve your resume:")

        for skill in missing:
            st.write(f"• {skill}")

    else:
        st.success("Excellent! Your resume contains all required skills.")

    # ----------------------------
    # Pie Chart
    # ----------------------------
    st.subheader("📊 Skills Analysis")

    labels = ["Matched", "Missing"]
    sizes = [len(matched), len(missing)]

    fig, ax = plt.subplots(figsize=(5, 5))

    ax.pie(
        sizes,
        labels=labels,
        autopct="%1.1f%%",
        startangle=90
    )

    ax.axis("equal")

    st.pyplot(fig)

    # ----------------------------
    # Final ATS Decision
    # ----------------------------
    st.subheader("🎯 Final ATS Decision")

    if score >= 75:
        st.success("✅ Highly Recommended")

    elif score >= 50:
        st.warning("⚠️ Recommended with Improvements")

    else:
        st.error("❌ Resume Needs Significant Improvement")