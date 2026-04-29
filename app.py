import streamlit as st
from sentence_transformers import SentenceTransformer
from scipy.spatial.distance import cosine
import numpy as np

st.set_page_config(page_title="Cosine Similarity Checker", layout="wide")

st.title("Prompt-Content Cosine Similarity Checker")

@st.cache_resource
def load_model():
    return SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

model = load_model()


def calculate_cosine_similarity(prompt: str, content: str) -> float:
    prompt_embedding = model.encode(prompt)
    content_embedding = model.encode(content)

    similarity = 1 - cosine(prompt_embedding, content_embedding)

    return round(float(similarity), 4)


def split_content(content: str) -> list:
    return [
        line.strip()
        for line in content.split("\n")
        if line.strip()
    ]


def calculate_section_similarity(prompt: str, content: str) -> dict:
    overall_score = calculate_cosine_similarity(prompt, content)

    sections = split_content(content)

    section_scores = []

    for idx, section in enumerate(sections, start=1):
        score = calculate_cosine_similarity(prompt, section)

        section_scores.append({
            "section_index": idx,
            "section_text": section,
            "cosine_similarity": score
        })

    max_score = max([item["cosine_similarity"] for item in section_scores]) if section_scores else 0

    avg_score = round(
        np.mean([item["cosine_similarity"] for item in section_scores]),
        4
    ) if section_scores else 0

    top_sections = sorted(
        section_scores,
        key=lambda x: x["cosine_similarity"],
        reverse=True
    )[:3]

    return {
        "prompt": prompt,
        "overall_score": overall_score,
        "max_section_score": max_score,
        "avg_section_score": avg_score,
        "top_sections": top_sections,
        "section_scores": section_scores
    }


def calculate_multiple_prompt_similarity(prompts: list, content: str) -> list:
    results = []

    for idx, prompt in enumerate(prompts, start=1):
        result = calculate_section_similarity(prompt, content)

        results.append({
            "prompt_index": idx,
            **result
        })

    return results


def interpret_score(score: float) -> str:
    if score >= 0.85:
        return "매우 관련 높음"
    elif score >= 0.70:
        return "관련 있음, 세부 intent 확인 필요"
    elif score >= 0.55:
        return "부분 관련, 콘텐츠 보완 필요 가능성 있음"
    else:
        return "intent 반영 약함"


prompts_input = st.text_area(
    "Prompts 입력 (한 줄에 하나씩)",
    height=180,
    placeholder="How can I use AI features on my TV?\nWhat features help when watching sports on AI TV?"
)

content_input = st.text_area(
    "Content 입력",
    height=400,
    placeholder="페이지 콘텐츠를 붙여넣어 주세요."
)


if st.button("검사하기"):
    prompts = [
        line.strip()
        for line in prompts_input.split("\n")
        if line.strip()
    ]

    content = content_input.strip()

    if not prompts or not content:
        st.warning("Prompts와 Content를 모두 입력해주세요.")
    else:
        results = calculate_multiple_prompt_similarity(prompts, content)

        summary_rows = []

        for result in results:
            summary_rows.append({
                "No": result["prompt_index"],
                "Prompt": result["prompt"],
                "Max Section Score": result["max_section_score"],
                "Overall Score": result["overall_score"],
                "Average Score": result["avg_section_score"],
                "Interpretation": interpret_score(result["max_section_score"])
            })

        st.subheader("Summary")
        st.dataframe(summary_rows, use_container_width=True)

        st.subheader("Top Matching Sections")

        for result in results:
            with st.expander(
                f"{result['prompt_index']}. {result['prompt']} / Max Score: {result['max_section_score']}"
            ):
                for section in result["top_sections"]:
                    st.write(
                        f"Section {section['section_index']} / Score: {section['cosine_similarity']}"
                    )
                    st.write(section["section_text"])