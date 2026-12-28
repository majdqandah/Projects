"""
Streamlit app for the final GP Ad Quality system.

This app is based on the final accepted notebook methodology: ads-gp-updated (5).ipynb.
It supports:
- Analyzing a new external advertisement.
- Optional Groq generation of optimized variants.
- Batch analysis for an uploaded CSV file.
- Optional browsing of optimized objective-specific result files if they exist in data/.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from ad_quality_pipeline import (
    OBJECTIVES,
    analyze_dataframe,
    classify_objective_from_text,
    load_goemotions_classifier,
    load_optimized_results,
    optimize_ad_with_groq,
    score_ad_text,
)


st.set_page_config(
    page_title="Ad Emotion Optimizer",
    page_icon="🎯",
    layout="wide",
)


# ============================================================
# Cached resources and data loading
# ============================================================

@st.cache_resource(show_spinner=False)
def get_classifier(load_model: bool):
    """Load HuggingFace GoEmotions only when the user requests it."""
    if not load_model:
        return None
    return load_goemotions_classifier()


@st.cache_data(show_spinner=False)
def get_knowledge_base():
    return load_optimized_results(Path("data"))


# ============================================================
# UI helper functions
# ============================================================

def show_score_result(result_dict: dict, title: str = "Analysis Result"):
    st.subheader(title)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Objective", str(result_dict["ad_objective"]).replace("_", " ").title())
    c2.metric("Final Score", f"{result_dict['final_score']:.2f} / 100")
    c3.metric("Quality", str(result_dict["quality_status"]).replace("_", " ").title())
    c4.metric("Hype Penalty", result_dict["hype_penalty_count"])

    st.markdown("#### Emotional Drivers")
    col_a, col_b = st.columns(2)
    col_a.info(f"**Top reward emotions:** {result_dict['top_reward_emotions']}")
    col_b.warning(f"**Top penalty emotions:** {result_dict['top_penalty_emotions']}")

    st.markdown("#### Recommendation")
    st.success(result_dict["recommendation_text"])

    with st.expander("Show score details"):
        st.write(f"**Reward score:** {result_dict['reward_score']:.4f}")
        st.write(f"**Penalty score:** {result_dict['penalty_score']:.4f}")
        st.write(f"**Raw score:** {result_dict['raw_score']:.4f}")
        st.write(f"**Pseudo-absolute score before hype penalty:** {result_dict['pseudo_absolute_score']:.2f}")
        st.write(f"**Dominant emotion:** {result_dict['dominant_emotion']} ({result_dict['dominant_emotion_score']:.3f})")
        st.write(result_dict["emotion_driver_summary"])


def get_hf_checkbox():
    return st.sidebar.checkbox(
        "Use HuggingFace GoEmotions model",
        value=False,
        help=(
            "If enabled, the app loads SamLowe/roberta-base-go_emotions. "
            "If disabled, a transparent rule-based fallback is used for demo stability."
        ),
    )


# ============================================================
# Pages
# ============================================================

def page_analyze_new_ad():
    st.title("🎯 Analyze and Optimize a New External Ad")
    st.caption("This page proves that the system works on new ads, not only on the training/result dataset.")

    use_hf = get_hf_checkbox()
    classifier = None
    if use_hf:
        with st.spinner("Loading GoEmotions model..."):
            try:
                classifier = get_classifier(True)
                st.sidebar.success("GoEmotions loaded")
            except Exception as exc:
                st.sidebar.error(f"Could not load GoEmotions: {exc}")
                st.sidebar.info("Using fallback emotion estimator instead.")
                classifier = None

    knowledge_base = get_knowledge_base()

    examples = {
        "Trust/Reassurance": (
            "Protect your family with reliable insurance coverage designed to give you peace of mind. "
            "Get clear support, trusted guidance, and flexible plans that fit your needs."
        ),
        "Promotional Offer": "Enjoy 30% off your favorite snacks today. Order now and treat yourself to fresh, delicious flavors before the offer ends.",
        "Urgency CTA": "Limited time only! Register now to secure your spot and don’t miss the chance to join our exclusive training program.",
        "Informational Awareness": "Learn how daily water consumption supports focus, energy, and overall wellness. Small healthy habits can make a meaningful difference over time.",
    }

    selected_example = st.selectbox("Optional example", ["Custom"] + list(examples.keys()))
    default_text = examples.get(selected_example, "")

    ad_text = st.text_area("Enter ad text", value=default_text, height=150)
    objective_choice = st.selectbox("Marketing objective", ["Auto-detect"] + OBJECTIVES)
    objective = None if objective_choice == "Auto-detect" else objective_choice

    if st.button("Analyze Advertisement", use_container_width=True):
        if not ad_text.strip():
            st.error("Please enter an ad text first.")
            return

        detected = objective or classify_objective_from_text(ad_text)
        result = score_ad_text(ad_text, objective=detected, classifier=classifier, use_fallback=True)
        show_score_result(result.to_dict(), "Original Ad Analysis")

        st.session_state["last_result"] = result.to_dict()
        st.session_state["last_ad_text"] = ad_text
        st.session_state["last_objective"] = detected

    st.divider()
    st.subheader("Optional: Generate Optimized Versions with Groq")
    st.caption("Groq is optional. Analysis works without it. The API key is never stored in the code.")

    groq_key = st.text_input("Groq API Key", type="password", value="")
    n_iterations = st.slider("Optimization iterations", min_value=1, max_value=3, value=1)

    if st.button("Generate 3 Optimized Options", use_container_width=True):
        if not groq_key:
            st.error("Enter a Groq API key to use LLM optimization.")
            return
        if not ad_text.strip():
            st.error("Please enter an ad text first.")
            return
        obj = objective or classify_objective_from_text(ad_text)
        examples_df = knowledge_base.get(obj)

        with st.spinner("Generating and re-scoring optimized variants..."):
            try:
                opt = optimize_ad_with_groq(
                    text=ad_text,
                    objective=obj,
                    api_key=groq_key,
                    classifier=classifier,
                    examples=examples_df,
                    n_iterations=n_iterations,
                    use_fallback=True,
                )
            except Exception as exc:
                st.error(f"Groq optimization failed: {exc}")
                return

        original = opt["original_result"]
        best = opt["best_result"]

        st.markdown("### Optimization Comparison")
        c1, c2, c3 = st.columns(3)
        c1.metric("Original Score", f"{original['final_score']:.2f}")
        c2.metric("Best Score", f"{best['final_score']:.2f}")
        c3.metric("Score Uplift", f"{opt['score_uplift']:.2f}")

        if opt["improved"]:
            st.success("The optimized version improved the score.")
        else:
            st.warning("No generated version improved the original score. The original may be better.")

        st.markdown("#### Best Version")
        st.code(best["cleaned_text"], language="text")

        with st.expander("All generated candidates"):
            candidates = pd.DataFrame(opt["candidates"])
            if not candidates.empty:
                st.dataframe(candidates[["cleaned_text", "final_score", "quality_status", "recommendation_text"]], use_container_width=True)
            else:
                st.write("No candidates returned.")


def page_batch_analyze():
    st.title("📄 Batch Analyze External CSV")
    st.caption("Upload a CSV of new ads and apply the same scoring pipeline to all rows.")

    use_hf = get_hf_checkbox()
    classifier = None
    if use_hf:
        with st.spinner("Loading GoEmotions model..."):
            try:
                classifier = get_classifier(True)
                st.sidebar.success("GoEmotions loaded")
            except Exception as exc:
                st.sidebar.error(f"Could not load GoEmotions: {exc}")
                classifier = None

    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded is None:
        st.info("You can try the sample file in samples/sample_external_ads.csv.")
        return

    df = pd.read_csv(uploaded)
    st.write("Preview")
    st.dataframe(df.head(), use_container_width=True)

    text_col = st.selectbox("Text column", df.columns)
    objective_col = st.selectbox("Objective column (optional)", ["None"] + list(df.columns))
    objective_col = None if objective_col == "None" else objective_col

    if st.button("Analyze CSV", use_container_width=True):
        with st.spinner("Analyzing rows..."):
            result_df = analyze_dataframe(df, text_col, objective_col, classifier=classifier, use_fallback=True)

        st.success(f"Analyzed {len(result_df)} ads.")
        st.dataframe(result_df, use_container_width=True)

        csv_bytes = result_df.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "Download Analysis CSV",
            data=csv_bytes,
            file_name="external_ads_analysis.csv",
            mime="text/csv",
        )


def page_browse_knowledge_base():
    st.title("📊 Browse Optimized Knowledge Base")
    st.caption("This page loads optional objective-specific optimized result files from the local data/ folder.")

    data = get_knowledge_base()
    if not data:
        st.warning("No optimized result CSV files were found in data/. The app can still analyze new ads.")
        st.code("Expected file pattern: data/promotional_offer_results_optimized.csv")
        return

    obj = st.selectbox("Objective", list(data.keys()))
    df = data[obj]

    st.metric("Rows", len(df))
    st.dataframe(df, use_container_width=True)

    if "score" in df.columns:
        st.metric("Average optimized score", f"{df['score'].mean():.2f}")


def page_methodology():
    st.title("🧠 Methodology")
    st.markdown(
        """
        ### Final accepted methodology
        This app follows the final notebook `ads-gp-updated (5).ipynb`.

        **Pipeline:**
        1. Minimal preprocessing preserves emotional signals such as `!`, `?`, `%`, price, and CTA words.
        2. Emotion extraction uses `SamLowe/roberta-base-go_emotions` when available.
        3. Marketing objective classification uses transparent rules.
        4. Every objective has its own reward, penalty, focus, avoid, and style settings.
        5. The main metric is the pseudo-absolute emotional alignment score.
        6. Hype words are penalized to avoid exaggerated LLM copy.
        7. Groq generation is optional and produces three variants.
        8. Generated variants are re-scored, and only improved versions should be preferred.

        **Pseudo-absolute score:**
        ```
        raw_score = sum(reward_emotions) - sum(penalty_emotions)
        max_possible = number of reward emotions
        min_possible = - number of penalty emotions
        pseudo_absolute_score = ((raw_score - min_possible) / (max_possible - min_possible)) * 100
        final_score = pseudo_absolute_score - (hype_penalty * 2.0)
        ```

        **Important security change:**
        The original notebook had API keys written directly in code. In this final version, no API keys are stored. The Groq key is entered by the user at runtime.
        """
    )


# ============================================================
# App router
# ============================================================

st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Go to",
    [
        "Analyze New External Ad",
        "Batch Analyze External CSV",
        "Browse Optimized Knowledge Base",
        "Methodology",
    ],
)

if page == "Analyze New External Ad":
    page_analyze_new_ad()
elif page == "Batch Analyze External CSV":
    page_batch_analyze()
elif page == "Browse Optimized Knowledge Base":
    page_browse_knowledge_base()
else:
    page_methodology()
