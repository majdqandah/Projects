# Ads GP Final Clean Code

This folder contains the final clean code package based on the accepted notebook:

`ads-gp-updated (5).ipynb`

The package removes hardcoded API keys, removes Kaggle-only paths, fixes the old `objective_targets` naming issue by using `objective_strategy`, and makes the Streamlit app runnable on a normal laptop.

---

## Files

```text
app.py                         Streamlit user interface
ad_quality_pipeline.py          Core backend pipeline and methodology
requirements.txt                Required Python libraries
requirements_optional.txt       Optional libraries
run_app.bat                     Windows quick launcher
README.md                       This guide
samples/sample_external_ads.csv Example external ads for batch testing
scripts/validate_project.py     Quick validation script
data/                           Optional optimized-result CSV files
```

---

## What the pipeline does

For any new ad, the system runs:

```text
Ad text
→ minimal preprocessing
→ objective selection or rule-based objective classification
→ GoEmotions emotion extraction when available
→ objective-aware reward/penalty scoring
→ pseudo-absolute score
→ hype penalty
→ quality status
→ emotional driver explanation
→ recommendation
→ optional Groq rewrite
→ score comparison
```

The official score follows the final notebook logic:

```text
raw_score = sum(reward_emotions) - sum(penalty_emotions)
max_possible = number of reward emotions
min_possible = - number of penalty emotions
pseudo_absolute_score = ((raw_score - min_possible) / (max_possible - min_possible)) * 100
final_score = pseudo_absolute_score - (hype_penalty * 2.0)
```

---

## How to run

Open a terminal inside this folder and run:

```bash
pip install -r requirements.txt
streamlit run app.py
```

On Windows, you can also double-click:

```text
run_app.bat
```

The app opens at:

```text
http://localhost:8501
```

---

## Groq API key

No API key is stored in the code.

For the optional LLM optimization feature, enter the Groq API key in the Streamlit text box. The app does not save it.

---

## Optional GoEmotions model

The official methodology uses `SamLowe/roberta-base-go_emotions`.

In Streamlit, you can enable:

```text
Use HuggingFace GoEmotions model
```

If the model is unavailable during a live demo, the app uses a transparent rule-based fallback so the interface still works.

---

## Validation

Run this command:

```bash
python scripts/validate_project.py
```

Expected output includes:

```text
Pipeline import: OK
Core scoring test: OK
Objective classification: OK
Sample batch analysis: OK
No hardcoded Groq key detected: OK
```

---

## Important notes for the discussion

- `app.py` is the Streamlit interface.
- `ad_quality_pipeline.py` is the main methodology/backend logic.
- The scoring and objective strategies match the final accepted notebook methodology.
- The package is prepared for external ads, not only the original dataset.
- Groq generation is optional and is always re-scored before comparison.
