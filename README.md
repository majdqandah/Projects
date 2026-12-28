# Emotion-Aware Advertisement Optimization (Graduation Project)

Graduation project at Jordan University of Science and Technology (JUST) that scores and optimizes advertisement copy using fine-grained emotion analysis (RoBERTa GoEmotions) and Generative AI (Groq / Llama).

- [GP_researsh_paper.pdf](./GP_researsh_paper.pdf): Research paper covering the methodology, experiments, and results.
    
## Repository Contents
- `app.py`: Streamlit user interface for analyzing external ads, batch CSV scoring, and optional LLM rewrites.
- `ad_quality_pipeline.py`: Core scoring logic, marketing objective rules, hype penalty, and optimization pipeline.
- `requirements.txt` & `requirements_optional.txt`: Python dependencies.
- `run_app.bat`: Windows quick launcher.

## How to Run
```bash
pip install -r requirements.txt
streamlit run app.py


