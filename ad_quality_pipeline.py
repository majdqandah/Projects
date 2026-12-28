"""
Ad Quality Assessment and Emotional Optimization Pipeline
=======================================================

This module contains the final reusable backend logic for the GP ad-quality project.
It is based on the final accepted notebook methodology: `ads-gp-updated (5).ipynb`.

Core methodology:
1. Minimal text preprocessing that preserves emotional/advertising signals.
2. GoEmotions-based emotion extraction using SamLowe/roberta-base-go_emotions.
3. Rule-based marketing objective classification.
4. Objective-aware reward/penalty emotion strategy.
5. Pseudo-absolute emotional alignment score.
6. Hype penalty to discourage exaggerated or unsafe copy.
7. Optional Groq LLM generation of three optimized ad variants.
8. Re-scoring optimized variants to compare against the original.

Important:
- No API keys are hardcoded in this file.
- The Groq API key must be supplied by the user through the Streamlit UI or environment.
"""

from __future__ import annotations

import html
import json
import os
import re
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    from groq import Groq
except Exception:  # pragma: no cover - allows validation without optional package
    Groq = None

try:
    from transformers import pipeline
except Exception:  # pragma: no cover - allows validation without optional package
    pipeline = None


# ============================================================
# 1. Emotion labels from GoEmotions
# ============================================================

EMOTION_COLUMNS: List[str] = [
    "admiration", "amusement", "anger", "annoyance", "approval", "caring",
    "confusion", "curiosity", "desire", "disappointment", "disapproval",
    "disgust", "embarrassment", "excitement", "fear", "gratitude", "grief",
    "joy", "love", "nervousness", "optimism", "pride", "relief", "remorse",
    "sadness", "surprise", "neutral"
]


# ============================================================
# 2. Theory-based emotion groups from the final notebook
# ============================================================

positive_emotions: List[str] = [
    "admiration", "amusement", "approval", "caring", "desire",
    "excitement", "gratitude", "joy", "love", "optimism",
    "pride", "relief"
]

negative_emotions: List[str] = [
    "anger", "annoyance", "disappointment", "disapproval",
    "disgust", "embarrassment", "fear", "grief",
    "nervousness", "remorse", "sadness"
]

high_arousal_emotions: List[str] = [
    "excitement", "surprise", "amusement", "desire",
    "curiosity", "anger", "fear", "nervousness"
]

low_arousal_emotions: List[str] = [
    "sadness", "grief", "relief", "caring", "neutral"
]

curiosity_emotions: List[str] = ["curiosity", "surprise"]

trust_emotions: List[str] = [
    "approval", "caring", "relief", "admiration", "gratitude"
]

bad_for_ads_general: List[str] = [
    "anger", "disgust", "grief", "remorse", "sadness",
    "disappointment", "disapproval", "embarrassment"
]


# ============================================================
# 3. Final objective strategy dictionary from the final notebook
# ============================================================

objective_strategy: Dict[str, Dict[str, Any]] = {
    "promotional_offer": {
        "reward": ["excitement", "joy", "surprise", "desire", "curiosity", "admiration", "approval", "caring", "gratitude", "love", "optimism", "pride", "relief"],
        "penalty": ["anger", "annoyance", "disappointment", "disapproval", "disgust", "embarrassment", "fear", "grief", "nervousness", "remorse", "sadness", "neutral"],
        "focus": ["excitement", "joy", "surprise", "desire", "curiosity"],
        "avoid": ["neutral", "sadness", "grief", "disgust"],
        "style": "short punchy high urgency sales copy",
    },
    "urgency_cta": {
        "reward": ["excitement", "desire", "curiosity", "surprise"],
        "penalty": ["neutral", "sadness", "grief", "remorse", "disgust"],
        "focus": ["excitement", "desire", "surprise"],
        "avoid": ["neutral", "sadness", "grief", "remorse", "disgust"],
        "style": "urgent direct call-to-action",
    },
    "informational_awareness": {
        "reward": ["curiosity", "approval", "admiration", "neutral"],
        "penalty": ["anger", "disgust", "fear", "grief", "remorse"],
        "focus": ["curiosity", "approval", "admiration"],
        "avoid": ["anger", "disgust", "fear", "grief", "remorse"],
        "style": "clear informative educational tone",
    },
    "trust_reassurance": {
        "reward": ["approval", "caring", "relief", "admiration", "gratitude"],
        "penalty": ["anger", "disgust", "fear", "nervousness", "sadness"],
        "focus": ["approval", "caring", "relief", "admiration", "gratitude"],
        "avoid": ["fear", "anger", "disgust", "sadness"],
        "style": "calm reassuring credibility tone",
    },
    "lead_generation": {
        "reward": ["desire", "curiosity", "excitement", "approval", "joy"],
        "penalty": ["neutral", "sadness", "grief", "disgust", "remorse"],
        "focus": ["desire", "curiosity", "excitement"],
        "avoid": ["neutral", "sadness", "grief"],
        "style": "conversion focused persuasive tone",
    },
    "engagement_curiosity": {
        "reward": ["curiosity", "surprise", "excitement", "amusement"],
        "penalty": ["neutral", "sadness", "grief", "disgust", "remorse"],
        "focus": ["curiosity", "surprise", "amusement"],
        "avoid": ["neutral", "sadness", "grief", "disgust"],
        "style": "hook driven curiosity gap copy",
    },
}

OBJECTIVES: List[str] = list(objective_strategy.keys())
DEFAULT_OBJECTIVE = "informational_awareness"


# ============================================================
# 4. Objective classification rules from the final notebook
# ============================================================

URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)

HYPE_BAN_WORDS: List[str] = [
    "revolutionary", "game-changer", "unleash", "dominate",
    "breakthrough", "guaranteed", "instant success",
    "mind-blowing", "limited time only (if fake)", "score big"
]


@dataclass
class AdScoreResult:
    """Standard result object returned for one analyzed advertisement."""

    ad_text: str
    cleaned_text: str
    ad_objective: str
    emotions: Dict[str, float]
    reward_score: float
    penalty_score: float
    raw_score: float
    pseudo_absolute_score: float
    hype_penalty_count: int
    final_score: float
    quality_status: str
    top_reward_emotions: List[Tuple[str, float]]
    top_penalty_emotions: List[Tuple[str, float]]
    dominant_emotion: str
    dominant_emotion_score: float
    recommendation_text: str
    emotion_driver_summary: str

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        for k, v in self.emotions.items():
            d[f"emotion_{k}"] = v
        d["top_reward_emotions"] = format_emotion_list(self.top_reward_emotions)
        d["top_penalty_emotions"] = format_emotion_list(self.top_penalty_emotions)
        return d


# ============================================================
# 5. Preprocessing and utility functions
# ============================================================

def clean_text(s: Any) -> str:
    """Minimal cleaning while preserving emotionally salient cues."""
    if pd.isna(s):
        return ""
    text = html.unescape(str(s))
    text = text.replace("\n", " ").replace("\r", " ")
    text = URL_RE.sub("", text)
    return re.sub(r"\s+", " ", text).strip()


def parse_dimensions(dim: Any) -> Tuple[Optional[int], Optional[int]]:
    """Parse '(300, 250)' / '300x250' / '300,250' into width and height."""
    if pd.isna(dim):
        return None, None
    s = str(dim).strip()
    m = re.search(r"(\d{2,4})\s*[,xX\*\s]\s*(\d{2,4})", s)
    if not m:
        return None, None
    return int(m.group(1)), int(m.group(2))


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if pd.isna(value):
            return default
        return float(value)
    except Exception:
        return default


def hype_penalty(text: str) -> int:
    """Count hype words that the final notebook penalizes during optimization."""
    t = str(text).lower()
    return sum(1 for word in HYPE_BAN_WORDS if word.lower() in t)


def preprocess_ads_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the same preprocessing features used in the final notebook."""
    out = df.copy()
    if "text" not in out.columns:
        # Allow external CSVs to use a common column name.
        for alt in ["ad_text", "original", "copy", "content"]:
            if alt in out.columns:
                out["text"] = out[alt]
                break
    if "text" not in out.columns:
        raise ValueError("Input dataframe must contain a text/ad_text/original/copy/content column.")

    out["cleaned_text"] = out["text"].apply(clean_text)
    if "dimensions" in out.columns:
        out[["width", "height"]] = out["dimensions"].apply(lambda x: pd.Series(parse_dimensions(x)))
    else:
        out["width"] = np.nan
        out["height"] = np.nan

    out["word_count"] = out["cleaned_text"].apply(lambda x: len(x.split()) if x else 0)
    out["char_count"] = out["cleaned_text"].apply(len)
    out["has_price"] = out["cleaned_text"].str.contains(r"[$€£]\s*\d|\d+\s*[$€£]", regex=True, na=False)
    out["has_percent"] = out["cleaned_text"].str.contains(r"\d+\s*%", regex=True, na=False)
    out["has_exclaim"] = out["text"].astype(str).str.contains(r"!", regex=True, na=False)
    out["has_question"] = out["text"].astype(str).str.contains(r"\?", regex=True, na=False)
    out = out[out["cleaned_text"].str.len() > 0].reset_index(drop=True)
    return out


# ============================================================
# 6. Objective classification
# ============================================================

def classify_ad_objective(row: pd.Series) -> str:
    """Rule-based ad objective classifier from the final notebook."""
    text = str(row.get("cleaned_text", row.get("text", ""))).lower()

    if any(x in text for x in [
        "sign up", "register", "join now", "book now", "get started",
        "free trial", "request a demo", "apply now", "subscribe",
    ]):
        return "lead_generation"

    if (
        bool(row.get("has_percent", False))
        or bool(row.get("has_price", False))
        or any(x in text for x in [
            "sale", "discount", "deal", "offer", "save", "off",
            "special price", "shop now", "buy now", "limited offer",
        ])
    ):
        return "promotional_offer"

    if any(x in text for x in [
        "limited time", "act now", "hurry", "ends soon",
        "today only", "don't miss", "don’t miss", "now",
    ]):
        return "urgency_cta"

    if any(x in text for x in [
        "trusted", "safe", "secure", "reliable", "support",
        "care", "protect", "confidence", "guaranteed",
    ]):
        return "trust_reassurance"

    if (
        bool(row.get("has_question", False))
        or any(x in text for x in [
            "did you know", "why", "how", "what if", "are you",
            "can you", "discover", "find out",
        ])
    ):
        return "engagement_curiosity"

    return DEFAULT_OBJECTIVE


def classify_objective_from_text(text: str) -> str:
    tmp = preprocess_ads_dataframe(pd.DataFrame({"text": [text]}))
    return classify_ad_objective(tmp.iloc[0])


# ============================================================
# 7. Emotion extraction
# ============================================================

@lru_cache(maxsize=1)
def load_goemotions_classifier(model_name: str = "SamLowe/roberta-base-go_emotions"):
    """Load the GoEmotions pipeline. This requires transformers and model access."""
    if pipeline is None:
        raise ImportError("transformers is not installed. Install requirements.txt first.")
    return pipeline(
        task="text-classification",
        model=model_name,
        tokenizer=model_name,
        top_k=None,
    )


def normalize_hf_outputs(outputs: Any) -> Dict[str, float]:
    """Convert HuggingFace GoEmotions output to a fixed emotion dictionary."""
    emotion_scores = {e: 0.0 for e in EMOTION_COLUMNS}

    # Typical output for one text may be: [[{'label':..., 'score':...}, ...]]
    if isinstance(outputs, list) and len(outputs) == 1 and isinstance(outputs[0], list):
        outputs = outputs[0]
    if isinstance(outputs, dict):
        outputs = [outputs]

    if isinstance(outputs, list):
        for item in outputs:
            if isinstance(item, dict) and "label" in item:
                label = str(item["label"])
                if label in emotion_scores:
                    emotion_scores[label] = safe_float(item.get("score", 0.0))

    return emotion_scores


# Transparent fallback used only when the GoEmotions model is unavailable.
# It keeps the app usable during a live demo, but the official methodology remains GoEmotions-based.
KEYWORD_TO_EMOTION: Dict[str, List[str]] = {
    "save": ["desire", "joy"],
    "discount": ["desire", "joy"],
    "offer": ["desire", "excitement"],
    "sale": ["desire", "joy"],
    "free": ["desire", "surprise"],
    "limited": ["excitement", "surprise"],
    "hurry": ["excitement", "nervousness"],
    "now": ["excitement"],
    "today": ["excitement"],
    "discover": ["curiosity"],
    "learn": ["curiosity", "approval"],
    "find out": ["curiosity", "surprise"],
    "trusted": ["approval", "relief"],
    "safe": ["relief", "caring"],
    "secure": ["relief", "approval"],
    "reliable": ["approval", "relief"],
    "support": ["caring", "relief"],
    "protect": ["caring", "relief"],
    "confidence": ["approval", "optimism"],
    "join": ["desire", "approval"],
    "register": ["desire", "approval"],
    "sign up": ["desire", "curiosity"],
    "book": ["desire"],
    "confusing": ["confusion", "annoyance"],
    "unclear": ["confusion"],
    "risk": ["fear", "nervousness"],
    "warning": ["fear", "nervousness"],
    "stress": ["nervousness", "sadness"],
    "danger": ["fear"],
}


def estimate_emotions_rule_based(text: str) -> Dict[str, float]:
    """Fallback emotion estimator for offline demo use."""
    cleaned = clean_text(text).lower()
    scores = {e: 0.0 for e in EMOTION_COLUMNS}

    for keyword, emotions in KEYWORD_TO_EMOTION.items():
        if keyword in cleaned:
            for emotion in emotions:
                if emotion in scores:
                    scores[emotion] += 0.18

    # Style cues inspired by the notebook's preservation of punctuation cues.
    exclaims = cleaned.count("!")
    questions = cleaned.count("?")
    if exclaims:
        scores["excitement"] += min(0.08 * exclaims, 0.30)
    if exclaims >= 3:
        scores["annoyance"] += 0.08
    if questions:
        scores["curiosity"] += min(0.12 * questions, 0.30)
    if re.search(r"\d+\s*%", cleaned):
        scores["desire"] += 0.15
        scores["joy"] += 0.08
    if re.search(r"[$€£]\s*\d|\d+\s*[$€£]", cleaned):
        scores["desire"] += 0.12

    # A little neutral signal exists for most ads.
    scores["neutral"] = max(scores["neutral"], 0.12)

    return {k: max(0.0, min(v, 1.0)) for k, v in scores.items()}


def extract_emotions(text: str, classifier: Any = None, use_fallback: bool = True) -> Dict[str, float]:
    """Extract GoEmotions scores, with optional rule-based fallback."""
    cleaned = clean_text(text)
    if not cleaned:
        return {e: 0.0 for e in EMOTION_COLUMNS}

    if classifier is not None:
        try:
            return normalize_hf_outputs(classifier(cleaned))
        except Exception:
            if not use_fallback:
                raise

    if use_fallback:
        return estimate_emotions_rule_based(cleaned)

    raise RuntimeError("No classifier was provided and fallback is disabled.")


# ============================================================
# 8. Scoring and explainability
# ============================================================

def compute_pseudo_absolute_score_from_emotions(
    emotions: Dict[str, float],
    objective: str,
) -> Tuple[float, float, float, float]:
    """
    Compute pseudo-absolute score exactly using the final notebook logic.

    raw_score = sum(reward emotions) - sum(penalty emotions)
    normalized = ((raw_score - min_possible) / (max_possible - min_possible)) * 100
    where max_possible = number of reward emotions and min_possible = -number of penalty emotions.
    """
    objective = objective if objective in objective_strategy else DEFAULT_OBJECTIVE
    rules = objective_strategy[objective]
    reward = list(set(rules["reward"]))
    penalty = list(set(rules["penalty"]))

    reward_score = sum(safe_float(emotions.get(e, 0.0)) for e in reward)
    penalty_score = sum(safe_float(emotions.get(e, 0.0)) for e in penalty)
    raw_score = reward_score - penalty_score

    max_possible = len(reward)
    min_possible = -len(penalty)
    normalized_score = ((raw_score - min_possible) / (max_possible - min_possible)) * 100
    normalized_score = max(0.0, min(100.0, normalized_score))
    return reward_score, penalty_score, raw_score, normalized_score


def compute_pseudo_absolute_score(row: pd.Series) -> float:
    """DataFrame-row version matching the notebook's compute_pseudo_absolute_score(row)."""
    objective = row.get("ad_objective", DEFAULT_OBJECTIVE)
    emotions = {e: safe_float(row.get(e, 0.0)) for e in EMOTION_COLUMNS}
    return compute_pseudo_absolute_score_from_emotions(emotions, objective)[-1]


def classify_quality(score: float) -> str:
    """Simple quality bands for app display."""
    if score >= 60:
        return "strong"
    if score >= 45:
        return "moderate"
    if score >= 35:
        return "needs_minor_improvement"
    return "needs_improvement"


def get_top_emotions(emotions: Dict[str, float], labels: Iterable[str], top_n: int = 3) -> List[Tuple[str, float]]:
    items = [(e, safe_float(emotions.get(e, 0.0))) for e in labels]
    items = [(e, v) for e, v in items if v > 0]
    return sorted(items, key=lambda x: x[1], reverse=True)[:top_n]


def format_emotion_list(items: List[Tuple[str, float]]) -> str:
    if not items:
        return "None"
    return ", ".join(f"{e}: {v:.3f}" for e, v in items)


def get_dominant_emotion(emotions: Dict[str, float]) -> Tuple[str, float]:
    if not emotions:
        return "None", 0.0
    emotion, value = max(emotions.items(), key=lambda kv: safe_float(kv[1]))
    return emotion, safe_float(value)


def build_recommendation(
    objective: str,
    base_score: float,
    final_score: float,
    reward_score: float,
    penalty_score: float,
    hype_count: int,
) -> str:
    """Generate a concise recommendation consistent with the objective strategy."""
    objective = objective if objective in objective_strategy else DEFAULT_OBJECTIVE
    strategy = objective_strategy[objective]

    recs: List[str] = []
    if final_score < 45:
        recs.append(f"Strengthen the ad using a {strategy['style']} while preserving the original meaning.")
    else:
        recs.append("The ad is reasonably aligned with its selected marketing objective.")

    if reward_score < max(0.8, len(set(strategy["reward"])) * 0.08):
        recs.append(f"Increase focus emotions such as {', '.join(strategy['focus'][:3])}.")
    if penalty_score > max(0.4, len(set(strategy["penalty"])) * 0.06):
        recs.append(f"Reduce avoided emotions such as {', '.join(strategy['avoid'][:3])}.")
    if hype_count > 0:
        recs.append("Remove exaggerated hype words because they reduce the final score.")

    return " ".join(recs[:3])


def build_emotion_driver_summary(
    objective: str,
    reward_items: List[Tuple[str, float]],
    penalty_items: List[Tuple[str, float]],
    final_score: float,
) -> str:
    return (
        f"Objective: {objective}. Score: {final_score:.2f}. "
        f"Top reward drivers: {format_emotion_list(reward_items)}. "
        f"Top penalty drivers: {format_emotion_list(penalty_items)}."
    )


def score_ad_text(
    text: str,
    objective: Optional[str] = None,
    classifier: Any = None,
    use_fallback: bool = True,
) -> AdScoreResult:
    """Analyze and score one external advertisement."""
    cleaned = clean_text(text)
    obj = objective or classify_objective_from_text(cleaned)
    if obj not in objective_strategy:
        obj = DEFAULT_OBJECTIVE

    emotions = extract_emotions(cleaned, classifier=classifier, use_fallback=use_fallback)
    reward_score, penalty_score, raw_score, base_score = compute_pseudo_absolute_score_from_emotions(emotions, obj)

    hype_count = hype_penalty(cleaned)
    final_score = max(0.0, min(100.0, base_score - (hype_count * 2.0)))
    quality = classify_quality(final_score)

    rules = objective_strategy[obj]
    top_reward = get_top_emotions(emotions, rules["reward"])
    top_penalty = get_top_emotions(emotions, rules["penalty"])
    dominant, dominant_value = get_dominant_emotion(emotions)

    recommendation = build_recommendation(obj, base_score, final_score, reward_score, penalty_score, hype_count)
    summary = build_emotion_driver_summary(obj, top_reward, top_penalty, final_score)

    return AdScoreResult(
        ad_text=str(text),
        cleaned_text=cleaned,
        ad_objective=obj,
        emotions=emotions,
        reward_score=reward_score,
        penalty_score=penalty_score,
        raw_score=raw_score,
        pseudo_absolute_score=base_score,
        hype_penalty_count=hype_count,
        final_score=final_score,
        quality_status=quality,
        top_reward_emotions=top_reward,
        top_penalty_emotions=top_penalty,
        dominant_emotion=dominant,
        dominant_emotion_score=dominant_value,
        recommendation_text=recommendation,
        emotion_driver_summary=summary,
    )


# Backward-compatible alias used by earlier app versions.
score_external_ad = score_ad_text


# ============================================================
# 9. Groq generation and optimization
# ============================================================

def parse_json_safely(text: str) -> Optional[Dict[str, Any]]:
    """Parse a JSON object from an LLM response robustly."""
    if text is None:
        return None
    raw = str(text).strip().replace("```json", "").replace("```", "").strip()
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if match:
        raw = match.group(0)
    try:
        return json.loads(raw)
    except Exception:
        cleaned = re.sub(r",\s*([}\]])", r"\1", raw)
        try:
            return json.loads(cleaned)
        except Exception:
            return None


def build_groq_prompt(
    text: str,
    objective: str,
    examples: Optional[pd.DataFrame] = None,
    best_ad: Optional[str] = None,
    best_score: Optional[float] = None,
    history: Optional[List[float]] = None,
) -> str:
    """Build the same strict advertising-editor prompt used in the final notebook."""
    strategy = objective_strategy[objective]
    examples_prompt = ""

    if examples is not None and not examples.empty:
        examples_prompt += "\nHere are examples of how weak ads were successfully rewritten for this objective:\n"
        for _, row in examples.head(3).iterrows():
            original = row.get("original", row.get("cleaned_text", ""))
            best = row.get("best", row.get("optimized", ""))
            if original and best:
                examples_prompt += f'- Original Weak Ad: "{original}"\n  Optimized Success Version: "{best}"\n\n'

    prompt = f"""
You are a strict advertising editor.

CRITICAL RULES:
- DO NOT add new claims
- DO NOT exaggerate numbers
- DO NOT invent offers
- Keep same meaning exactly
- No hype language
- No fake urgency

{examples_prompt}

ORIGINAL AD TEXT TO REWRITE:
"{text}"

OBJECTIVE: {objective}
STYLE: {strategy['style']}
FOCUS: {strategy['focus']}
AVOID: {strategy['avoid']}

TASK:
Rewrite the original ad in 3 versions improving emotional alignment ONLY.
MAX 25 WORDS EACH.
"""
    if best_ad:
        prompt += f"\nCURRENT BEST:\n{best_ad}\n\nCURRENT SCORE:\n{best_score}\n"
    if history:
        prompt += f"\nSCORE HISTORY:\n{history}\n"

    prompt += '\nReturn JSON ONLY:\n{"ads": ["a1", "a2", "a3"]}\n'
    return prompt


def generate_ads_groq(
    text: str,
    objective: str,
    api_key: str,
    model: str = "llama-3.1-8b-instant",
    examples: Optional[pd.DataFrame] = None,
    best_ad: Optional[str] = None,
    best_score: Optional[float] = None,
    history: Optional[List[float]] = None,
) -> List[str]:
    """Generate three optimized ad variants with Groq. No key is stored."""
    if Groq is None:
        raise ImportError("groq package is not installed. Install requirements.txt first.")
    if not api_key:
        raise ValueError("A Groq API key is required for generation.")

    client = Groq(api_key=api_key)
    prompt = build_groq_prompt(text, objective, examples, best_ad, best_score, history)

    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7,
    )
    content = response.choices[0].message.content.strip()
    parsed = parse_json_safely(content)
    if not parsed:
        return []
    ads = parsed.get("ads", [])
    return [clean_text(a) for a in ads if isinstance(a, str) and clean_text(a)]


def evaluate_candidate_ads(
    ads: List[str],
    objective: str,
    classifier: Any = None,
    use_fallback: bool = True,
) -> List[AdScoreResult]:
    return [score_ad_text(ad, objective=objective, classifier=classifier, use_fallback=use_fallback) for ad in ads]


def optimize_ad_with_groq(
    text: str,
    objective: str,
    api_key: str,
    classifier: Any = None,
    examples: Optional[pd.DataFrame] = None,
    n_iterations: int = 1,
    model: str = "llama-3.1-8b-instant",
    use_fallback: bool = True,
) -> Dict[str, Any]:
    """Generate and score optimized versions. Keeps the best version only if it improves."""
    original_result = score_ad_text(text, objective=objective, classifier=classifier, use_fallback=use_fallback)
    best_ad = original_result.cleaned_text
    best_result = original_result
    history = [original_result.final_score]
    all_candidates: List[Dict[str, Any]] = []

    for _ in range(max(1, n_iterations)):
        ads = generate_ads_groq(
            text=clean_text(text),
            objective=objective,
            api_key=api_key,
            model=model,
            examples=examples,
            best_ad=best_ad,
            best_score=best_result.final_score,
            history=history,
        )
        scored = evaluate_candidate_ads(ads, objective, classifier=classifier, use_fallback=use_fallback)
        for result in scored:
            all_candidates.append(result.to_dict())
            if result.final_score > best_result.final_score:
                best_result = result
                best_ad = result.cleaned_text
        history.append(best_result.final_score)

    return {
        "original_result": original_result.to_dict(),
        "best_result": best_result.to_dict(),
        "improved": best_result.final_score > original_result.final_score,
        "score_uplift": best_result.final_score - original_result.final_score,
        "history": history,
        "candidates": all_candidates,
    }


# ============================================================
# 10. Batch analysis and local knowledge base helpers
# ============================================================

def analyze_dataframe(
    df: pd.DataFrame,
    text_column: str,
    objective_column: Optional[str] = None,
    classifier: Any = None,
    use_fallback: bool = True,
) -> pd.DataFrame:
    """Analyze a CSV/DataFrame of external ads using the final pipeline."""
    rows: List[Dict[str, Any]] = []
    for idx, row in df.iterrows():
        text = row.get(text_column, "")
        objective = None
        if objective_column and objective_column in df.columns:
            value = str(row.get(objective_column, "")).strip()
            if value in objective_strategy:
                objective = value
        result = score_ad_text(text, objective=objective, classifier=classifier, use_fallback=use_fallback)
        result_dict = result.to_dict()
        result_dict["input_row"] = idx
        rows.append(result_dict)
    return pd.DataFrame(rows)


def load_optimized_results(data_dir: str | Path = "data") -> Dict[str, pd.DataFrame]:
    """Load optional optimized-result CSV files from a local data directory."""
    data_dir = Path(data_dir)
    results: Dict[str, pd.DataFrame] = {}
    for objective in OBJECTIVES:
        path = data_dir / f"{objective}_results_optimized.csv"
        if path.exists():
            try:
                results[objective] = pd.read_csv(path)
            except Exception:
                pass
    return results


__all__ = [
    "EMOTION_COLUMNS", "objective_strategy", "OBJECTIVES", "DEFAULT_OBJECTIVE",
    "clean_text", "preprocess_ads_dataframe", "classify_ad_objective", "classify_objective_from_text",
    "load_goemotions_classifier", "extract_emotions", "estimate_emotions_rule_based",
    "compute_pseudo_absolute_score", "compute_pseudo_absolute_score_from_emotions",
    "score_ad_text", "score_external_ad", "analyze_dataframe", "generate_ads_groq",
    "optimize_ad_with_groq", "load_optimized_results", "AdScoreResult",
]
