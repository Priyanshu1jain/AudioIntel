"""
fusion.py — Feature Fusion and Urgency Scoring
----------------------------------------------
Combines outputs from Model B (Environment) and SER (Emotion) to calculate
a final urgency score, and formats a structured prompt for the LLM.
"""

DANGER_WEIGHTS = {
    # Critical (1.0)
    "explosion": 1.0,
    "fire alarm": 1.0,
    "emergency siren": 1.0,
    "emergency vehicle approaching": 1.0,
    
    # High (0.8)
    "aggressive crowd": 0.8,
    "glass breaking": 0.8,
    "jackhammer drilling": 0.8,
    "background construction noise": 0.7,
    
    # Medium (0.4)
    "heavy traffic": 0.4,
    "crowd noise": 0.4,
    "heavy engine idling": 0.4,
    "metal clanging": 0.4,
    
    # Low (0.1)
    "dog barking": 0.1,
    "phone ringing": 0.1,
    "strong wind": 0.1,
    "birds chirping": 0.1,
    "ambient static": 0.1
}

EMOTION_BOOSTS = {
    "fearful": 0.25,
    "angry": 0.25,
    "surprised": 0.10,
    "disgust": 0.10,
    "neutral": 0.0,
    "calm": 0.0,
    "happy": 0.0,
    "sad": 0.0
}

def calculate_urgency(events: list, emotion: str) -> tuple:
    """
    Calculate the urgency level and score based on environmental events and emotion.
    
    Args:
        events: list of dicts, e.g., [{"label": "emergency siren", "confidence": 0.82}]
        emotion: str, e.g., "fearful"
        
    Returns:
        tuple: (urgency_level (str), final_score (float))
    """
    env_score = 0.0
    for event in events:
        label = event.get("label", "").lower()
        confidence = event.get("confidence", 0.0)
        weight = DANGER_WEIGHTS.get(label, 0.0)
        score = confidence * weight
        if score > env_score:
            env_score = score
            
    emotion_boost = EMOTION_BOOSTS.get(emotion.lower(), 0.0)
    
    final_score = min(env_score + emotion_boost, 1.0)
    
    if final_score >= 0.75:
        level = "HIGH"
    elif final_score >= 0.45:
        level = "MID"
    elif final_score >= 0.20:
        level = "LOW"
    else:
        level = "VERY LOW"
        
    return level, round(final_score, 3)

def generate_context_prompt(transcript: str, emotion: str, events: list, urgency_level: str) -> str:
    """
    Generate a structured text prompt for the LLM based on all fused features.
    """
    event_descriptions = [f"{e['label']} (confidence: {e['confidence']})" for e in events]
    events_str = ", ".join(event_descriptions) if event_descriptions else "None detected"
    
    prompt = (
        f"You are an AI assistant analyzing an audio recording. "
        f"Based on the following data, write a short, concise, and natural language summary of the situation (2-3 sentences max). "
        f"State what is happening and the overall urgency.\n\n"
        f"Data:\n"
        f"- Spoken Transcript: \"{transcript}\"\n"
        f"- Speaker's Emotion: {emotion}\n"
        f"- Background Sounds Detected: {events_str}\n"
        f"- Calculated Urgency Level: {urgency_level}\n\n"
        f"Summary:"
    )
    return prompt

def fuse_features(transcript: str, emotion: dict, env_result: dict) -> dict:
    """
    Combine all module outputs into a unified result dictionary.
    """
    events = env_result.get("events", [])
    emotion_label = emotion.get("label", "neutral")
    
    urgency_level, urgency_score = calculate_urgency(events, emotion_label)
    
    context_prompt = generate_context_prompt(transcript, emotion_label, events, urgency_level)
    
    return {
        "transcript": transcript,
        "emotion": emotion,
        "events": events,
        "urgency_level": urgency_level,
        "urgency_score": urgency_score,
        "context_prompt": context_prompt
    }
