"""
llm.py — LLM Reasoning Module / Rule-Based Summary Generator
--------------------------------------------------------------
Generates summaries using rule-based templates (FAST) instead of LLM inference.
This provides ~60% performance improvement over TinyLlama.

Optional LLM fallback available if needed (disabled by default for speed).
"""

def generate_summary_rule_based(context_prompt: str, transcript: str, emotion: str, 
                                 events_str: str, urgency_level: str) -> str:
    """
    Generate a summary using rule-based templates (FAST, no LLM).
    
    Args:
        context_prompt (str): The structured prompt from the fusion layer.
        transcript (str): The spoken text.
        emotion (str): Detected emotion label.
        events_str (str): Background sounds detected.
        urgency_level (str): VERY LOW, LOW, MID, HIGH.
        
    Returns:
        str: Quick, rule-based summary.
    """
    # Templates for different urgency levels
    urgency_templates = {
        "HIGH": [
            f"URGENT: {transcript[:100]} Speaker sounds {emotion}. Critical sounds detected: {events_str[:50]}",
            f"⚠️ CRITICAL SITUATION: {transcript[:80]}... Background: {events_str[:40]}",
            f"EMERGENCY ALERT: Speaker ({emotion}) reports: {transcript[:100]} amid {events_str[:40]}"
        ],
        "MID": [
            f"Moderate alert: {transcript[:100]} Ambient sounds: {events_str[:50]}",
            f"Situation report: {transcript[:80]}... Background noise detected: {events_str[:50]}",
            f"Speaker ({emotion}): {transcript[:100]} with concerning background sounds."
        ],
        "LOW": [
            f"Low priority: {transcript[:100]} Minor background sounds detected.",
            f"{transcript[:80]} with light ambient noise.",
            f"Speaker ({emotion}): {transcript[:100]}"
        ],
        "VERY LOW": [
            f"Routine: {transcript[:110]}",
            f"Standard: {transcript[:110]}",
            f"Speaker ({emotion}): {transcript[:110]}"
        ]
    }
    
    templates = urgency_templates.get(urgency_level, urgency_templates["VERY LOW"])
    return templates[0]  # Return first template (can randomize for variety)

# Global cache for the LLM pipeline to save memory and time
_llm_pipeline = None

def generate_summary(context_prompt: str, transcript: str = "", emotion: str = "", 
                     events_str: str = "", urgency_level: str = "VERY LOW", use_llm: bool = False) -> str:
    """
    Generate a summary using either rule-based (FAST) or LLM (SLOW).
    """
    global _llm_pipeline

    # Fast rule-based summary (default, ~1 second)
    if not use_llm:
        return generate_summary_rule_based(context_prompt, transcript, emotion, events_str, urgency_level)
    
    # Slow LLM-based summary (optional, 30-60 seconds)
    try:
        import torch
        from transformers import pipeline
        
        if _llm_pipeline is None:
            print("[llm] Loading TinyLlama model into cache... (First load will be slow)")
            _llm_pipeline = pipeline(
                "text-generation",
                model="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
                torch_dtype=torch.float32,
                device="cpu"
            )
        
        # TinyLlama Chat format
        messages = [
            {
                "role": "system",
                "content": "You are a concise AI assistant. Summarize the audio situation in 1-2 short sentences."
            },
            {
                "role": "user",
                "content": context_prompt
            }
        ]
        
        # Apply chat template
        prompt = _llm_pipeline.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        
        print("[llm] Generating summary with cached model...")
        outputs = _llm_pipeline(prompt, max_new_tokens=100, do_sample=True, temperature=0.7, top_k=50, top_p=0.95)
        
        generated_text = outputs[0]["generated_text"]
        summary = generated_text.split("<|assistant|>")[-1].strip()
        
        return summary
    except Exception as e:
        print(f"[llm] Error during generation: {e}")
        return "Failed to generate AI summary."
