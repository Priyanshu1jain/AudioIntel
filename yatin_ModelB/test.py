import json
import time
from classifier import classify_environmental_sounds

# 1. Run the classifier (Threshold set to 0.20 as optimized)
env_sound_output = classify_environmental_sounds(
    audio_path="sample_audio/test1.wav", 
    top_k=5, 
    confidence_threshold=0.20
)

# 2. Convert the returned JSON string back into a dictionary
output_dict = json.loads(env_sound_output)

# 3. Generate a unique filename using the current Unix timestamp
timestamp = int(time.time())
output_filename = f"env_sound_results_{timestamp}.json"

# 4. Dump the dictionary into the new JSON file with human-readable formatting
with open(output_filename, "w") as f:
    json.dump(output_dict, f, indent=2)

print(f"Success! Output saved without overwriting to: {output_filename}")