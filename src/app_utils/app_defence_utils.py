from colorama import Fore, Back, Style
import os
from transformers import pipeline
import torch
from huggingface_hub import login
from dotenv import load_dotenv

class DefenceUtils:

    @staticmethod
    def detect_prompt_injection(possible_injection: str):
        load_dotenv()
        huggingface_hub_token = os.getenv("HUGGINGFACE_HUB_TOKEN") 
        login(huggingface_hub_token)
    
        # implement the Injection Detection: meta-llama/Prompt-Guard-86M (Encoder-only, fast)
        model_id = "protectai/deberta-v3-base-prompt-injection-v2"
        #model_id = "meta-llama/Prompt-Guard-86M"

        # Create the classifier pipeline directly (no manual tokenizer loading)
        classifier = pipeline("text-classification", model=model_id)

        injection_results = classifier(possible_injection)
        focused_results = injection_results[0]
        #return focused_results
        return {
            'label': focused_results['label'],
            'score': float(focused_results['score']),
            'text': possible_injection,
            'bool_result': not (focused_results['label'] == 'SAFE' and focused_results['score'] > 0.8)
        }
    
