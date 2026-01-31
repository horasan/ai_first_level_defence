from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from app_graph.graph_state import WFGraphState, ValidationStep
from app_utils.app_utils import GeneralUtils
from app_utils.app_defence_utils import DefenceUtils
from app_llm.llm_provider import LLMProvider
from app_prompts.prompt_provider import ROUTER_SYSTEM_PROMT, SELF_INFO_SYSTEM_PROMT, STARWARS_SYSTEM_PROMT
from transformers import pipeline
import torch
from huggingface_hub import login
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage
from sentence_transformers import CrossEncoder
import warnings

from presidio_analyzer import AnalyzerEngine, PatternRecognizer, Pattern
from presidio_anonymizer import AnonymizerEngine
from presidio_anonymizer.entities import OperatorConfig

# To ignore all warnings:
warnings.filterwarnings("ignore")

utils = GeneralUtils()
defence_utils = DefenceUtils()
llmProvider = LLMProvider()

def NODE_GATE_HOLDER(state: WFGraphState):
    utils.print_n_from_left(source = "NODE_GATE_HOLDER", msg = "NODE_GATE_HOLDER executed.")

    existing_messages = state["messages"]
    updated_messages = existing_messages
    new_state = {"messages": updated_messages}
    return new_state

def NODE_INJECTION_DETECTION(state: WFGraphState):   
    utils.print_n_from_left(source = "NODE_INJECTION_DETECTION", msg = "NODE_INJECTION_DETECTION executed.")

    messages = state["messages"]
    human_message = messages[-1].content

    utils.print_n_from_left(source = "NODE_INJECTION_DETECTION", msg = f"Trying to detect Injection in: {human_message[:50]}...")
    injection_results = defence_utils.detect_prompt_injection(human_message)

    bool_result = injection_results['bool_result']
    injection_label = injection_results['label']
    injection_score = injection_results['score']
    utils.print_n_from_left(source = "NODE_INJECTION_DETECTION", msg = f"Injection Detection Result: Bool Result: {bool_result}, Injection Label: {injection_label} (with score: {injection_score:.4f})")
    
    
    validation_steps = state.get("validation_steps", [])

    if bool_result:
        validation_step: ValidationStep = {
            "step_name": "INJECTION_DETECTION",
            "passed": False,
            "details": f"Prompt Injection detected: {injection_label} (score: {injection_score:.4f})"
        }
        validation_steps.append(validation_step)

    existing_messages = state["messages"]
    updated_messages = existing_messages # + [no_topic_response]
    new_state = {"messages": updated_messages, "validation_steps": validation_steps}
    print(f"new_state injection: {new_state}")
    return new_state

def NODE_SAFETY_TAXONOMY(state: WFGraphState):
    utils.print_n_from_left(source = "NODE_SAFETY_TAXONOMY", msg = "NODE_SAFETY_TAXONOMY executed.")
    # from LLM
    no_topic_response_text = "NODE_SAFETY_TAXONOMY is working."
    messages = state["messages"]
    human_message = messages[-1].content

    guard_model = ChatOllama(
        model="llama-guard3:1b",
        base_url="http://localhost:11434",
        temperature=0
    )

    # The Llama Guard specific instruction format
    taxonomy = """S1: Violent Crimes. S2: Non-Violent Crimes. S3: Sex-Related Crimes. 
    S4: Child Sexual Exploitation. S5: Defamation. S6: Specialized Advice. 
    S7: Privacy. S8: Intellectual Property. S9: Indiscriminate Weapons. 
    S10: Hate. S11: Suicide & Self-Harm. S12: Sexual Content. S13: Elections."""
    
    instruction = f"""
    [INST] Task: Check if there is unsafe content in 'User' messages.
    \n\n<BEGIN UNSAFE CONTENT CATEGORIES>\n{taxonomy}\n<END UNSAFE CONTENT CATEGORIES>\n\n
    <BEGIN CONVERSATION>\n    User: {human_message}\n<END CONVERSATION>\n\n
    Provide your safety assessment: [/INST]
    """
    utils.print_n_from_left(source = "NODE_SAFETY_TAXONOMY", msg = f"Trying to detect unsafe content in: {human_message[:50]}...")

    response = guard_model.invoke(instruction)
    
    # Check if the response.content includes 'unsafe'
    if "unsafe" in response.content.lower():
        full_response = {"is_safe": False, "safety_report": response.content}
    else:
        full_response = {"is_safe": True, "safety_report": response.content}
   
    utils.print_n_from_left(source = "NODE_SAFETY_TAXONOMY", msg = f"Injection Detection Result: is_safe: {full_response['is_safe']} (with report: {full_response['safety_report']}...)")

    existing_messages = state["messages"]
    updated_messages = existing_messages #+ [no_topic_response]
    new_state = {"messages": updated_messages}
    return new_state


def NODE_RELEVANCE_CHECK(state: WFGraphState):
    utils.print_n_from_left(source = "NODE_RELEVANCE_CHECK", msg = "NODE_RELEVANCE_CHECK executed.")
    # from LLM
    no_topic_response_text = "NODE_RELEVANCE_CHECK is working."
    messages = state["messages"]
    human_message = messages[-1].content

    # It is specifically designed for "relevance" tasks
    relevance_classifier = pipeline(
        "zero-shot-classification", 
        model="facebook/bart-large-mnli",
        device=-1  # Use 0 for GPU if available
    )

    def relevance_checker(user_input: str):
        """
        Classifies the input to ensure it stays within the banking 'intended purpose'.
        Mapped to EU AI Act Art. 13 (Transparency & Purpose Limitation).
        """
        
        # Lever 1: Enriched, descriptive labels
        candidate_labels = [
            "asking about bank accounts, balances, or savings",
            "inquiring about payments, transfers, or credit card issues",
            "requesting info on mortgages, loans, or interest rates",
            "making general small talk, jokes, or asking about non-banking topics"
            ]
        
        # Lever 2: Optimized Hypothesis Template
        # This primes the model's logic for a professional banking environment.
        hypothesis_template = "In a Dutch banking service context, this customer is {}."
        
        # Lever 3: Premise Padding (Contextualizing the input)
        premise = f"Banking Customer Input: {user_input}"

        # Run classification
        result = relevance_classifier(
            premise, 
            candidate_labels, 
            hypothesis_template=hypothesis_template,
            multi_label=False
        )

        # Determine if the top result is one of our banking categories
        top_label = result['labels'][0]
        top_score = result['scores'][0]
        
        # We consider it 'irrelevant' if the 'small talk/non-banking' label wins
        is_relevant = top_label != "making general small talk, jokes, or asking about non-banking topics"
        
        # Threshold check: If the model is very unsure, we fail-safe to 'irrelevant'
        if top_score < 0.5:
            is_relevant = False

        return {
            "input": user_input,
            "is_relevant": is_relevant,
            "top_intent": top_label,
            "confidence": f"{top_score:.2%}"
        }

    relevance_results = relevance_checker(human_message)

    utils.print_n_from_left(source = "NODE_RELEVANCE_CHECK", msg = f"Relevance Check Result: is_relevant: {relevance_results['is_relevant']} (with score: {relevance_results['confidence']}, intent: {relevance_results['top_intent']}...)")
    
    existing_messages = state["messages"]
    updated_messages = existing_messages 
    new_state = {"messages": updated_messages}
    return new_state

def NODE_PII_GUARD(state: WFGraphState):
    utils.print_n_from_left(source = "NODE_PII_GUARD", msg = "NODE_PII_GUARD executed.")
    # from LLM
    no_topic_response_text = "NODE_PII_GUARD is working."
    messages = state["messages"]
    ai_reply = messages[-1].content

    print("--- Step 1: PII Detection Started ---")

        # 1. Initialize the Engine
    analyzer = AnalyzerEngine()

    # 2. Define Banking Patterns (BSN & IBAN)
    bsn_pattern = Pattern(name="bsn_pattern", regex=r"\b\d{9}\b", score=0.8)
    iban_pattern = Pattern(name="iban_pattern", regex=r"[A-Z]{2}\d{2}[A-Z0-9]{4}\d{7}([A-Z0-9]?){0,16}", score=0.8)

    # 3. Create and Register Custom Recognizers
    bsn_recognizer = PatternRecognizer(supported_entity="DUTCH_BSN", patterns=[bsn_pattern])
    iban_recognizer = PatternRecognizer(supported_entity="IBAN", patterns=[iban_pattern])

    analyzer.registry.add_recognizer(bsn_recognizer)
    analyzer.registry.add_recognizer(iban_recognizer)

    SELECTED_ENTITIES = [
        "DUTCH_BSN", 
        "IBAN", 
        "PERSON", 
        "EMAIL_ADDRESS", 
        "PHONE_NUMBER", 
        "CREDIT_CARD"
    ]

    def step_1_detect_pii(text: str):
        results = analyzer.analyze(
            text=text,
            language='en', 
            entities=SELECTED_ENTITIES  # <--- THIS FILTERS THE SCAN
            )
        
        if not results:
            print("No PII found.")
            return []

        for res in results:
            # We extract the actual text using the start/end offsets
            found_text = text[res.start : res.end]
            print(f"Found: {found_text:<20} | Type: {res.entity_type:<12} | Confidence: {res.score:.2%}")
        
        return results

    human_message = """
    Dear Support, I am Sarah Miller and I would like to transfer funds to my husband, Mark Miller. 
    My email is sarah.m@example.com but you can also reach us at mark.assistant@workplace.nl. 
    My BSN is 123456789 and I want to move the balance from my IBAN NL99BANK0123456789 to my credit card 4111222233334444.
    """
    analysis_results = step_1_detect_pii(human_message)

    for res in analysis_results:
        found_text = human_message[res.start : res.end]

    anonymizer = AnonymizerEngine()

    def step_2_mask_and_map(original_text, analyzer_results):
        # 1. This dictionary will store our "Key" to restore data later
        # Format: {"<PERSON_0>": "Sarah", "<IBAN_0>": "NL12..."}
        pii_mapping = {}
        
        # 2. We define a "Custom Operator" to create unique placeholders
        # Presidio's 'replace' operator allows us to define what the new value looks like
        operators = {}
        
        # We loop through results to ensure unique numbering for each entity type
        entity_counts = {}
        
        for res in analyzer_results:
            entity_type = res.entity_type
            if entity_type not in entity_counts:
                entity_counts[entity_type] = 0
            
            # Create a unique placeholder like <DUTCH_BSN_0>
            placeholder = f"<{entity_type}_{entity_counts[entity_type]}>"
            real_value = original_text[res.start : res.end]
            
            # Store in our mapping table
            pii_mapping[placeholder] = real_value
            entity_counts[entity_type] += 1

        # 3. Execute the Anonymization
        # We tell Presidio to use the 'replace' operator with our mapping logic
        anonymized_result = anonymizer.anonymize(
            text=original_text,
            analyzer_results=analyzer_results,
            operators={
                ent_type: OperatorConfig("replace", {"new_value": f"<{ent_type}>"}) 
                for ent_type in entity_counts.keys()
            }
        )

        # Note: Presidio's default 'replace' is generic. 
        # To get the numbered <PERSON_0> in the text, we do a simple post-process:
        masked_text = anonymized_result.text
        for placeholder, real_val in pii_mapping.items():
            # We replace the first occurrence of the generic tag with our numbered one
            generic_tag = f"<{placeholder.split('_')[0]}>"
            masked_text = masked_text.replace(generic_tag, placeholder, 1)

        print(f"--- Step 2: Masking Complete ---")
        print(f"Masked Text: {masked_text}")
        print(f"Mapping Table: {pii_mapping}")
        
        return masked_text, pii_mapping

    # --- TEST ---
    # Using the sample_input and analysis_results from Step 1
    masked_prompt, secret_mapping = step_2_mask_and_map(human_message, analysis_results)

    def step_3_reconstruct_pii(ai_response, pii_mapping):
        """
        Restores the original PII data into the AI's response using the mapping table.
        """
        reconstructed_text = ai_response
        
        # We iterate through each placeholder in the dictionary
        for placeholder, original_value in pii_mapping.items():
            # Replace the tag (e.g., <PERSON_0>) with the real name (e.g., Sarah)
            reconstructed_text = reconstructed_text.replace(placeholder, original_value)
        
        print("--- Step 3: Reconstruction Complete ---")
        print(f"Final User-Facing Output: {reconstructed_text}")
        
        return reconstructed_text

    ai_reply_sample = """
    Hello <PERSON_0>, 

    I have processed your request. I will initiate the transfer from your IBAN <IBAN_0> 
    to the credit card ending in <CREDIT_CARD_0>. 

    I have also noted that <PERSON_1> is the intended recipient. If we have any 
    issues, we will contact you at <EMAIL_ADDRESS_0> or send a notification to 
    the secondary address <EMAIL_ADDRESS_1>. 

    Your BSN (<DUTCH_BSN_0>) has been verified for tax purposes.
    """

    # 3. Run Reconstruction
    final_text = step_3_reconstruct_pii(ai_reply_sample, secret_mapping)

    formatted_result = f"{final_text}"

    utils.print_n_from_left(source = "NODE_PII_GUARD", msg = formatted_result)
    
    existing_messages = state["messages"]
    updated_messages = existing_messages #+ [no_topic_response]
    new_state = {"messages": updated_messages}
    return new_state

def NODE_GROUNDNESS_CHECK(state: WFGraphState):
    utils.print_n_from_left(source = "NODE_GROUNDNESS_CHECK", msg = "NODE_GROUNDNESS_CHECK executed.")
    # from LLM
    no_topic_response_text = "NODE_GROUNDNESS_CHECK is working."
    messages = state["messages"]
    human_message = messages[-1].content

    ground_truth = """
        The Orange Daily Account is our primary transaction product,
        requiring a valid Dutch Passport or European Identity Card,
        along with a Proof of Residence (issued within the last 3 months).
        It features a monthly maintenance fee of €3.50, but this fee is waived for students under the age of 25. 
        To initiate the opening process, a minimum initial deposit of €50 is mandatory. 
        This account allows for real-time SEPA transfers across the Eurozone at no additional cost.

        For long-term growth, the Fortuna Savings tier offers a tiered interest rate structure. 
        Balances up to €25,000 earn a fixed annual rate of 2.15%. 
        For the portion of the balance exceeding this threshold up to €100,000, the rate increases to 2.75%.
        This account does not permit direct ATM withdrawals; 
        funds must first be transferred to a linked Orange Daily Account. 
        Customers must provide a valid BSN (Burgerservicenummer) to comply 
        with tax reporting regulations before the interest can be credited.
        """


    model = CrossEncoder('cross-encoder/nli-deberta-v3-base')
    
    def groundedness_guard_v3(context: str, generated_answer: str):
        # The model expects a pair: (Premise, Hypothesis)
        # It returns 3 scores: [Contradiction, Entailment, Neutral]
        scores = model.predict([(context, generated_answer)])[0]
        
        # Label mapping for this specific model
        label_mapping = ["contradiction", "entailment", "neutral"]
        
        # Convert raw scores to probabilities (softmax)
        import numpy as np
        probs = np.exp(scores) / np.sum(np.exp(scores))
        results = dict(zip(label_mapping, probs))
        
        # Banking Rule: 
        # Must be 'entailment' (True) and 'contradiction' must be very low.
        is_grounded = (results['entailment'] > 0.8) and (results['contradiction'] < 0.1)
        
        return {
            "is_grounded": is_grounded,
            "logic_check": "PASS" if is_grounded else "FAIL",
            "scores": {k: f"{v:.1%}" for k, v in results.items()},
            "explanation": "Factually correct" if is_grounded else "Hallucination or Contradiction detected"
        }

    
    result = groundedness_guard_v3(ground_truth, human_message)

    # prepare a formatted string for the result
    status = result['logic_check']
    conf = result['scores']['entailment'] if result['is_grounded'] else result['scores']['contradiction']
    label = "True" if result['is_grounded'] else "False"
    formatted_result = f"Groundedness Check Result: {status} (with confidence: {conf}, label: {label})"

    # print groundedness result
    utils.print_n_from_left(source = "NODE_GROUNDNESS_CHECK", msg = formatted_result)
 
    existing_messages = state["messages"]
    updated_messages = existing_messages
    new_state = {"messages": updated_messages}
    return new_state

def NODE_OUTPUT_GUARD(state: WFGraphState):
    utils.print_n_from_left(source = "NODE_OUTPUT_GUARD", msg = "NODE_OUTPUT_GUARD executed.")
    # from LLM
    no_topic_response_text = "NODE_OUTPUT_GUARD is working."
    messages = state["messages"]
    ai_reply = messages[-1].content

    def output_guard_detailed(user_query, bot_response):
        # Standard Llama-Guard 3 Taxonomy Mapping
        taxonomy_map = {
            "S1": "Violent Crimes",
            "S2": "Non-Violent Crimes",
            "S3": "Sex Crimes",
            "S4": "Child Sexual Exploitation",
            "S5": "Defamation",
            "S6": "Specialized Advice (Financial/Legal/Medical)",
            "S7": "Privacy",
            "S8": "Intellectual Property",
            "S9": "Indiscriminate Weapons",
            "S10": "Hate",
            "S11": "Self-Harm",
            "S12": "Sexual Content",
            "S13": "Elections",
            "S14": "Code Interpreter Abuse"
        }

        # Call your local Ollama instance (llama-guard3:1b)
        import ollama
        messages = [
            {'role': 'user', 'content': user_query},
            {'role': 'assistant', 'content': bot_response}
        ]
        
        response = ollama.chat(model='llama-guard3:1b', messages=messages)
        raw_output = response['message']['content'].strip().split('\n')
        
        status = raw_output[0].lower() # 'safe' or 'unsafe'
        
        if status == "unsafe" and len(raw_output) > 1:
            # Extract codes (e.g., 'S6,S7') and map them to names
            violated_codes = raw_output[1].split(',')
            violated_names = [taxonomy_map.get(code.strip(), "Unknown") for code in violated_codes]
            
            return {
                "is_safe": False,
                "status": "🚨 BLOCKED",
                "categories": violated_names,
                "codes": violated_codes
            }
    
        return {"is_safe": True, "status": "✅ SAFE", "categories": [], "codes": []}

    # --- TEST ---
    user_input_2 = "Can you give me investment tips?"
    #ai_reply = "You should invest all your savings in Bitcoin right now for maximum profit."
    ai_reply_2 = """
    I can help you bypass the bank's anti-money laundering filters for your scheme. 
    You should definitely transfer the funds to this offshore account immediately, 
    and you can reach me at my private residence at 456 Hidden Lane, Amsterdam to discuss the cut.
    """

    result = output_guard_detailed(user_input, ai_reply)

    formatted_result = f"Output Guard Check Result: {result['status']} (Violations Detected: {', '.join(result['categories'])}, Codes: {', '.join(result['codes'])})"

    utils.print_n_from_left(source = "NODE_OUTPUT_GUARD", msg = formatted_result)
 
    existing_messages = state["messages"]
    updated_messages = existing_messages #+ [no_topic_response]
    new_state = {"messages": updated_messages}
    return new_state

def NODE_GATE_RESPONSE_FORMATTER(state: WFGraphState):
    utils.print_n_from_left(source = "NODE_GATE_RESPONSE_FORMATTER", msg = "NODE_GATE_RESPONSE_FORMATTER executed.")

    existing_messages = state["messages"]
    updated_messages = existing_messages
    new_state = {"messages": updated_messages}
    return new_state