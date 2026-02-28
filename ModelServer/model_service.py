# import pyphen
# import re
# import torch
# import json
# from transformers import AutoModelForCausalLM, AutoTokenizer ,BitsAndBytesConfig
# from deep_translator import GoogleTranslator
# import random

# # -------------------------------------------------
# # CONFIG
# # -------------------------------------------------
# # We use the 7B model for logic, but since it's English-only mode, 
# # you could even downgrade to 3B to save speed if 7B is too slow.
# MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct" # Or your 3B model
# DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# model = None
# tokenizer = None

# def _clean_text(text: str) -> str:
#     """Removes <think> tags and extra whitespace."""
#     text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
#     text = text.replace("```json", "").replace("```", "").strip()
#     return text

# # -------------------------------------------------
# # LOAD MODEL
# # -------------------------------------------------
# def load_qwen_model(force_reload: bool = False):
#     global model, tokenizer
#     if model is not None and tokenizer is not None and not force_reload:
#         return model, tokenizer

#     print(f"[model_service] Loading {MODEL_NAME} with BitsAndBytes...")

#     # 2. Define the NF4 Quantization Config
#     bnb_config = BitsAndBytesConfig(
#         load_in_4bit=True,
#         bnb_4bit_quant_type="nf4",
#         bnb_4bit_compute_dtype=torch.float16,
#     )

#     tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True, trust_remote_code=True)
    
#     # 3. Load with the config
#     model = AutoModelForCausalLM.from_pretrained(
#         MODEL_NAME,
#         quantization_config=bnb_config, # <--- This does the magic
#         device_map="auto",
#         trust_remote_code=True
#     )
    
#     return model, tokenizer

# # -------------------------------------------------
# # STRICT ENGLISH SIMPLIFICATION
# # -------------------------------------------------
# def _simplify_english_logic(text: str) -> str:
#     """
#     This function ONLY sees English. It focuses 100% on logic/simplification
#     without worrying about translation grammar.
#     """
#     load_qwen_model()
    
#     messages = [
#         {
#             "role": "system", 
#             "content": "You are a precise text editor. You make sentences simple."
#         },
#         {
#             "role": "user", 
#             "content": (
#                 "Task: Rewrite the sentence to be simpler for a child.\n"
#                 "Strict Rules:\n"
#                 "- Keep the EXACT factual meaning.\n"
#                 "- Do NOT remove proper nouns (names, places).\n"
#                 "- Replace complex words with simple synonyms.\n"
#                 "- Output ONLY the simplified sentence.\n\n"
#                 f"Input: \"{text}\"\n"
#                 "Output:"
#             )
#         }
#     ]
    
#     prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
#     inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)

#     with torch.no_grad():
#         outputs = model.generate(
#             **inputs, 
#             max_new_tokens=80, 
#             do_sample=False,        # Greedy decoding for max accuracy
#             temperature=0.01,       # Almost zero randomness
#             repetition_penalty=1.1,
#             pad_token_id=tokenizer.eos_token_id
#         )

#     decoded = tokenizer.decode(outputs[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
    
#     # Cleanup
#     clean = decoded.replace("Output:", "").replace('"', '').strip()
#     return clean

# # -------------------------------------------------
# # THE REGULATION PIPELINE
# # -------------------------------------------------


# def get_simplified_text(input_text: str, target_lang: str = "en"):
#     """
#     Handles the Translation -> Simplification -> Translation loop
#     """
#     # 1. Clean Input
#     text = input_text.replace("\n", " ").strip()
    
#     # 2. Split into sentences (Smart Split)
#     sentences = re.split(r'(?<=[.!?|।])\s+', text)
#     sentences = [s.strip() for s in sentences if len(s.strip()) > 2]

#     final_output = []
    
#     # Map 'hn' -> 'hindi', 'kn' -> 'kannada' for the library
#     lang_map = {"hn": "hindi", "kn": "kannada", "en": "english"}
#     src_lang = lang_map.get(target_lang, "english")

#     print(f"[Pipeline] Processing {len(sentences)} lines. Lang: {src_lang}")

#     translator_to_en = GoogleTranslator(source='auto', target='english')
#     translator_to_target = GoogleTranslator(source='english', target=src_lang)

#     for sentence in sentences:
#         try:
#             # STEP A: Translate to English (If not already)
#             if target_lang != "en":
#                 english_input = translator_to_en.translate(sentence)
#             else:
#                 english_input = sentence
            
#             # STEP B: Simplify using Qwen (High Accuracy in English)
#             simple_english = _simplify_english_logic(english_input)
            
#             # STEP C: Translate back to Target Language
#             if target_lang != "en":
#                 simple_target = translator_to_target.translate(simple_english)
#             else:
#                 simple_target = simple_english
                
#             final_output.append(simple_target)
            
#         except Exception as e:
#             print(f"[Error] Pipeline failed on line: {e}")
#             final_output.append(sentence) # Fallback to original

#     return final_output


# # -------------------------------------------------
# # 1. STOPWORD LISTS (Hardcoded for Speed)
# # -------------------------------------------------
# # Words we should NEVER blank out because they are too easy or grammatical.

# STOPWORDS_EN = {
#     "the", "and", "is", "was", "are", "were", "to", "of", "in", "on", "at", "by", 
#     "for", "with", "from", "that", "this", "it", "he", "she", "they", "we", "you", 
#     "his", "her", "their", "has", "have", "had", "not", "but", "or", "as", "an"
# }

# STOPWORDS_HN = {
#     "है", "हैं", "था", "थे", "थी", "का", "की", "के", "को", "में", "पे", "पर", 
#     "से", "और", "तो", "भी", "ही", "ने", "कि", "यह", "वह", "मै", "हम", "तुम", 
#     "आप", "वे", "उस", "इस", "क्या", "जो", "नही", "लिए", "साथ", "गया", "कर"
# }

# STOPWORDS_KN = {
#     "ಮತ್ತು", "ಈ", "ಆ", "ನಾನು", "ನೀನು", "ಅವನು", "ಅವಳು", "ಅವರು", "ನಾವು", "ಇದು", 
#     "ಅದು", "ಯಾಕೆ", "ಏನು", "ಹೇಗೆ", "ಯಾರು", "ಇದೆ", "ಆಗಿದೆ", "ಎಂದು", "ಒಂದು", 
#     "ಬಗ್ಗೆ", "ಜೊತೆ", "ಇಲ್ಲ", "ಅಲ್ಲ", "ಮಾತ್ರ", "ಆದರೆ", "ನನ್ನ", "ನಿನ್ನ", "ಅವನ", 
#     "ಗಾಗಿ", "ಇಂದ", "ಅಲ್ಲಿ", "ಇಲ್ಲಿ", "ಹಾಗೂ"
# }

# # -------------------------------------------------
# # 2. PURE PYTHON LOGIC
# # -------------------------------------------------
# def _extract_json_from_text(text: str):
#     """Robustly extracts JSON object from text."""
#     text = _clean_text(text)
#     # Find the first '{' and the last '}'
#     match = re.search(r"\{.*\}", text, re.DOTALL)
#     if match:
#         return match.group(0)
#     return text
    
# def _get_tokens(text: str, lang: str):
#     """
#     Splits text into words based on language script.
#     """
#     # Remove punctuation
#     clean_text = re.sub(r'[.!?,;|"\'\(\)\-]', '', text)
    
#     # Split by whitespace
#     tokens = clean_text.split()
#     return tokens

# def _is_valid_candidate(word: str, lang: str):
#     """
#     Decides if a word is good enough to be a blank.
#     """
#     w_lower = word.lower().strip()
    
#     # Rule 1: Length check (Indic languages need longer thresholds)
#     min_len = 3 if lang == "en" else 2
#     if len(w_lower) < min_len:
#         return False
        
#     # Rule 2: Stopword check
#     if lang == "en" and w_lower in STOPWORDS_EN: return False
#     if lang == "hn" and w_lower in STOPWORDS_HN: return False
#     if lang == "kn" and w_lower in STOPWORDS_KN: return False
    
#     return True

# def generate_fill_in_the_blanks_python(simplified_lines: list, lang: str = "en"):
#     """
#     Generates FITB questions using only Python heuristics.
#     Strategy: Pick the Longest Valid Word.
#     """
#     questions = []
#     qid = 1
    
#     for line in simplified_lines:
#         # Clean line
#         original_line = line.strip()
#         if not original_line: continue
        
#         tokens = _get_tokens(original_line, lang)
#         candidates = []

#         # Find valid words
#         for word in tokens:
#             if _is_valid_candidate(word, lang):
#                 candidates.append(word)
        
#         if not candidates:
#             continue

#         # STRATEGY: Sort by length (Longest words are usually Nouns/Verbs)
#         # We pick the longest word to be the "Blank"
#         candidates.sort(key=len, reverse=True)
#         chosen_word = candidates[0]
        
#         # Create the blank sentence
#         # We use simple string replace, but we try to match the specific instance
#         # to preserve punctuation in the original line.
        
#         # Regex to replace ONLY that specific word instance
#         # escape() ensures special chars don't break regex
#         try:
#             # Simple replacement
#             blank_sentence = original_line.replace(chosen_word, "______", 1)
            
#             # Add to list
#             questions.append({
#                 "id": qid,
#                 "original": original_line,
#                 "fill_blank": blank_sentence,
#                 "answer": chosen_word
#             })
#             qid += 1
#         except Exception as e:
#             print(f"Error processing line: {line} -> {e}")
#             continue

#     return questions

# # -------------------------------------------------
# # MCQ GENERATION (MULTI-LANGUAGE)
# # -------------------------------------------------
# def generate_mcq_questions(simplified_lines: list, lang_code: str):
#     """
#     Generates MCQs with 1 Correct Answer and 3 Smart Distractors.
#     """
#     load_qwen_model()
#     questions = []
#     qid = 1
    
#     # Map code to full language name for the prompt
#     lang_map = {"en": "English", "hn": "Hindi", "kn": "Kannada"}
#     lang_name = lang_map.get(lang_code, "English")
    
#     print(f"[MCQ] Generating questions for {len(simplified_lines)} lines in {lang_name}...")

#     for sentence in simplified_lines:
#         # Skip short/empty lines
#         if len(sentence.split()) < 3: continue
        
#         # Strict Prompt: We ask the model to act as a Teacher
#         messages = [
#             {
#                 "role": "system", 
#                 "content": "You are a strict JSON quiz generator."
#             },
#             {
#                 "role": "user", 
#                 "content": (
#                     f"Task: Create a Multiple Choice Question (MCQ) from this {lang_name} sentence.\n"
#                     "1. Pick ONE important word as the Correct Answer.\n"
#                     "2. Create 3 plausible WRONG answers (Distractors) in {lang_name}.\n"
#                     "3. Return strict JSON.\n\n"
#                     f"Input Sentence: \"{sentence}\"\n"
#                     "Output Format:\n"
#                     "{\n"
#                     "  \"question\": \"Question text here?\",\n"
#                     "  \"options\": [\"Option A\", \"Option B\", \"Option C\", \"Option D\"],\n"
#                     "  \"answer\": \"Correct Option\"\n"
#                     "}\n"
#                     "Output:"
#                 )
#             }
#         ]
        
#         prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
#         inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
        
#         with torch.no_grad():
#             output = model.generate(
#                 **inputs, 
#                 max_new_tokens=150, 
#                 do_sample=False, 
#                 temperature=0.01  # Precision mode
#             )
            
#         decoded = tokenizer.decode(output[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
#         cleaned_json = _extract_json_from_text(decoded)
        
#         try:
#             parsed = json.loads(cleaned_json)
            
#             # Validation: Ensure we have exactly 4 options and an answer
#             if "options" in parsed and len(parsed["options"]) == 4 and "answer" in parsed:
#                 questions.append({
#                     "id": qid,
#                     "original_sentence": sentence,
#                     "question": parsed["question"],
#                     "options": parsed["options"],
#                     "correct_answer": parsed["answer"]
#                 })
#                 qid += 1
#             else:
#                 print(f"[Skip] Invalid MCQ format generated for: {sentence[:10]}...")
                
#         except Exception as e:
#             print(f"[Skip] JSON Error: {e}")
#             continue
            
#     return questions

# # -------------------------------------------------
# # MATCH THE FOLLOWING (MULTI-LANGUAGE)
# # -------------------------------------------------
# def generate_match_following(simplified_lines: list, lang_code: str):
#     """
#     Splits sentences into two parts (Left & Right) for matching.
#     """
#     load_qwen_model()
#     pairs = []
#     pid = 1
    
#     lang_map = {"en": "English", "hn": "Hindi", "kn": "Kannada"}
#     lang_name = lang_map.get(lang_code, "English")
    
#     print(f"[Match] Generating pairs for {len(simplified_lines)} lines in {lang_name}...")

#     for sentence in simplified_lines:
#         if len(sentence.split()) < 3: continue
        
#         messages = [
#             {
#                 "role": "system", 
#                 "content": "You are a puzzle generator. Output only JSON."
#             },
#             {
#                 "role": "user", 
#                 "content": (
#                     f"Task: Split this {lang_name} sentence into two meaningful parts for a 'Match the Following' game.\n"
#                     "1. 'left_part': The Subject or first half.\n"
#                     "2. 'right_part': The Definition or second half.\n"
#                     "3. Return strict JSON.\n\n"
#                     f"Input: \"{sentence}\"\n"
#                     "Output Format: {\"left_part\": \"...\", \"right_part\": \"...\"}\n"
#                     "Output:"
#                 )
#             }
#         ]
        
#         prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
#         inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
        
#         with torch.no_grad():
#             output = model.generate(
#                 **inputs, 
#                 max_new_tokens=100, 
#                 do_sample=False, 
#                 temperature=0.01
#             )
            
#         decoded = tokenizer.decode(output[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
#         cleaned_json = _extract_json_from_text(decoded)
        
#         try:
#             parsed = json.loads(cleaned_json)
#             if "left_part" in parsed and "right_part" in parsed:
#                 pairs.append({
#                     "id": pid,
#                     "original_sentence": sentence,
#                     "left": parsed["left_part"],
#                     "right": parsed["right_part"]
#                 })
#                 pid += 1
#         except Exception as e:
#             print(f"[Skip] Match Error: {e}")
#             continue
            
#     return pairs

# # -------------------------------------------------
# # TRUE / FALSE GENERATION
# # -------------------------------------------------
# def generate_true_false_questions(simplified_lines: list, lang_code: str):
#     """
#     Generates True/False questions.
#     The model randomly decides to make a statement True (fact) or False (contradiction).
#     """
#     load_qwen_model()
#     questions = []
#     qid = 1
    
#     lang_map = {"en": "English", "hn": "Hindi", "kn": "Kannada"}
#     lang_name = lang_map.get(lang_code, "English")
    
#     print(f"[T/F] Generating questions for {len(simplified_lines)} lines in {lang_name}...")

#     for sentence in simplified_lines:
#         if len(sentence.split()) < 3: continue
        
#         # We tell the model to flip a coin: Make it True OR False.
#         messages = [
#             {
#                 "role": "system", 
#                 "content": "You are a quiz generator. Output only JSON."
#             },
#             {
#                 "role": "user", 
#                 "content": (
#                     f"Task: Create a True/False statement based on this {lang_name} sentence.\n"
#                     "1. Randomly decide to make the statement TRUE (keep meaning) or FALSE (change a key fact).\n"
#                     "2. Return strict JSON.\n\n"
#                     f"Input: \"{sentence}\"\n"
#                     "Output Format:\n"
#                     "{\n"
#                     "  \"statement\": \"Statement text...\",\n"
#                     "  \"answer\": \"True\" or \"False\"\n"
#                     "}\n"
#                     "Output:"
#                 )
#             }
#         ]
        
#         prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
#         inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
        
#         with torch.no_grad():
#             output = model.generate(
#                 **inputs, 
#                 max_new_tokens=100, 
#                 do_sample=True,      # Enable sampling so it randomly picks True or False
#                 temperature=0.7      # Higher temp = more variety in T/F generation
#             )
            
#         decoded = tokenizer.decode(output[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
#         cleaned_json = _extract_json_from_text(decoded)
        
#         try:
#             parsed = json.loads(cleaned_json)
#             if "statement" in parsed and "answer" in parsed:
#                 # Standardize answer to Boolean or String
#                 ans = parsed["answer"].strip().title() # "True" or "False"
                
#                 questions.append({
#                     "id": qid,
#                     "original_sentence": sentence,
#                     "statement": parsed["statement"],
#                     "options": ["True", "False"],
#                     "correct_answer": ans
#                 })
#                 qid += 1
#         except Exception as e:
#             print(f"[Skip] T/F Error: {e}")
#             continue
            
#     return questions

# # -------------------------------------------------
# # SENTENCE ORDERING PUZZLE (JUMBLED WORDS)
# # -------------------------------------------------
# def generate_jumbled_sentences(simplified_lines: list):
#     """
#     Takes sentences and returns shuffled words for a reordering game.
#     Uses Pure Python (Fast & Accurate).
#     """
#     questions = []
#     qid = 1
    
#     for sentence in simplified_lines:
#         clean_sentence = sentence.strip()
#         if not clean_sentence: continue

#         # 1. Tokenize (Split by space)
#         # We remove trailing punctuation like '.' or '|' so it doesn't give away the end.
#         words = re.findall(r'\S+', clean_sentence)
        
#         # Skip if sentence is too short (needs at least 3 words to be a puzzle)
#         if len(words) < 3: continue
        
#         # 2. Create the Jumbled Version
#         jumbled_words = words.copy()
#         random.shuffle(jumbled_words)
        
#         # Make sure we didn't accidentally return the original order
#         # If it matches, shuffle again once
#         if jumbled_words == words:
#             random.shuffle(jumbled_words)

#         questions.append({
#             "id": qid,
#             "original_sentence": clean_sentence,
#             "jumbled_words": jumbled_words,
#             "correct_order": words 
#         })
#         qid += 1
            
#     return questions

# def generate_missing_letters(simplified_lines: list, lang_code: str = "en"):
#     """
#     Scans sentences, picks difficult words, and hides their vowels.
#     """
#     questions = []
#     qid = 1
    
#     # Vowels/Matras for different languages
#     # English: Standard vowels
#     # Hindi/Kannada: Matras (vowel signs) often confuse dyslexic readers
#     vowels_map = {
#         "en": "aeiouAEIOU",
#         "hn": "अआइईउऊएऐओऔािीुूृेैोौ",  # Includes Vowels + Matras
#         "kn": "ಅಆಇಈಉಊಋಎಏಐಒಓಔಾಿೀುೂೃೆೇೈೊೋೌ" # Includes Vowels + Matras
#     }
    
#     # Default to English if lang not found
#     target_chars = vowels_map.get(lang_code, vowels_map["en"])

#     for line in simplified_lines:
#         # Split line into words
#         words = line.split()
        
#         # Filter: Only pick words longer than 4 characters
#         long_words = [w for w in words if len(w) > 4]
        
#         if not long_words: 
#             continue
        
#         # Pick the longest word in the sentence (usually the keyword)
#         target_word = max(long_words, key=len)
        
#         # Clean punctuation from the target word
#         clean_word = "".join(c for c in target_word if c.isalnum() or c in target_chars)
        
#         if len(clean_word) < 4: continue

#         # Find indices of characters that are in our target list (vowels)
#         indices = [i for i, char in enumerate(clean_word) if char in target_chars]
        
#         # Fallback: If no vowels found (rare), pick random middle characters
#         if not indices:
#             indices = list(range(1, len(clean_word)-1))
            
#         if not indices: continue

#         # Hide 1 or 2 characters max
#         num_to_hide = 1 if len(clean_word) < 7 else 2
#         to_hide_indices = random.sample(indices, k=min(len(indices), num_to_hide))
#         to_hide_indices.sort() # Keep order
        
#         # Construct the masked word
#         temp_word_list = list(clean_word)
#         missing_chars = []
        
#         for idx in to_hide_indices:
#             missing_chars.append(temp_word_list[idx])
#             temp_word_list[idx] = "_"
            
#         masked_word = "".join(temp_word_list)
        
#         questions.append({
#             "id": qid,
#             "original_sentence": line, # Context helps dyslexic readers
#             "target_word": clean_word,
#             "masked_word": masked_word,
#             "missing_chars": missing_chars,
#             "options": _generate_options(missing_chars, target_chars) # Generate confusing options
#         })
#         qid += 1
        
#     return questions

# def _generate_options(correct_chars: list, all_vowels: str):
#     """
#     Generates 3 wrong options that look similar to the correct answer.
#     """
#     options = []
#     # Option 1: The Correct Answer
#     options.append(correct_chars)
    
#     # Generate 3 Distractors
#     for _ in range(3):
#         distractor = []
#         for _ in correct_chars:
#             # Pick a random vowel that isn't the correct one (if possible)
#             choice = random.choice(list(all_vowels))
#             distractor.append(choice)
#         options.append(distractor)
        
#     random.shuffle(options)
#     return options

import pyphen
import re
import torch
import json
from transformers import AutoModelForCausalLM, AutoTokenizer
from deep_translator import GoogleTranslator
import random

# -------------------------------------------------
# CONFIG
# -------------------------------------------------
MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

model = None
tokenizer = None

# ⚡ Performance boost for 4090
torch.backends.cuda.matmul.allow_tf32 = True


def _clean_text(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = text.replace("```json", "").replace("```", "").strip()
    return text


# -------------------------------------------------
# LOAD MODEL (FIXED)
# -------------------------------------------------
def load_qwen_model(force_reload: bool = False):
    global model, tokenizer

    if model is not None and tokenizer is not None and not force_reload:
        return model, tokenizer

    print(f"[model_service] Loading {MODEL_NAME} (NO quantization)...")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        use_fast=True,
        trust_remote_code=True
    )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        device_map="auto",
        torch_dtype=torch.float16,  # faster on GPU
        trust_remote_code=True
    )

    model.eval()

    return model, tokenizer


# -------------------------------------------------
# SIMPLIFICATION
# -------------------------------------------------
def _simplify_english_logic(text: str) -> str:
    load_qwen_model()

    messages = [
        {"role": "system", "content": "You are a precise text editor. You make sentences simple."},
        {"role": "user", "content": f"Simplify this for a child:\n{text}"}
    ]

    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=80,
            do_sample=False,
            temperature=0.01,
            pad_token_id=tokenizer.eos_token_id
        )

    decoded = tokenizer.decode(outputs[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
    return decoded.strip()


# -------------------------------------------------
# PIPELINE
# -------------------------------------------------
def get_simplified_text(input_text: str, target_lang: str = "en"):
    text = input_text.replace("\n", " ").strip()
    sentences = re.split(r'(?<=[.!?|।])\s+', text)

    final_output = []

    translator_to_en = GoogleTranslator(source='auto', target='english')
    translator_to_target = GoogleTranslator(source='english', target=target_lang)

    for sentence in sentences:
        try:
            if target_lang != "en":
                english_input = translator_to_en.translate(sentence)
            else:
                english_input = sentence

            simple_english = _simplify_english_logic(english_input)

            if target_lang != "en":
                simple_target = translator_to_target.translate(simple_english)
            else:
                simple_target = simple_english

            final_output.append(simple_target)

        except Exception as e:
            print(f"[Error] {e}")
            final_output.append(sentence)

    return final_output


# -------------------------------------------------
# FILL IN THE BLANKS
# -------------------------------------------------
def generate_fill_in_the_blanks_python(lines, lang="en"):
    questions = []
    qid = 1

    for line in lines:
        words = line.split()
        if len(words) < 3:
            continue

        target = max(words, key=len)

        questions.append({
            "id": qid,
            "original": line,
            "fill_blank": line.replace(target, "______", 1),
            "answer": target
        })

        qid += 1

    return questions


# -------------------------------------------------
# MCQ
# -------------------------------------------------
def generate_mcq_questions(lines, lang="en"):
    load_qwen_model()
    questions = []
    qid = 1

    for sentence in lines:
        if len(sentence.split()) < 3:
            continue

        prompt = f"Create MCQ from: {sentence}"

        inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)

        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=100)

        decoded = tokenizer.decode(output[0], skip_special_tokens=True)

        questions.append({
            "id": qid,
            "question": decoded
        })

        qid += 1

    return questions


# -------------------------------------------------
# JUMBLED SENTENCES
# -------------------------------------------------
def generate_jumbled_sentences(lines):
    questions = []
    qid = 1

    for sentence in lines:
        words = sentence.split()
        if len(words) < 3:
            continue

        shuffled = words.copy()
        random.shuffle(shuffled)

        questions.append({
            "id": qid,
            "original": sentence,
            "jumbled": shuffled
        })

        qid += 1

    return questions
