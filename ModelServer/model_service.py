# import re
# import torch
# from transformers import AutoModelForCausalLM, AutoTokenizer
# import json
# from collections import Counter
# # -------------------------------------------------
# # CONFIG
# # -------------------------------------------------
# MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"


# DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32

# model = None
# tokenizer = None

# # -------------------------------------------------
# # LOAD MODEL (ONLY ONCE)
# # -------------------------------------------------
# def load_qwen_model(force_reload: bool = False):
#     global model, tokenizer

#     if model is not None and tokenizer is not None and not force_reload:
#         return model, tokenizer

#     print(f"[model_service] Loading {MODEL_NAME} on {DEVICE}...")

#     tokenizer = AutoTokenizer.from_pretrained(
#         MODEL_NAME,
#         use_fast=True,
#         trust_remote_code=True
#     )
#     tokenizer.pad_token = tokenizer.eos_token

#     model = AutoModelForCausalLM.from_pretrained(
#         MODEL_NAME,
#         torch_dtype=DTYPE,
#         device_map="auto" if DEVICE == "cuda" else {"": DEVICE},
#         trust_remote_code=True
#     )

#     model.eval()
#     print("[model_service] Model loaded successfully ✓")

#     return model, tokenizer


# # -------------------------------------------------
# # CLEAN OUTPUT
# # -------------------------------------------------
# def _clean_text(text: str) -> str:
#     text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
#     text = re.sub(r"\s+", " ", text)
#     return text.strip()


# # -------------------------------------------------
# # SIMPLIFY A SINGLE SENTENCE
# # -------------------------------------------------
# def simplify_single_sentence(sentence: str) -> str:
#     load_qwen_model()

#     messages = [
#         {
#             "role": "user",
#             "content": (
#                 "Rewrite the sentence in very simple English for a young child with dyslexia.\n"
#                 "Rules:\n"
#                 "- Keep the SAME meaning\n"
#                 "- Do NOT change animals, people, or places\n"
#                 "- Do NOT add new ideas\n"
#                 "- Use short and easy words\n"
#                 "- Write ONE clear sentence only\n\n"
#                 f"Sentence: {sentence}"
#             )
#         }
#     ]

#     prompt = tokenizer.apply_chat_template(
#         messages,
#         tokenize=False,
#         add_generation_prompt=True
#     )

#     inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)

#     with torch.no_grad():
#         outputs = model.generate(
#             **inputs,
#             max_new_tokens=45,
#             temperature=0.3,
#             do_sample=False,
#             repetition_penalty=1.1,
#             pad_token_id=tokenizer.eos_token_id
#     )


#     decoded = tokenizer.decode(
#         outputs[0][inputs["input_ids"].shape[-1]:],
#         skip_special_tokens=True
#     )

#     decoded = _clean_text(decoded)

#     return decoded if decoded else sentence


# # -------------------------------------------------
# # PARAGRAPH → SENTENCE-BY-SENTENCE SIMPLIFICATION
# # -------------------------------------------------
# def get_simplified_text(input_text: str):
#     # normalize whitespace
#     text = input_text.replace("\n", " ").replace("\r", " ")
#     text = re.sub(r"\s+", " ", text).strip()

#     # sentence split (safe for stories)
#     sentences = re.split(r'(?<=[.!?])\s+', text)
#     sentences = [s.strip() for s in sentences if len(s.strip()) > 3]

#     simplified = []

#     for sentence in sentences:
#         try:
#             simplified.append(simplify_single_sentence(sentence))
#         except Exception:
#             simplified.append(sentence)

#     return simplified


# # -------------------------------------------------
# # GAME MODE (OPTIONAL)
# # -------------------------------------------------
# STOPWORDS = {
#     "the","and","a","an","in","on","at","for","to","of","with",
#     "is","are","was","were","be","by","that","this","it","as",
#     "from","they","their","has","have","he","she","we","you","i"
# }

# # def _extract_keywords(sentence: str, top_k: int = 2):
# #     words = re.findall(r"[A-Za-z']+", sentence)
# #     good = []
# #     for w in words:
# #         if w.lower() not in _STOPWORDS and len(w) > 4:
# #             good.append(w)
# #         if len(good) >= top_k:
# #             break
# #     return good if good else ["word"]

# # def _make_blank(sentence: str, keyword: str):
# #     return sentence.replace(keyword, "______", 1)



# # def _extract_json_from_text(text: str):
# #     """
# #     Robustly extracts a JSON object from a string, even if it's wrapped 
# #     in Markdown code blocks or contains extra text.
# #     """
# #     # 1. Remove <think> tags if present
# #     text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    
# #     # 2. Try to find the JSON object using regex (from first { to last })
# #     match = re.search(r"\{.*\}", text, re.DOTALL)
# #     if match:
# #         json_str = match.group(0)
# #     else:
# #         # Fallback: just clean the original text
# #         json_str = text

# #     # 3. Clean up any remaining markdown backticks
# #     json_str = json_str.replace("```json", "").replace("```", "").strip()
    
# #     return json_str

# # def generate_fill_blanks_using_model(lesson_text: str):
# #     """
# #     Uses Qwen model to generate fill-in-the-blank questions
# #     for EACH sentence in the lesson.
# #     Returns clean JSON.
# #     """
# #     load_qwen_model()

# #     # Normalize text
# #     text = lesson_text.replace("\n", " ").replace("\r", " ")
# #     text = re.sub(r"\s+", " ", text).strip()

# #     sentences = re.split(r'(?<=[.!?])\s+', text)
# #     results = []
# #     sid = 1

# #     print(f"[Debug] Total sentences found: {len(sentences)}")

# #     for sentence in sentences:
# #         # Check word count (adjusted to > 3 to catch short sentences like "I like cats.")
# #         if len(sentence.split()) < 4: 
# #             print(f"[Debug] Skipping short sentence: {sentence}")
# #             continue

# #         print(f"[Debug] Processing Sentence {sid}: {sentence[:30]}...")

# #         messages = [
# #             {
# #                 "role": "user",
# #                 "content": (
# #                     "You are a teacher creating a fill-in-the-blank question.\n"
# #                     "Task:\n"
# #                     "1. Select ONE important word from the sentence to hide.\n"
# #                     "2. Replace that word with '______'.\n"
# #                     "3. Return the result in STRICT JSON format.\n\n"
# #                     f"Sentence: \"{sentence}\"\n\n"
# #                     "Output JSON format:\n"
# #                     "{\n"
# #                     '  "blank_sentence": "The ______ is blue.",\n'
# #                     '  "answer": "sky"\n'
# #                     "}"
# #                 )
# #             }
# #         ]

# #         prompt = tokenizer.apply_chat_template(
# #             messages,
# #             tokenize=False,
# #             add_generation_prompt=True
# #         )

# #         inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)

# #         with torch.no_grad():
# #             output = model.generate(
# #                 **inputs,
# #                 max_new_tokens=100,
# #                 temperature=0.1,  # Lower temp = more consistent formatting
# #                 do_sample=False,
# #                 pad_token_id=tokenizer.eos_token_id
# #             )

# #         decoded = tokenizer.decode(
# #             output[0][inputs["input_ids"].shape[-1]:],
# #             skip_special_tokens=True
# #         )

# #         # --- THE FIX: Extract JSON robustly ---
# #         cleaned_json_str = _extract_json_from_text(decoded)

# #         try:
# #             parsed = json.loads(cleaned_json_str)
            
# #             # Validate keys exist
# #             if "blank_sentence" in parsed and "answer" in parsed:
# #                 results.append({
# #                     "sentence_id": sid,
# #                     "original": sentence,
# #                     "blank_sentence": parsed["blank_sentence"],
# #                     "answer": parsed["answer"]
# #                 })
# #                 print(f"[Debug] Success Sentence {sid}!")
# #                 sid += 1
# #             else:
# #                 print(f"[Debug] Failed validation for Sentence {sid}. Keys missing.")

# #         except json.JSONDecodeError as e:
# #             print(f"[Debug] JSON Error on Sentence {sid}: {e}")
# #             print(f"[Debug] Raw Output was: {decoded}")
# #             print(f"[Debug] Cleaned String was: {cleaned_json_str}")
# #             continue 

# #     return {
# #         "game_type": "fill_in_the_blanks",
# #         "total_questions": len(results),
# #         "questions": results,
# #         "status": "success"
# #     }


# def split_sentences(text: str):
#     text = text.replace("\n", " ").replace("\r", " ")
#     text = re.sub(r"\s+", " ", text).strip()
#     return re.split(r'(?<=[.!?])\s+', text)


# def tokenize(text: str):
#     return re.findall(r"[A-Za-z']+", text)


# # -----------------------------
# # SMART WORD PICKER
# # -----------------------------
# def pick_smart_word(sentence, used_words, word_freq):
#     words = tokenize(sentence)
#     lower_words = [w.lower() for w in words]

#     for i, word in enumerate(words):
#         lw = word.lower()

#         # Rule 1: never blank first word
#         if i == 0:
#             continue

#         # Rule 2: skip stopwords
#         if lw in STOPWORDS:
#             continue

#         # Rule 3: avoid reuse
#         if lw in used_words:
#             continue

#         # Rule 4: skip very short words
#         if len(lw) < 4:
#             continue

#         # Rule 5: skip adverbs & connectors
#         if lw.endswith(("ly", "ever")):
#             continue

#         # Rule 6: avoid words after articles
#         if i > 0 and lower_words[i - 1] in {"the", "a", "an"}:
#             continue

#         # Rule 7: prefer repeated meaningful words
#         if word_freq[lw] >= 1:
#             return word

#     return None


# # -----------------------------
# # GAME GENERATION
# # -----------------------------
# def generate_fill_in_the_blanks(text: str):
#     sentences = split_sentences(text)

#     all_words = []
#     for s in sentences:
#         all_words.extend(tokenize(s))

#     word_freq = Counter(w.lower() for w in all_words)

#     used_words = set()
#     questions = []
#     qid = 1

#     for sentence in sentences:
#         if len(sentence.split()) < 4:
#             continue

#         chosen_word = pick_smart_word(sentence, used_words, word_freq)
#         if not chosen_word:
#             continue

#         used_words.add(chosen_word.lower())

#         blank_sentence = re.sub(
#             rf"\b{re.escape(chosen_word)}\b",
#             "______",
#             sentence,
#             count=1
#         )

#         questions.append({
#             "id": qid,
#             "original": sentence,
#             "fill_blank": blank_sentence,
#             "answer": chosen_word
#         })
#         qid += 1

#     return {
#         "game_type": "fill_in_the_blanks",
#         "total_questions": len(questions),
#         "questions": questions,
#         "status": "success"
#     }



import re
import torch
import json
from transformers import AutoModelForCausalLM, AutoTokenizer ,BitsAndBytesConfig
from deep_translator import GoogleTranslator
import random

# -------------------------------------------------
# CONFIG
# -------------------------------------------------
# We use the 7B model for logic, but since it's English-only mode, 
# you could even downgrade to 3B to save speed if 7B is too slow.
MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct" # Or your 3B model
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

model = None
tokenizer = None

def _clean_text(text: str) -> str:
    """Removes <think> tags and extra whitespace."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = text.replace("```json", "").replace("```", "").strip()
    return text

# -------------------------------------------------
# LOAD MODEL
# -------------------------------------------------
def load_qwen_model(force_reload: bool = False):
    global model, tokenizer
    if model is not None and tokenizer is not None and not force_reload:
        return model, tokenizer

    print(f"[model_service] Loading {MODEL_NAME} with BitsAndBytes...")

    # 2. Define the NF4 Quantization Config
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True, trust_remote_code=True)
    
    # 3. Load with the config
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=bnb_config, # <--- This does the magic
        device_map="auto",
        trust_remote_code=True
    )
    
    return model, tokenizer

# -------------------------------------------------
# STRICT ENGLISH SIMPLIFICATION
# -------------------------------------------------
def _simplify_english_logic(text: str) -> str:
    """
    This function ONLY sees English. It focuses 100% on logic/simplification
    without worrying about translation grammar.
    """
    load_qwen_model()
    
    messages = [
        {
            "role": "system", 
            "content": "You are a precise text editor. You make sentences simple."
        },
        {
            "role": "user", 
            "content": (
                "Task: Rewrite the sentence to be simpler for a child.\n"
                "Strict Rules:\n"
                "- Keep the EXACT factual meaning.\n"
                "- Do NOT remove proper nouns (names, places).\n"
                "- Replace complex words with simple synonyms.\n"
                "- Output ONLY the simplified sentence.\n\n"
                f"Input: \"{text}\"\n"
                "Output:"
            )
        }
    ]
    
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)

    with torch.no_grad():
        outputs = model.generate(
            **inputs, 
            max_new_tokens=80, 
            do_sample=False,        # Greedy decoding for max accuracy
            temperature=0.01,       # Almost zero randomness
            repetition_penalty=1.1,
            pad_token_id=tokenizer.eos_token_id
        )

    decoded = tokenizer.decode(outputs[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
    
    # Cleanup
    clean = decoded.replace("Output:", "").replace('"', '').strip()
    return clean

# -------------------------------------------------
# THE REGULATION PIPELINE
# -------------------------------------------------


def get_simplified_text(input_text: str, target_lang: str = "en"):
    """
    Handles the Translation -> Simplification -> Translation loop
    """
    # 1. Clean Input
    text = input_text.replace("\n", " ").strip()
    
    # 2. Split into sentences (Smart Split)
    sentences = re.split(r'(?<=[.!?|।])\s+', text)
    sentences = [s.strip() for s in sentences if len(s.strip()) > 2]

    final_output = []
    
    # Map 'hn' -> 'hindi', 'kn' -> 'kannada' for the library
    lang_map = {"hn": "hindi", "kn": "kannada", "en": "english"}
    src_lang = lang_map.get(target_lang, "english")

    print(f"[Pipeline] Processing {len(sentences)} lines. Lang: {src_lang}")

    translator_to_en = GoogleTranslator(source='auto', target='english')
    translator_to_target = GoogleTranslator(source='english', target=src_lang)

    for sentence in sentences:
        try:
            # STEP A: Translate to English (If not already)
            if target_lang != "en":
                english_input = translator_to_en.translate(sentence)
            else:
                english_input = sentence
            
            # STEP B: Simplify using Qwen (High Accuracy in English)
            simple_english = _simplify_english_logic(english_input)
            
            # STEP C: Translate back to Target Language
            if target_lang != "en":
                simple_target = translator_to_target.translate(simple_english)
            else:
                simple_target = simple_english
                
            final_output.append(simple_target)
            
        except Exception as e:
            print(f"[Error] Pipeline failed on line: {e}")
            final_output.append(sentence) # Fallback to original

    return final_output


# -------------------------------------------------
# 1. STOPWORD LISTS (Hardcoded for Speed)
# -------------------------------------------------
# Words we should NEVER blank out because they are too easy or grammatical.

STOPWORDS_EN = {
    "the", "and", "is", "was", "are", "were", "to", "of", "in", "on", "at", "by", 
    "for", "with", "from", "that", "this", "it", "he", "she", "they", "we", "you", 
    "his", "her", "their", "has", "have", "had", "not", "but", "or", "as", "an"
}

STOPWORDS_HN = {
    "है", "हैं", "था", "थे", "थी", "का", "की", "के", "को", "में", "पे", "पर", 
    "से", "और", "तो", "भी", "ही", "ने", "कि", "यह", "वह", "मै", "हम", "तुम", 
    "आप", "वे", "उस", "इस", "क्या", "जो", "नही", "लिए", "साथ", "गया", "कर"
}

STOPWORDS_KN = {
    "ಮತ್ತು", "ಈ", "ಆ", "ನಾನು", "ನೀನು", "ಅವನು", "ಅವಳು", "ಅವರು", "ನಾವು", "ಇದು", 
    "ಅದು", "ಯಾಕೆ", "ಏನು", "ಹೇಗೆ", "ಯಾರು", "ಇದೆ", "ಆಗಿದೆ", "ಎಂದು", "ಒಂದು", 
    "ಬಗ್ಗೆ", "ಜೊತೆ", "ಇಲ್ಲ", "ಅಲ್ಲ", "ಮಾತ್ರ", "ಆದರೆ", "ನನ್ನ", "ನಿನ್ನ", "ಅವನ", 
    "ಗಾಗಿ", "ಇಂದ", "ಅಲ್ಲಿ", "ಇಲ್ಲಿ", "ಹಾಗೂ"
}

# -------------------------------------------------
# 2. PURE PYTHON LOGIC
# -------------------------------------------------
def _extract_json_from_text(text: str):
    """Robustly extracts JSON object from text."""
    text = _clean_text(text)
    # Find the first '{' and the last '}'
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        return match.group(0)
    return text
    
def _get_tokens(text: str, lang: str):
    """
    Splits text into words based on language script.
    """
    # Remove punctuation
    clean_text = re.sub(r'[.!?,;|"\'\(\)\-]', '', text)
    
    # Split by whitespace
    tokens = clean_text.split()
    return tokens

def _is_valid_candidate(word: str, lang: str):
    """
    Decides if a word is good enough to be a blank.
    """
    w_lower = word.lower().strip()
    
    # Rule 1: Length check (Indic languages need longer thresholds)
    min_len = 3 if lang == "en" else 2
    if len(w_lower) < min_len:
        return False
        
    # Rule 2: Stopword check
    if lang == "en" and w_lower in STOPWORDS_EN: return False
    if lang == "hn" and w_lower in STOPWORDS_HN: return False
    if lang == "kn" and w_lower in STOPWORDS_KN: return False
    
    return True

def generate_fill_in_the_blanks_python(simplified_lines: list, lang: str = "en"):
    """
    Generates FITB questions using only Python heuristics.
    Strategy: Pick the Longest Valid Word.
    """
    questions = []
    qid = 1
    
    for line in simplified_lines:
        # Clean line
        original_line = line.strip()
        if not original_line: continue
        
        tokens = _get_tokens(original_line, lang)
        candidates = []

        # Find valid words
        for word in tokens:
            if _is_valid_candidate(word, lang):
                candidates.append(word)
        
        if not candidates:
            continue

        # STRATEGY: Sort by length (Longest words are usually Nouns/Verbs)
        # We pick the longest word to be the "Blank"
        candidates.sort(key=len, reverse=True)
        chosen_word = candidates[0]
        
        # Create the blank sentence
        # We use simple string replace, but we try to match the specific instance
        # to preserve punctuation in the original line.
        
        # Regex to replace ONLY that specific word instance
        # escape() ensures special chars don't break regex
        try:
            # Simple replacement
            blank_sentence = original_line.replace(chosen_word, "______", 1)
            
            # Add to list
            questions.append({
                "id": qid,
                "original": original_line,
                "fill_blank": blank_sentence,
                "answer": chosen_word
            })
            qid += 1
        except Exception as e:
            print(f"Error processing line: {line} -> {e}")
            continue

    return questions

# -------------------------------------------------
# MCQ GENERATION (MULTI-LANGUAGE)
# -------------------------------------------------
def generate_mcq_questions(simplified_lines: list, lang_code: str):
    """
    Generates MCQs with 1 Correct Answer and 3 Smart Distractors.
    """
    load_qwen_model()
    questions = []
    qid = 1
    
    # Map code to full language name for the prompt
    lang_map = {"en": "English", "hn": "Hindi", "kn": "Kannada"}
    lang_name = lang_map.get(lang_code, "English")
    
    print(f"[MCQ] Generating questions for {len(simplified_lines)} lines in {lang_name}...")

    for sentence in simplified_lines:
        # Skip short/empty lines
        if len(sentence.split()) < 3: continue
        
        # Strict Prompt: We ask the model to act as a Teacher
        messages = [
            {
                "role": "system", 
                "content": "You are a strict JSON quiz generator."
            },
            {
                "role": "user", 
                "content": (
                    f"Task: Create a Multiple Choice Question (MCQ) from this {lang_name} sentence.\n"
                    "1. Pick ONE important word as the Correct Answer.\n"
                    "2. Create 3 plausible WRONG answers (Distractors) in {lang_name}.\n"
                    "3. Return strict JSON.\n\n"
                    f"Input Sentence: \"{sentence}\"\n"
                    "Output Format:\n"
                    "{\n"
                    "  \"question\": \"Question text here?\",\n"
                    "  \"options\": [\"Option A\", \"Option B\", \"Option C\", \"Option D\"],\n"
                    "  \"answer\": \"Correct Option\"\n"
                    "}\n"
                    "Output:"
                )
            }
        ]
        
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
        
        with torch.no_grad():
            output = model.generate(
                **inputs, 
                max_new_tokens=150, 
                do_sample=False, 
                temperature=0.01  # Precision mode
            )
            
        decoded = tokenizer.decode(output[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
        cleaned_json = _extract_json_from_text(decoded)
        
        try:
            parsed = json.loads(cleaned_json)
            
            # Validation: Ensure we have exactly 4 options and an answer
            if "options" in parsed and len(parsed["options"]) == 4 and "answer" in parsed:
                questions.append({
                    "id": qid,
                    "original_sentence": sentence,
                    "question": parsed["question"],
                    "options": parsed["options"],
                    "correct_answer": parsed["answer"]
                })
                qid += 1
            else:
                print(f"[Skip] Invalid MCQ format generated for: {sentence[:10]}...")
                
        except Exception as e:
            print(f"[Skip] JSON Error: {e}")
            continue
            
    return questions

# -------------------------------------------------
# MATCH THE FOLLOWING (MULTI-LANGUAGE)
# -------------------------------------------------
def generate_match_following(simplified_lines: list, lang_code: str):
    """
    Splits sentences into two parts (Left & Right) for matching.
    """
    load_qwen_model()
    pairs = []
    pid = 1
    
    lang_map = {"en": "English", "hn": "Hindi", "kn": "Kannada"}
    lang_name = lang_map.get(lang_code, "English")
    
    print(f"[Match] Generating pairs for {len(simplified_lines)} lines in {lang_name}...")

    for sentence in simplified_lines:
        if len(sentence.split()) < 3: continue
        
        messages = [
            {
                "role": "system", 
                "content": "You are a puzzle generator. Output only JSON."
            },
            {
                "role": "user", 
                "content": (
                    f"Task: Split this {lang_name} sentence into two meaningful parts for a 'Match the Following' game.\n"
                    "1. 'left_part': The Subject or first half.\n"
                    "2. 'right_part': The Definition or second half.\n"
                    "3. Return strict JSON.\n\n"
                    f"Input: \"{sentence}\"\n"
                    "Output Format: {\"left_part\": \"...\", \"right_part\": \"...\"}\n"
                    "Output:"
                )
            }
        ]
        
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
        
        with torch.no_grad():
            output = model.generate(
                **inputs, 
                max_new_tokens=100, 
                do_sample=False, 
                temperature=0.01
            )
            
        decoded = tokenizer.decode(output[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
        cleaned_json = _extract_json_from_text(decoded)
        
        try:
            parsed = json.loads(cleaned_json)
            if "left_part" in parsed and "right_part" in parsed:
                pairs.append({
                    "id": pid,
                    "original_sentence": sentence,
                    "left": parsed["left_part"],
                    "right": parsed["right_part"]
                })
                pid += 1
        except Exception as e:
            print(f"[Skip] Match Error: {e}")
            continue
            
    return pairs

# -------------------------------------------------
# TRUE / FALSE GENERATION
# -------------------------------------------------
def generate_true_false_questions(simplified_lines: list, lang_code: str):
    """
    Generates True/False questions.
    The model randomly decides to make a statement True (fact) or False (contradiction).
    """
    load_qwen_model()
    questions = []
    qid = 1
    
    lang_map = {"en": "English", "hn": "Hindi", "kn": "Kannada"}
    lang_name = lang_map.get(lang_code, "English")
    
    print(f"[T/F] Generating questions for {len(simplified_lines)} lines in {lang_name}...")

    for sentence in simplified_lines:
        if len(sentence.split()) < 3: continue
        
        # We tell the model to flip a coin: Make it True OR False.
        messages = [
            {
                "role": "system", 
                "content": "You are a quiz generator. Output only JSON."
            },
            {
                "role": "user", 
                "content": (
                    f"Task: Create a True/False statement based on this {lang_name} sentence.\n"
                    "1. Randomly decide to make the statement TRUE (keep meaning) or FALSE (change a key fact).\n"
                    "2. Return strict JSON.\n\n"
                    f"Input: \"{sentence}\"\n"
                    "Output Format:\n"
                    "{\n"
                    "  \"statement\": \"Statement text...\",\n"
                    "  \"answer\": \"True\" or \"False\"\n"
                    "}\n"
                    "Output:"
                )
            }
        ]
        
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
        
        with torch.no_grad():
            output = model.generate(
                **inputs, 
                max_new_tokens=100, 
                do_sample=True,      # Enable sampling so it randomly picks True or False
                temperature=0.7      # Higher temp = more variety in T/F generation
            )
            
        decoded = tokenizer.decode(output[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
        cleaned_json = _extract_json_from_text(decoded)
        
        try:
            parsed = json.loads(cleaned_json)
            if "statement" in parsed and "answer" in parsed:
                # Standardize answer to Boolean or String
                ans = parsed["answer"].strip().title() # "True" or "False"
                
                questions.append({
                    "id": qid,
                    "original_sentence": sentence,
                    "statement": parsed["statement"],
                    "options": ["True", "False"],
                    "correct_answer": ans
                })
                qid += 1
        except Exception as e:
            print(f"[Skip] T/F Error: {e}")
            continue
            
    return questions

# -------------------------------------------------
# SENTENCE ORDERING PUZZLE (JUMBLED WORDS)
# -------------------------------------------------
def generate_jumbled_sentences(simplified_lines: list):
    """
    Takes sentences and returns shuffled words for a reordering game.
    Uses Pure Python (Fast & Accurate).
    """
    questions = []
    qid = 1
    
    for sentence in simplified_lines:
        clean_sentence = sentence.strip()
        if not clean_sentence: continue

        # 1. Tokenize (Split by space)
        # We remove trailing punctuation like '.' or '|' so it doesn't give away the end.
        words = re.findall(r'\S+', clean_sentence)
        
        # Skip if sentence is too short (needs at least 3 words to be a puzzle)
        if len(words) < 3: continue
        
        # 2. Create the Jumbled Version
        jumbled_words = words.copy()
        random.shuffle(jumbled_words)
        
        # Make sure we didn't accidentally return the original order
        # If it matches, shuffle again once
        if jumbled_words == words:
            random.shuffle(jumbled_words)

        questions.append({
            "id": qid,
            "original_sentence": clean_sentence,
            "jumbled_words": jumbled_words,
            "correct_order": words 
        })
        qid += 1
            
    return questions
# -------------------------------------------------
# FILL BLANKS (Unchanged - uses English logic)
# -------------------------------------------------
# (Paste your existing fill_blanks logic here)
