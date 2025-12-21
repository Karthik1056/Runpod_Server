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






# version 2

import re
import torch
import json
from collections import Counter
from transformers import AutoModelForCausalLM, AutoTokenizer

# -------------------------------------------------
# CONFIG
# -------------------------------------------------
MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32

model = None
tokenizer = None

# Helper to map codes to full names for the Prompt
LANG_MAP = {
    "en": "English",
    "hn": "Hindi",
    "kn": "Kannada"
}

# -------------------------------------------------
# LOAD MODEL
# -------------------------------------------------
def load_qwen_model(force_reload: bool = False):
    global model, tokenizer
    if model is not None and tokenizer is not None and not force_reload:
        return model, tokenizer

    print(f"[model_service] Loading {MODEL_NAME} on {DEVICE}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, torch_dtype=DTYPE, device_map="auto" if DEVICE == "cuda" else {"": DEVICE}, trust_remote_code=True
    )
    model.eval()
    print("[model_service] Model loaded successfully ✓")
    return model, tokenizer

def _clean_text(text: str) -> str:
    # Remove <think> tags and markdown
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = text.replace("```json", "").replace("```", "").replace("**", "")
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def _extract_json_from_text(text: str):
    text = _clean_text(text)
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        return match.group(0)
    return text

# -------------------------------------------------
# UNIFIED SIMPLIFICATION (English Prompt for All)
# -------------------------------------------------
def simplify_single_sentence(sentence: str, lang_code: str) -> str:
    load_qwen_model()
    
    full_lang = LANG_MAP.get(lang_code, "English")

    # ONE PROMPT TO RULE THEM ALL
    # We instruct the model in English, but tell it to output in the target language.
    messages = [
        {
            "role": "system", 
            "content": f"You are a helpful teacher. You simplify {full_lang} text for children."
        },
        {
            "role": "user", 
            "content": (
                f"Task: Rewrite the following {full_lang} sentence to make it very simple and easy to read.\n"
                "Rules:\n"
                "- Keep the EXACT same meaning\n"
                "- Use easier words\n"
                f"- Output ONLY the simplified {full_lang} sentence\n"
                "- Do NOT explain anything\n\n"
                f"Input ({full_lang}): \"{sentence}\"\n"
                "Output:"
            )
        }
    ]
    
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)

    with torch.no_grad():
        outputs = model.generate(
            **inputs, max_new_tokens=80, do_sample=False, pad_token_id=tokenizer.eos_token_id
        )

    decoded = tokenizer.decode(outputs[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
    return _clean_text(decoded)

def get_simplified_text(input_text: str, lang: str = "en"):
    # 1. CLEANUP: Handle newlines to fix "large paragraph" formatting
    text = input_text.replace("\n", " ").strip()
    
    # 2. SMART SPLIT: Split by English (.), Hindi (|), or Kannada (|) punctuation
    # This logic handles Large Paragraphs by breaking them down
    sentences = re.split(r'(?<=[.!?|।])\s+', text)
    
    sentences = [s.strip() for s in sentences if len(s.strip()) > 2]

    simplified = []
    print(f"[Debug] Simplifying {len(sentences)} sentences for language: {lang}")

    for sentence in sentences:
        try:
            # Process one by one
            out = simplify_single_sentence(sentence, lang)
            simplified.append(out)
        except Exception as e:
            print(f"[Error] Failed to simplify: {sentence[:20]}... {e}")
            simplified.append(sentence) # Fallback to original

    return simplified

# -------------------------------------------------
# FILL IN THE BLANKS 
# -------------------------------------------------

# Strategy A: Python Logic (Fastest for English)
STOPWORDS_EN = {
    "the","and","a","an","in","on","at","for","to","of","with",
    "is","are","was","were","be","by","that","this","it","as","from"
}

def _tokenize_en(text: str):
    return re.findall(r"[A-Za-z']+", text)

def _generate_python_blanks(sentences):
    all_words = []
    for s in sentences: all_words.extend(_tokenize_en(s))
    word_freq = Counter(w.lower() for w in all_words)
    used_words = set()
    questions = []
    qid = 1

    for sentence in sentences:
        if len(sentence.split()) < 4: continue
        words = _tokenize_en(sentence)
        chosen_word = None
        for word in words:
            lw = word.lower()
            if lw not in STOPWORDS_EN and lw not in used_words and len(lw) > 3 and word_freq[lw] >= 1:
                chosen_word = word
                break 
        
        if chosen_word:
            used_words.add(chosen_word.lower())
            blank = re.sub(rf"\b{re.escape(chosen_word)}\b", "______", sentence, count=1)
            questions.append({"id": qid, "original": sentence, "fill_blank": blank, "answer": chosen_word})
            qid += 1
    return questions

# Strategy B: Model Logic (Unified English Prompt for Hindi/Kannada)
def _generate_model_blanks(sentences, lang_code="en"):
    load_qwen_model()
    questions = []
    qid = 1
    full_lang = LANG_MAP.get(lang_code, "English")
    
    for sentence in sentences:
        if len(sentence.split()) < 3: continue
        
        # English Prompt asking for Foreign Language Output
        messages = [
            {"role": "system", "content": "You are a JSON generator for educational games."},
            {"role": "user", "content": (
                f"Task: Create a fill-in-the-blank question for this {full_lang} sentence.\n"
                "1. Hide ONE important word (noun/verb).\n"
                "2. Replace it with '______'.\n"
                "3. Return strict JSON.\n\n"
                f"Input: \"{sentence}\"\n"
                "Output Format: {\"blank_sentence\": \"...\", \"answer\": \"...\"}\n"
                "Output:"
            )}
        ]
        
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
        
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=90, do_sample=False)
            
        decoded = tokenizer.decode(output[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
        cleaned = _extract_json_from_text(decoded)
        
        try:
            parsed = json.loads(cleaned)
            if "blank_sentence" in parsed and "answer" in parsed:
                questions.append({
                    "id": qid,
                    "original": sentence,
                    "fill_blank": parsed["blank_sentence"],
                    "answer": parsed["answer"]
                })
                qid += 1
        except:
            continue
            
    return questions

def generate_fill_in_the_blanks(text: str, lang: str = "en"):
    text = text.replace("\n", " ").strip()
    # Split using Hindi/Kannada danda (|) or English dots
    sentences = re.split(r'(?<=[.!?|।])\s+', text)
    sentences = [s.strip() for s in sentences if len(s.strip()) > 0]

    if lang == "en":
        questions = _generate_python_blanks(sentences)
    else:
        questions = _generate_model_blanks(sentences, lang)

    return {
        "game_type": "fill_in_the_blanks",
        "language": lang,
        "total_questions": len(questions),
        "questions": questions,
        "status": "success"
    }