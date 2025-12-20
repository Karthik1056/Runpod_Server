import re
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import json
# -------------------------------------------------
# CONFIG
# -------------------------------------------------
MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32

model = None
tokenizer = None

# -------------------------------------------------
# LOAD MODEL (ONLY ONCE)
# -------------------------------------------------
def load_qwen_model(force_reload: bool = False):
    global model, tokenizer

    if model is not None and tokenizer is not None and not force_reload:
        return model, tokenizer

    print(f"[model_service] Loading {MODEL_NAME} on {DEVICE}...")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        use_fast=True,
        trust_remote_code=True
    )
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=DTYPE,
        device_map="auto" if DEVICE == "cuda" else {"": DEVICE},
        trust_remote_code=True
    )

    model.eval()
    print("[model_service] Model loaded successfully ✓")

    return model, tokenizer


# -------------------------------------------------
# CLEAN OUTPUT
# -------------------------------------------------
def _clean_text(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# -------------------------------------------------
# SIMPLIFY A SINGLE SENTENCE
# -------------------------------------------------
def simplify_single_sentence(sentence: str) -> str:
    load_qwen_model()

    messages = [
        {
            "role": "user",
            "content": (
                "Rewrite the sentence in very simple English for a young child with dyslexia.\n"
                "Rules:\n"
                "- Keep the SAME meaning\n"
                "- Do NOT change animals, people, or places\n"
                "- Do NOT add new ideas\n"
                "- Use short and easy words\n"
                "- Write ONE clear sentence only\n\n"
                f"Sentence: {sentence}"
            )
        }
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=45,
            temperature=0.3,
            do_sample=False,
            repetition_penalty=1.1,
            pad_token_id=tokenizer.eos_token_id
    )


    decoded = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[-1]:],
        skip_special_tokens=True
    )

    decoded = _clean_text(decoded)

    return decoded if decoded else sentence


# -------------------------------------------------
# PARAGRAPH → SENTENCE-BY-SENTENCE SIMPLIFICATION
# -------------------------------------------------
def get_simplified_text(input_text: str):
    # normalize whitespace
    text = input_text.replace("\n", " ").replace("\r", " ")
    text = re.sub(r"\s+", " ", text).strip()

    # sentence split (safe for stories)
    sentences = re.split(r'(?<=[.!?])\s+', text)
    sentences = [s.strip() for s in sentences if len(s.strip()) > 3]

    simplified = []

    for sentence in sentences:
        try:
            simplified.append(simplify_single_sentence(sentence))
        except Exception:
            simplified.append(sentence)

    return simplified


# -------------------------------------------------
# GAME MODE (OPTIONAL)
# -------------------------------------------------
_STOPWORDS = {
    "the","and","a","an","in","on","at","for","to","of","with",
    "is","are","was","were","be","by","that","this","it","as",
    "from","they","their","has","have","he","she","we","you","i"
}

# def _extract_keywords(sentence: str, top_k: int = 2):
#     words = re.findall(r"[A-Za-z']+", sentence)
#     good = []
#     for w in words:
#         if w.lower() not in _STOPWORDS and len(w) > 4:
#             good.append(w)
#         if len(good) >= top_k:
#             break
#     return good if good else ["word"]

# def _make_blank(sentence: str, keyword: str):
#     return sentence.replace(keyword, "______", 1)



# def _extract_json_from_text(text: str):
#     """
#     Robustly extracts a JSON object from a string, even if it's wrapped 
#     in Markdown code blocks or contains extra text.
#     """
#     # 1. Remove <think> tags if present
#     text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    
#     # 2. Try to find the JSON object using regex (from first { to last })
#     match = re.search(r"\{.*\}", text, re.DOTALL)
#     if match:
#         json_str = match.group(0)
#     else:
#         # Fallback: just clean the original text
#         json_str = text

#     # 3. Clean up any remaining markdown backticks
#     json_str = json_str.replace("```json", "").replace("```", "").strip()
    
#     return json_str

# def generate_fill_blanks_using_model(lesson_text: str):
#     """
#     Uses Qwen model to generate fill-in-the-blank questions
#     for EACH sentence in the lesson.
#     Returns clean JSON.
#     """
#     load_qwen_model()

#     # Normalize text
#     text = lesson_text.replace("\n", " ").replace("\r", " ")
#     text = re.sub(r"\s+", " ", text).strip()

#     sentences = re.split(r'(?<=[.!?])\s+', text)
#     results = []
#     sid = 1

#     print(f"[Debug] Total sentences found: {len(sentences)}")

#     for sentence in sentences:
#         # Check word count (adjusted to > 3 to catch short sentences like "I like cats.")
#         if len(sentence.split()) < 4: 
#             print(f"[Debug] Skipping short sentence: {sentence}")
#             continue

#         print(f"[Debug] Processing Sentence {sid}: {sentence[:30]}...")

#         messages = [
#             {
#                 "role": "user",
#                 "content": (
#                     "You are a teacher creating a fill-in-the-blank question.\n"
#                     "Task:\n"
#                     "1. Select ONE important word from the sentence to hide.\n"
#                     "2. Replace that word with '______'.\n"
#                     "3. Return the result in STRICT JSON format.\n\n"
#                     f"Sentence: \"{sentence}\"\n\n"
#                     "Output JSON format:\n"
#                     "{\n"
#                     '  "blank_sentence": "The ______ is blue.",\n'
#                     '  "answer": "sky"\n'
#                     "}"
#                 )
#             }
#         ]

#         prompt = tokenizer.apply_chat_template(
#             messages,
#             tokenize=False,
#             add_generation_prompt=True
#         )

#         inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)

#         with torch.no_grad():
#             output = model.generate(
#                 **inputs,
#                 max_new_tokens=100,
#                 temperature=0.1,  # Lower temp = more consistent formatting
#                 do_sample=False,
#                 pad_token_id=tokenizer.eos_token_id
#             )

#         decoded = tokenizer.decode(
#             output[0][inputs["input_ids"].shape[-1]:],
#             skip_special_tokens=True
#         )

#         # --- THE FIX: Extract JSON robustly ---
#         cleaned_json_str = _extract_json_from_text(decoded)

#         try:
#             parsed = json.loads(cleaned_json_str)
            
#             # Validate keys exist
#             if "blank_sentence" in parsed and "answer" in parsed:
#                 results.append({
#                     "sentence_id": sid,
#                     "original": sentence,
#                     "blank_sentence": parsed["blank_sentence"],
#                     "answer": parsed["answer"]
#                 })
#                 print(f"[Debug] Success Sentence {sid}!")
#                 sid += 1
#             else:
#                 print(f"[Debug] Failed validation for Sentence {sid}. Keys missing.")

#         except json.JSONDecodeError as e:
#             print(f"[Debug] JSON Error on Sentence {sid}: {e}")
#             print(f"[Debug] Raw Output was: {decoded}")
#             print(f"[Debug] Cleaned String was: {cleaned_json_str}")
#             continue 

#     return {
#         "game_type": "fill_in_the_blanks",
#         "total_questions": len(results),
#         "questions": results,
#         "status": "success"
#     }


def generate_fill_blanks_using_model(lesson_text: str):
    """
    Generate fill-in-the-blank questions using the model
    ONLY to choose the important word.
    JSON is constructed by code (safe & stable).
    """

    load_qwen_model()

    # Normalize text
    text = lesson_text.replace("\n", " ").replace("\r", " ")
    text = re.sub(r"\s+", " ", text).strip()

    sentences = re.split(r'(?<=[.!?])\s+', text)

    results = []
    sid = 1

    for sentence in sentences:
        if len(sentence.split()) < 4:
            continue

        # ---- MODEL PROMPT (WORD ONLY) ----
        prompt = (
            "Pick ONE important word from the sentence below.\n"
            "Return ONLY the word. No explanation.\n\n"
            f"Sentence: {sentence}"
        )

        inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)

        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_new_tokens=10,
                temperature=0.2,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id
            )

        
        word = tokenizer.decode(
            output[0][inputs["input_ids"].shape[-1]:],
            skip_special_tokens=True
        )

# CLEAN THE WORD
        word = word.strip()
        word = re.sub(r"[^A-Za-z]", "", word)  # remove punctuation, spaces, etc.

        # FINAL SAFETY CHECK
        if not word:
            continue

        if not re.search(rf"\b{re.escape(word)}\b", sentence, re.IGNORECASE):
            continue
        
        # ---- CREATE BLANK ----
        blank_sentence = re.sub(
            rf"\b{re.escape(word)}\b",
            "______",
            sentence,
            count=1,
            flags=re.IGNORECASE
        )

        results.append({
            "sentence_id": sid,
            "original": sentence,
            "blank_sentence": blank_sentence,
            "answer": word
        })
        sid += 1

    return {
        "game_type": "fill_in_the_blanks",
        "total_questions": len(results),
        "questions": results,
        "status": "success"
    }
