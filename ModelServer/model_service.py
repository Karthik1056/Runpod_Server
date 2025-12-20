import re
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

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

def _extract_keywords(sentence: str, top_k: int = 2):
    words = re.findall(r"[A-Za-z']+", sentence)
    good = []
    for w in words:
        if w.lower() not in _STOPWORDS and len(w) > 4:
            good.append(w)
        if len(good) >= top_k:
            break
    return good if good else ["word"]

def _make_blank(sentence: str, keyword: str):
    return sentence.replace(keyword, "______", 1)



def get_game_simplified_response(input_text: str):
    simplified_lines = get_simplified_text(input_text)
    original_lines = re.split(r'(?<=[.!?])\s+', input_text.strip())

    game_output = []

    for orig, simp in zip(original_lines, simplified_lines):
        base = simp if simp else orig
        keywords = _extract_keywords(base)

        game_output.append({
            "fill_blank": [_make_blank(base, keywords[0])],
            "keywords": keywords,
            "simplified": base
        })

    return {
        "lines": game_output,
        "status": "success"
    }

def generate_fill_blanks_using_model(lesson_text: str):
    """
    Uses Qwen model to generate fill-in-the-blank questions
    for EACH sentence in the lesson.
    Returns clean JSON.
    """

    load_qwen_model()

    # Normalize text
    text = lesson_text.replace("\n", " ").replace("\r", " ")
    text = re.sub(r"\s+", " ", text).strip()

    sentences = re.split(r'(?<=[.!?])\s+', text)
    results = []
    sid = 1

    for sentence in sentences:
        if len(sentence.split()) < 6:
            continue

        messages = [
            {
                "role": "user",
                "content": (
                    "You are creating a fill-in-the-blank game for children.\n\n"
                    "Given the sentence below:\n"
                    "- Select ONE important word to hide\n"
                    "- Replace it with ______\n"
                    "- Do NOT change meaning\n"
                    "- Do NOT add new information\n\n"
                    "Return ONLY valid JSON in this exact format:\n"
                    "{\n"
                    '  "blank_sentence": "...",\n'
                    '  "answer": "..." \n'
                    "}\n\n"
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
            output = model.generate(
                **inputs,
                max_new_tokens=80,
                temperature=0.2,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id
            )

        decoded = tokenizer.decode(
            output[0][inputs["input_ids"].shape[-1]:],
            skip_special_tokens=True
        )

        decoded = _clean_text(decoded)

        try:
            parsed = json.loads(decoded)
            results.append({
                "sentence_id": sid,
                "original": sentence,
                "blank_sentence": parsed["blank_sentence"],
                "answer": parsed["answer"]
            })
            sid += 1
        except Exception:
            continue  # skip bad generations safely

    return {
        "game_type": "fill_in_the_blanks",
        "total_questions": len(results),
        "questions": results,
        "status": "success"
    }
