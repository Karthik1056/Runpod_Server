# app.py
from flask import Flask, request, jsonify
import json
import model_service

app = Flask(__name__)
app.config["JSONIFY_PRETTYPRINT_REGULAR"] = True

model_service.load_qwen_model()

# ---------------------------------------------------------
# SIMPLE SAVE ENDPOINT
# ---------------------------------------------------------
# @app.route("/simplify_and_save", methods=["POST"])
# def simplify_and_save():
#     data = request.get_json()

#     if not data or "text" not in data:
#         return {"status": "error", "message": "Missing field 'text'"}, 400

#     input_text = data["text"].strip()
#     simplified_lines = model_service.get_simplified_text(input_text)

#     output = {
#         "simplified_lines": simplified_lines,
#         "status": "success"
#     }

#     with open("saved_output.json", "w", encoding="utf-8") as f:
#         json.dump(output, f, indent=4)

#     return jsonify(output), 200

# In app.py
@app.route("/simplify_and_save", methods=["POST"])
def simplify_and_save():
    data = request.get_json()
    input_text = data.get("text", "").strip()
    lang = data.get("language", "en")  # 'kn', 'hn', or 'en'

    # The new service handles the translation loop automatically
    simplified_lines = model_service.get_simplified_text(input_text, target_lang=lang)

    return jsonify({
        "status": "success",
        "language": lang,
        "simplified_lines": simplified_lines
    })


# ---------------------------------------------------------
# GAME MODE (PER LINE)
# ---------------------------------------------------------
@app.route("/game_simplify", methods=["POST"])
def game_simplify():
    data = request.get_json()
    if not data or "text" not in data:
        return {"status": "error", "message": "Missing 'text'"}, 400

    input_text = data["text"].strip()
    result = model_service.get_game_simplified_response(input_text)

    with open("saved_game_output.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=4)

    return jsonify(result), 200


# @app.route("/generate_fill_blanks", methods=["POST"])
# def generate_fill_blanks():
#     data = request.get_json()

#     if not data or "text" not in data:
#         return {"status": "error", "message": "Missing 'text'"}, 400

#     result = model_service.generate_fill_blanks_using_model(data["text"])
#     return jsonify(result), 200

@app.route("/fill_blanks", methods=["POST"])
def fill_blanks():
    data = request.get_json()

    if not data or "text" not in data:
        return {"status": "error", "message": "Missing text"}, 400

    result = model_service.generate_fill_in_the_blanks(data["text"])
    return jsonify(result), 200


@app.route("/generate_quiz_fill", methods=["POST"])
def generate_quiz():
    data = request.get_json()

    # Validate Input
    if not data or "simplified_lines" not in data:
        return {"status": "error", "message": "Missing 'simplified_lines' list"}, 400

    lines = data["simplified_lines"]
    lang = data.get("language", "en") # 'kn', 'hn', 'en'

    if not isinstance(lines, list):
         return {"status": "error", "message": "'simplified_lines' must be a list"}, 400

    # USE PURE PYTHON FUNCTION
    quiz_questions = model_service.generate_fill_in_the_blanks_python(lines, lang)

    output = {
        "status": "success",
        "language": lang,
        "total_questions": len(quiz_questions),
        "questions": quiz_questions
    }

    return jsonify(output), 200

@app.route("/generate_mcq", methods=["POST"])
def generate_mcq():
    data = request.get_json()

    # Validate Input
    if not data or "simplified_lines" not in data:
        return {"status": "error", "message": "Missing 'simplified_lines' list"}, 400

    lines = data["simplified_lines"]
    lang = data.get("language", "en") # 'kn', 'hn', 'en'

    if not isinstance(lines, list):
         return {"status": "error", "message": "'simplified_lines' must be a list"}, 400

    # GENERATE MCQs
    mcq_questions = model_service.generate_mcq_questions(lines, lang)

    output = {
        "status": "success",
        "language": lang,
        "total_questions": len(mcq_questions),
        "questions": mcq_questions
    }
    
    # Save for debugging
    with open("saved_mcq.json", "w", encoding="utf-8") as f:
        json.dump(output, f, indent=4, ensure_ascii=False)

    return jsonify(output), 200

@app.route("/generate_match", methods=["POST"])
def generate_match():
    data = request.get_json()

    if not data or "simplified_lines" not in data:
        return {"status": "error", "message": "Missing 'simplified_lines' list"}, 400

    lines = data["simplified_lines"]
    lang = data.get("language", "en")

    if not isinstance(lines, list):
         return {"status": "error", "message": "'simplified_lines' must be a list"}, 400

    # GENERATE PAIRS
    match_pairs = model_service.generate_match_following(lines, lang)

    output = {
        "status": "success",
        "language": lang,
        "total_pairs": len(match_pairs),
        "pairs": match_pairs
    }
    
    with open("saved_match.json", "w", encoding="utf-8") as f:
        json.dump(output, f, indent=4, ensure_ascii=False)

    return jsonify(output), 200

@app.route("/generate_tf", methods=["POST"])
def generate_tf():
    data = request.get_json()

    if not data or "simplified_lines" not in data:
        return {"status": "error", "message": "Missing 'simplified_lines' list"}, 400

    lines = data["simplified_lines"]
    lang = data.get("language", "en")

    if not isinstance(lines, list):
         return {"status": "error", "message": "'simplified_lines' must be a list"}, 400

    # GENERATE T/F
    tf_questions = model_service.generate_true_false_questions(lines, lang)

    output = {
        "status": "success",
        "language": lang,
        "total_questions": len(tf_questions),
        "questions": tf_questions
    }
    
    with open("saved_tf.json", "w", encoding="utf-8") as f:
        json.dump(output, f, indent=4, ensure_ascii=False)

    return jsonify(output), 200


@app.route("/generate_jumbled", methods=["POST"])
def generate_jumbled():
    data = request.get_json()

    if not data or "simplified_lines" not in data:
        return {"status": "error", "message": "Missing 'simplified_lines' list"}, 400

    lines = data["simplified_lines"]
    # We don't strictly need 'language' for this logic, but good to have
    lang = data.get("language", "en") 

    if not isinstance(lines, list):
         return {"status": "error", "message": "'simplified_lines' must be a list"}, 400

    # GENERATE JUMBLED WORDS
    # Note: We use the Python function directly here
    jumbled_questions = model_service.generate_jumbled_sentences(lines)

    output = {
        "status": "success",
        "language": lang,
        "total_questions": len(jumbled_questions),
        "questions": jumbled_questions
    }
    
    with open("saved_jumbled.json", "w", encoding="utf-8") as f:
        json.dump(output, f, indent=4, ensure_ascii=False)

    return jsonify(output), 200

@app.route("/generate_syllables", methods=["POST"])
def generate_syllables():
    data = request.get_json()
    lines = data.get("simplified_lines", [])
    lang = data.get("language", "en")
    
    questions = model_service.generate_syllable_splitter(lines, lang)
    
    output = {
        "status": "success",
        "language": lang,
        "questions": questions
    }
    
    # Debug save
    with open("saved_syllables.json", "w", encoding="utf-8") as f:
        json.dump(output, f, indent=4, ensure_ascii=False)

    return jsonify(output), 200


@app.route("/generate_missing_letters", methods=["POST"])
def generate_missing_letters():
    data = request.get_json()
    
    lines = data.get("simplified_lines", [])
    lang = data.get("language", "en")
    
    if not isinstance(lines, list):
         return {"status": "error", "message": "'simplified_lines' must be a list"}, 400
    
    questions = model_service.generate_missing_letters(lines, lang)
    
    output = {
        "status": "success",
        "language": lang,
        "total_questions": len(questions),
        "questions": questions
    }
    
    return jsonify(output), 200
    
if __name__ == "__main__":
    print("[app] Server running at http://127.0.0.1:5000")
    app.run(host="0.0.0.0", port=5000)



