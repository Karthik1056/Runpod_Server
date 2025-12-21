# # app.py
# from flask import Flask, request, jsonify
# import json
# import model_service

# app = Flask(__name__)
# app.config["JSONIFY_PRETTYPRINT_REGULAR"] = True

# model_service.load_qwen_model()

# # ---------------------------------------------------------
# # SIMPLE SAVE ENDPOINT
# # ---------------------------------------------------------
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


# # ---------------------------------------------------------
# # GAME MODE (PER LINE)
# # ---------------------------------------------------------
# @app.route("/game_simplify", methods=["POST"])
# def game_simplify():
#     data = request.get_json()
#     if not data or "text" not in data:
#         return {"status": "error", "message": "Missing 'text'"}, 400

#     input_text = data["text"].strip()
#     result = model_service.get_game_simplified_response(input_text)

#     with open("saved_game_output.json", "w", encoding="utf-8") as f:
#         json.dump(result, f, indent=4)

#     return jsonify(result), 200


# # @app.route("/generate_fill_blanks", methods=["POST"])
# # def generate_fill_blanks():
# #     data = request.get_json()

# #     if not data or "text" not in data:
# #         return {"status": "error", "message": "Missing 'text'"}, 400

# #     result = model_service.generate_fill_blanks_using_model(data["text"])
# #     return jsonify(result), 200
# @app.route("/fill_blanks", methods=["POST"])
# def fill_blanks():
#     data = request.get_json()

#     if not data or "text" not in data:
#         return {"status": "error", "message": "Missing text"}, 400

#     result = model_service.generate_fill_in_the_blanks(data["text"])
#     return jsonify(result), 200

# # ---------------------------------------------------------
# # RUN
# # ---------------------------------------------------------
# if __name__ == "__main__":
#     print("[app] Server running at http://127.0.0.1:5000")
#     app.run(host="0.0.0.0", port=5000)



# app.py
from flask import Flask, request, jsonify
import json
import model_service

app = Flask(__name__)
app.config["JSONIFY_PRETTYPRINT_REGULAR"] = True

# Initialize model on startup
model_service.load_qwen_model()

# ---------------------------------------------------------
# SIMPLIFY ENDPOINT (UPDATED FOR LANGUAGE)
# ---------------------------------------------------------
@app.route("/simplify_and_save", methods=["POST"])
def simplify_and_save():
    data = request.get_json()

    if not data or "text" not in data:
        return {"status": "error", "message": "Missing field 'text'"}, 400

    input_text = data["text"].strip()
    # Get language from request, default to 'en'
    lang = data.get("language", "en") 

    simplified_lines = model_service.get_simplified_text(input_text, lang=lang)

    output = {
        "language": lang,
        "simplified_lines": simplified_lines,
        "status": "success"
    }

    # Optional: Save to file (overwrites previous)
    with open("saved_output.json", "w", encoding="utf-8") as f:
        json.dump(output, f, indent=4, ensure_ascii=False)

    return jsonify(output), 200

# ---------------------------------------------------------
# FILL BLANKS ENDPOINT (UPDATED FOR LANGUAGE)
# ---------------------------------------------------------
@app.route("/fill_blanks", methods=["POST"])
def fill_blanks():
    data = request.get_json()

    if not data or "text" not in data:
        return {"status": "error", "message": "Missing text"}, 400

    input_text = data["text"].strip()
    # Get language from request, default to 'en'
    lang = data.get("language", "en")

    result = model_service.generate_fill_in_the_blanks(input_text, lang=lang)
    
    return jsonify(result), 200

# ---------------------------------------------------------
# RUN
# ---------------------------------------------------------
if __name__ == "__main__":
    print("[app] Server running at http://0.0.0.0:5000")
    app.run(host="0.0.0.0", port=5000)