from flask import Flask, render_template, request, session, jsonify, redirect, url_for
import uuid

from hybrid_search import ProtocolRAGEngine

app = Flask(__name__)
app.secret_key = "super_secret_protocol_key"

rag_engine = ProtocolRAGEngine()

@app.route("/", methods=["GET", "POST"])
def index():
    if "user_session_id" not in session:
        session["user_session_id"] = str(uuid.uuid4()) 
    
    current_session = session["user_session_id"]

    if request.method == "POST":
        user_message = request.form.get("message")
        if user_message and user_message.strip():
            rag_engine.execute_pipeline(user_message, session_id=current_session)
        return redirect(url_for("index"))
    
    visible_history = rag_engine.get_history(current_session)
    return render_template("index.html", chat_history = visible_history)


@app.route("/clear", methods=["POST"])
def clear_chat():
    current_session = session.get("user_session_id")
    if current_session:
        rag_engine.clear_session(current_session)
    return jsonify({"status": "cleared"})

if __name__ == "__main__":
    app.run(debug=True, port=5000)