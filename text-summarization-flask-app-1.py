import pickle
import nltk
import numpy as np
import networkx as nx
from nltk.tokenize import sent_tokenize
from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
from sklearn.metrics.pairwise import cosine_similarity

# Download necessary NLTK resources
nltk.download('punkt')

# Load the pre-trained model
with open("text_summarization_model.pkl", "rb") as model_file:
    model_data = pickle.load(model_file)

vectorizer = model_data["vectorizer"]

app = Flask(__name__)
CORS(app)

# Function to perform extractive summarization
def extractive_summarization(text, num_sentences=3):
    sentences = sent_tokenize(text)
    
    if len(sentences) <= num_sentences:
        return "The text is too short for summarization!"
    
    sentence_vectors = vectorizer.transform(sentences)
    similarity_matrix = cosine_similarity(sentence_vectors)
    
    graph = nx.from_numpy_array(similarity_matrix)
    scores = nx.pagerank(graph)
    
    ranked_sentences = sorted(((scores[i], s) for i, s in enumerate(sentences)), reverse=True)
    summary_sentences = [ranked_sentences[i][1] for i in range(min(num_sentences, len(ranked_sentences)))]
    
    return " ".join(summary_sentences)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/summarize', methods=['POST'])
def summarize():
    data = request.get_json()
    
    if not data or 'text' not in data:
        return jsonify({'error': 'No text provided'}), 400
    
    text = data['text']
    num_sentences = int(data.get('num_sentences', 3))
    
    try:
        summary = extractive_summarization(text, num_sentences)
        return jsonify({'summary': summary})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True)
