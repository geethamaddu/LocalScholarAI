import os
from flask import Flask, render_template, request
from langchain_community.llms import Ollama
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import DocArrayInMemorySearch
from langchain.chains import RetrievalQA

app = Flask(__name__)

# PDF upload directory
UPLOAD_FOLDER = 'pdfs'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# LLM and embedding model
llm = Ollama(model="llama2:7b")
embed = OllamaEmbeddings(model="nomic-embed-text")

# Global vectorstore variable
vectorstore = None

@app.route('/', methods=['GET', 'POST'])
def index():
    global vectorstore
    message = ""
    answer = ""

    if request.method == 'POST':
        if 'pdf' not in request.files:
            message = "No file part in the request."
        else:
            pdf = request.files['pdf']
            if pdf.filename == '':
                message = "No file selected."
            elif pdf and pdf.filename.lower().endswith('.pdf'):
                filepath = os.path.join(UPLOAD_FOLDER, pdf.filename)
                pdf.save(filepath)
                loader = PyPDFLoader(filepath)
                docs = loader.load_and_split()
                vectorstore = DocArrayInMemorySearch.from_documents(docs, embedding=embed)
                message = f"File Uploaded successfully!!!: {pdf.filename}"
            else:
                message = "Only PDF files are supported."

    return render_template('index.html', message=message, answer=answer)

@app.route('/ask', methods=['POST'])
def ask():
    global vectorstore
    question = request.form.get('question')
    message = ""
    answer = ""

    if not vectorstore:
        message = "Please upload a PDF first."
    else:
        qa = RetrievalQA.from_chain_type(llm=llm, chain_type="stuff", retriever=vectorstore.as_retriever())
        answer = qa.run(question)

    return render_template('index.html', message=message, answer=answer)

if __name__ == '__main__':
    app.run(debug=True)
