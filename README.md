# Chat with your PDF

A Streamlit app for asking questions about a PDF. It extracts text from the PDF, splits it into overlapping chunks, finds relevant chunks using local semantic embeddings, and sends those chunks to the Groq API to generate an answer. Answers include source page references.

## Features

- Upload a PDF and ask questions in a chat interface.
- Search the document with the `all-MiniLM-L6-v2` sentence-transformer model and FAISS.
- Answer questions with the Groq chat completions API.
- Show relevant source text and page numbers with each answer.
- Keep recent chat history for follow-up questions.

## Requirements

- Python 3.10 or newer
- A [Groq API key](https://console.groq.com/keys)
- Internet access for the Groq API and the initial download of the embedding model

The app requires PDFs with selectable/extractable text. Scanned image-only PDFs are not OCR-processed.

## Setup

### 1. Get the project

Clone the GitHub repository and move into its directory:

```bash
git clone https://github.com/chinmay1302/PDF-RAG-ASSISTANT.git
cd PDF-RAG-ASSISTANT
```

### 2. Create and activate a virtual environment

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows PowerShell**

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure the Groq API key

Create a local `.env` file from the example:

**macOS / Linux**

```bash
cp .env.example .env
```

**Windows PowerShell**

```powershell
Copy-Item .env.example .env
```

Open `.env` and replace the placeholder with your Groq API key:

```dotenv
GROQ_API_KEY=your_actual_groq_api_key
```

Keep the key private. `.env` is ignored by Git; do not commit or share it. The `.env.example` file is safe to commit because it contains only a placeholder.

## Run the app

From the project directory, with the virtual environment activated:

```bash
streamlit run app.py
```

Streamlit prints a local URL (usually `http://localhost:8501`). Open it in your browser, upload a PDF, and enter a question in the chat box.

The embedding model is downloaded the first time the app starts and cached locally. Questions and retrieved PDF text are sent to Groq to generate answers; avoid uploading documents you are not permitted to share with that service.

## Project files

```text
.
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Troubleshooting

- **`GROQ_API_KEY is missing`**: Make sure `.env` is in the project directory, contains `GROQ_API_KEY=...`, and restart Streamlit after editing it.
- **Groq/API errors**: Check that the key is valid and that your Groq account can access the model configured in `app.py`.
- **No text found**: The PDF may consist of scanned images. This app currently does not perform OCR; use a text-based PDF.
- **Dependency installation errors**: Confirm that your Python version and operating system are supported by the packages in `requirements.txt`, then retry in a fresh virtual environment.
