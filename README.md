# 📄 PDF Reader Chatbot

An AI-powered PDF Reader Chatbot built using **LangChain, Groq, Hugging Face Embeddings, and Chroma Cloud**. It uses **Retrieval-Augmented Generation (RAG)** to understand PDF documents and answer user questions based on their contents.

Instead of manually searching through lengthy documents, users can interact with a PDF through a conversational interface in the terminal.

## 🚀 Features

- **PDF Document Loading:** Extracts text from PDF documents using PyPDFLoader.
- **Text Chunking:** Splits extracted text into smaller, overlapping chunks for efficient retrieval.
- **Semantic Embeddings:** Converts text chunks into vector embeddings using Hugging Face's `all-MiniLM-L6-v2` model.
- **Cloud Vector Database:** Stores and retrieves document embeddings using Chroma Cloud.
- **Semantic Search:** Retrieves the most relevant document chunks based on the user's question.
- **LLM-Powered Responses:** Uses Groq-hosted language models to generate contextual answers.
- **RAG Pipeline:** Combines document retrieval and language generation using LangChain Expression Language (LCEL).
- **Context-Aware Answers:** Instructs the model to answer using the retrieved document context rather than inventing information.
- **Page References:** Includes PDF page information in the retrieved context to help locate relevant information.

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| LangChain | RAG pipeline and LLM orchestration |
| Groq | LLM inference |
| Hugging Face | Text embedding generation |
| Sentence Transformers | `all-MiniLM-L6-v2` embedding model |
| Chroma Cloud | Cloud-based vector database |
| PyPDFLoader | PDF document loading |
| RecursiveCharacterTextSplitter | Text chunking |
| LCEL | Building the retrieval and generation chain |
| python-dotenv | Environment variable management |

## 🧠 How It Works

The application follows a Retrieval-Augmented Generation (RAG) architecture.

```text
             PDF Document
                  |
                  ▼
           PyPDFLoader
                  |
                  ▼
          Extract PDF Text
                  |
                  ▼
       Recursive Text Splitter
                  |
                  ▼
          Text Chunks
                  |
                  ▼
       Hugging Face Embeddings
                  |
                  ▼
            Chroma Cloud
          (Vector Database)


          USER QUESTION
                  |
                  ▼
          Query Embedding
                  |
                  ▼
        Semantic Retrieval
                  |
                  ▼
       Relevant Document Chunks
                  |
                  ▼
       Context + User Question
                  |
                  ▼
             Chat Prompt
                  |
                  ▼
             Groq LLM
                  |
                  ▼
          Generated Answer
```

### RAG Pipeline

1. **Document Loading:** The PDF is loaded and its text is extracted page by page.
2. **Text Splitting:** The extracted text is divided into smaller chunks using `RecursiveCharacterTextSplitter`.
3. **Embedding Generation:** Hugging Face converts each chunk into a numerical vector representation.
4. **Vector Storage:** The embeddings and corresponding document chunks are stored in Chroma Cloud.
5. **Retrieval:** When a user asks a question, the retriever searches for the five most relevant chunks.
6. **Prompt Construction:** The retrieved context and user's question are passed to a ChatPromptTemplate.
7. **Response Generation:** Groq's LLM generates an answer using the retrieved context.

## 📂 Project Structure

```text
PDF-Reader-Chatbot/
│
├── data/
│   └── sample.pdf
│
├── app.py
├── .env
├── .gitignore
├── requirements.txt
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/PDF-Reader-Chatbot.git
cd PDF-Reader-Chatbot
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root directory.

Add the following credentials:

```env
GROQ_API_KEY=your_groq_api_key

CHROMA_API_KEY=your_chroma_api_key
CHROMA_TENANT=your_chroma_tenant
CHROMA_DATABASE=your_chroma_database
```

You will need:

- **Groq API Key:** Obtain it from [Groq Console](https://console.groq.com/).
- **Chroma Cloud Credentials:** Obtain them from [Chroma Cloud](https://www.trychroma.com/).

Never commit your API keys or `.env` file to GitHub.

### 5. Add your PDF

Place your PDF document inside the `data/` directory.

```text
data/
└── sample.pdf
```

The current implementation is configured to process one PDF at a time.

### 6. Run the application

```bash
python app.py
```

Once the application starts, enter your questions in the terminal.

Type `exit`, `quit`, or `bye` to stop the chatbot.

## 💬 Example Interaction

```text
PDF Reader Chatbot is ready!

You: What is this document about?

Bot: The document discusses ...

You: Explain the main concepts covered in Chapter 2.

Bot: Based on the retrieved document content ...

You: exit

Exiting chatbot...
```

*The responses above illustrate the expected interaction format.*

## 🔑 Important Implementation Details

### Text Chunking

The application uses:

```python
RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)
```

- `chunk_size = 500`: Limits the size of individual text chunks.
- `chunk_overlap = 100`: Preserves contextual continuity between consecutive chunks.

### Embedding Model

The project uses:

```python
sentence-transformers/all-MiniLM-L6-v2
```

This model converts text into vector representations that allow semantically similar content to be retrieved.

### Vector Database

Chroma Cloud is used to store document embeddings and perform similarity-based retrieval.

### Language Model

The chatbot uses Groq for LLM inference. The model identifier is configurable in the application.

## ⚠️ Current Limitations

- Supports one PDF document at a time.
- Uses a terminal-based interface.
- Does not maintain conversational memory between questions.
- The current indexing implementation clears and rebuilds the dedicated Chroma collection when the application runs.
- Answers depend on the quality of PDF text extraction and retrieval.
- Page references are based on the metadata supplied by the PDF loader.

**Note:** Use a dedicated Chroma Cloud collection for this application because the current indexing process deletes existing records in that collection before inserting new chunks.

## 🔮 Future Improvements

- [ ] Build a Streamlit or React-based user interface.
- [ ] Support multiple PDF uploads.
- [ ] Implement conversational memory.
- [ ] Add source-document citations and clickable page references.
- [ ] Implement incremental document indexing to avoid unnecessary re-embedding.
- [ ] Add document management and deletion functionality.
- [ ] Improve retrieval using metadata filtering and reranking.
- [ ] Deploy the application as a web-based chatbot.

## 🎯 Learning Objectives

This project explores the practical implementation of:

- Retrieval-Augmented Generation (RAG).
- LangChain document loaders and text splitters.
- Vector embeddings and semantic search.
- Cloud-based vector databases.
- LLM integration using Groq.
- LangChain Expression Language (LCEL).
- End-to-end document question-answering pipelines.

## 👨‍💻 Author

**Sagnik Ghosh**

- GitHub: [@Sagnik0310](https://github.com/Sagnik0310)

---

If you find this project useful, consider giving the repository a ⭐!