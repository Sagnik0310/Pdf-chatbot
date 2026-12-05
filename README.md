# PDF Reader Chatbot

An AI-powered PDF Reader Chatbot built using **LangChain, Groq, Hugging Face Embeddings, and Chroma Cloud**. The application leverages **Retrieval-Augmented Generation (RAG)** to understand PDF documents and generate contextually relevant answers to user queries.

Instead of manually navigating lengthy documents, users can interact with PDF files through a conversational interface in the terminal, making document analysis and information retrieval more efficient.

## Features

- **PDF Document Loading:** Extracts text from PDF documents using LangChain's `PyPDFLoader`.
- **Intelligent Text Chunking:** Divides extracted text into smaller, overlapping chunks to improve retrieval accuracy.
- **Semantic Embeddings:** Generates vector representations using Hugging Face's `all-MiniLM-L6-v2` embedding model.
- **Cloud-Based Vector Storage:** Stores and manages document embeddings using Chroma Cloud.
- **Semantic Search:** Retrieves the five most relevant document chunks based on the user's query.
- **LLM-Powered Responses:** Uses Groq-hosted language models to generate contextual answers.
- **RAG Architecture:** Integrates document retrieval and response generation using LangChain Expression Language (LCEL).
- **Context-Grounded Responses:** Guides the language model to generate answers based on retrieved document content.
- **Page-Level Metadata:** Preserves PDF page information in retrieved document chunks to help identify relevant source content.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| LangChain | Document processing and LLM orchestration |
| Groq | Large Language Model inference |
| Hugging Face | Text embedding generation |
| Sentence Transformers | `all-MiniLM-L6-v2` embedding model |
| Chroma Cloud | Cloud-hosted vector database |
| PyPDFLoader | PDF document loading and text extraction |
| RecursiveCharacterTextSplitter | Document text chunking |
| LCEL | Retrieval and generation pipeline |
| python-dotenv | Environment variable management |

## System Architecture

The application follows a Retrieval-Augmented Generation (RAG) architecture, combining semantic document retrieval with large language model inference.

### Document Ingestion Pipeline

```text
PDF Document
     |
     v
PyPDFLoader
     |
     v
Extract PDF Text
     |
     v
Recursive Character Splitter
     |
     v
Text Chunks
     |
     v
Hugging Face Embeddings
     |
     v
Chroma Cloud
(Vector Database)
```

### Question Answering Pipeline

```text
User Question
     |
     v
Query Embedding
     |
     v
Semantic Retrieval
     |
     v
Relevant Document Chunks
     |
     v
Context + User Question
     |
     v
Chat Prompt
     |
     v
Groq LLM
     |
     v
Generated Answer
```

### RAG Workflow

1. **Document Loading:** Loads the PDF and extracts its textual content page by page.
2. **Text Splitting:** Divides the extracted content into smaller chunks using `RecursiveCharacterTextSplitter`.
3. **Embedding Generation:** Converts document chunks into numerical vector representations using Hugging Face embeddings.
4. **Vector Storage:** Stores embeddings and their associated document chunks in Chroma Cloud.
5. **Semantic Retrieval:** Converts the user's query into an embedding and retrieves the five most relevant document chunks.
6. **Prompt Construction:** Combines the retrieved context with the user's question using `ChatPromptTemplate`.
7. **Response Generation:** Passes the constructed prompt to a Groq-hosted language model to generate a context-aware response.

## Project Structure

```text
PDF-Reader-Chatbot/
|
|-- data/
|   |-- sample.pdf
|
|-- app.py
|-- .env
|-- .gitignore
|-- requirements.txt
|-- README.md
```

### File Descriptions

- `app.py` - Main application containing the RAG implementation.
- `data/` - Directory containing the PDF document.
- `.env` - Stores API credentials and configuration variables.
- `.gitignore` - Specifies files and directories excluded from Git tracking.
- `requirements.txt` - Contains the project's Python dependencies.
- `README.md` - Project documentation and setup instructions.

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Sagnik0310/Pdf-chatbot.git
cd Pdf-chatbot
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the virtual environment on Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project's root directory and add the required credentials:

```env
GROQ_API_KEY=your_groq_api_key

CHROMA_API_KEY=your_chroma_api_key
CHROMA_TENANT=your_chroma_tenant
CHROMA_DATABASE=your_chroma_database
```

Required API credentials:

- **Groq API Key:** Available through the [Groq Console](https://console.groq.com/).
- **Chroma Cloud Credentials:** Available through [Chroma Cloud](https://www.trychroma.com/).

**Security Notice:** Never commit your `.env` file or expose API credentials in your source code or public repositories. Ensure that `.env` is included in `.gitignore`.

### 5. Add a PDF Document

Place the PDF document you want to analyze inside the `data/` directory.

```text
data/
|-- sample.pdf
```

The current implementation is configured to process one PDF document at a time.

### 6. Run the Application

Start the chatbot using:

```bash
python app.py
```

Once the application starts, enter your questions directly into the terminal.

To terminate the chatbot, enter:

```text
exit
quit
bye
```

## Example Interaction

The following illustrates the expected terminal interaction:

```text
PDF Reader Chatbot is ready!

You: What is this document about?

Bot: The document discusses ...

You: Explain the main concepts covered in Chapter 2.

Bot: Based on the retrieved document content ...

You: exit

Exiting chatbot...
```

*Note: The responses shown above are illustrative examples.*

## Technical Implementation Details

### 1. Text Chunking

The application uses `RecursiveCharacterTextSplitter` to divide extracted PDF content into manageable text segments.

```python
RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)
```

- **Chunk Size (500):** Defines the maximum target size of each text chunk.
- **Chunk Overlap (100):** Maintains contextual continuity between consecutive chunks.

### 2. Embedding Model

The application uses:

```text
sentence-transformers/all-MiniLM-L6-v2
```

This lightweight sentence-transformer model converts text into dense vector representations, enabling semantic similarity searches.

### 3. Vector Database

Chroma Cloud serves as the vector database for storing document embeddings and performing similarity-based retrieval.

### 4. Language Model

The chatbot uses Groq for language model inference. The model identifier can be configured within the application.

### 5. Retrieval and Generation

The retrieval pipeline identifies the five most relevant document chunks and supplies them as contextual input to the language model.

The model then generates a response based on the retrieved information.

## Current Limitations

- Supports processing one PDF document at a time.
- Uses a terminal-based conversational interface.
- Does not retain conversational memory between questions.
- Rebuilds the dedicated Chroma collection when the application runs.
- Response quality depends on PDF text extraction and retrieval accuracy.
- Page references depend on the metadata provided by the PDF loader.

**Important:** The current indexing implementation clears existing records from its dedicated Chroma collection before inserting new document chunks. Therefore, use a dedicated Chroma Cloud collection for this application to avoid affecting unrelated data.

## Future Enhancements

- [ ] Develop a web-based interface using Streamlit or React.
- [ ] Support multiple PDF uploads and document processing.
- [ ] Implement conversational memory for context-aware follow-up questions.
- [ ] Add source citations and clickable PDF page references.
- [ ] Implement incremental document indexing to reduce unnecessary embedding generation.
- [ ] Introduce document management and deletion functionality.
- [ ] Improve retrieval accuracy through metadata filtering and reranking.
- [ ] Deploy the application as a web-based AI chatbot.

## Learning Outcomes

This project demonstrates the practical implementation of several concepts in modern AI application development:

- Retrieval-Augmented Generation (RAG).
- LangChain document loaders and text splitters.
- Vector embeddings and semantic search.
- Cloud-based vector database integration.
- Large Language Model integration using Groq.
- LangChain Expression Language (LCEL).
- Prompt engineering and context-grounded generation.
- End-to-end document question-answering systems.

## Author

**Sagnik Ghosh**

GitHub: [Sagnik0310](https://github.com/Sagnik0310)

---

If you find this project useful, consider giving the repository a star on GitHub.