# RAG Tutorial

A hands-on introduction to **Retrieval-Augmented Generation (RAG)** using LangChain, OpenAI and Chroma. Each notebook builds the full pipeline step by step: load the documents, split them into chunks, embed the chunks, store them in a vector database, retrieve the relevant chunks and pass them to an LLM as context.

## Notebooks

| Notebook | What it covers |
|---|---|
| [1.0_RAG_with_own_text.ipynb](1.0_RAG_with_own_text.ipynb) | RAG over a block of plain text pasted into the notebook (an article about AI) |
| [2.0_RAG_with_pdf.ipynb](2.0_RAG_with_pdf.ipynb) | RAG over a PDF: text is pulled out with `PyPDFLoader`, using a sample resume |

## The pipeline

1. **Load the documents:** wrap raw text in a LangChain `Document`, or load a PDF with `PyPDFLoader`.
2. **Split:** break the text into overlapping chunks with `RecursiveCharacterTextSplitter`.
3. **Embed:** turn each chunk into a vector with `OpenAIEmbeddings`.
4. **Store:** put the vectors in an in-memory `Chroma` vector store.
5. **Retrieve:** find the top-k most similar chunks with `similarity_search`.
6. **Generate:** pass the retrieved chunks to `ChatOpenAI` as context for the answer.

## Tech stack

- [LangChain](https://python.langchain.com/) (`langchain-core`, `langchain-community`, `langchain-openai`)
- [OpenAI](https://platform.openai.com/) for embeddings and the chat model
- [Chroma](https://www.trychroma.com/) as the vector store
- `pypdf` to read PDFs
- `python-dotenv` to load environment variables

## Setup

Requires Python 3.12 or later.

```bash
git clone https://github.com/ishaansamel10/RAG-Tutorial.git
cd RAG-Tutorial

# with uv (recommended)
uv sync

# or with pip
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Add your OpenAI API key:

```bash
cp .env.example .env
# then edit .env and set OPENAI_API_KEY="sk-..."
```

Open the notebooks in Jupyter or VS Code and run the cells in order.

## Try it with your own data

- **Text:** replace the `my_text` string in notebook 1.0.
- **PDF:** set `pdf_path` in notebook 2.0 to your own file.
- **Tuning:** try different values for `chunk_size`, `chunk_overlap` and `k` and see how the retrieved chunks change.
