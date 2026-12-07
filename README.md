# RAG Business Intelligence Chatbot

## Project Overview

A retrieval-augmented generation (RAG) chatbot prototype designed to answer questions from business documents using semantic search and large language models.

This project explores how artificial intelligence can support business knowledge management and evidence-based decision-making.

## Business Problem

Organisations often store valuable information across multiple reports, policies and PDF documents. Searching these documents manually can be time-consuming.

This project investigates how AI-assisted document retrieval can make business information more accessible.

## Technical Architecture

1. Extract text from PDF documents using pypdf.
2. Divide documents into 500-character chunks with a 50-character overlap.
3. Generate text embeddings using all-MiniLM-L6-v2.
4. Store embeddings in a custom NumPy vector store.
5. Calculate cosine similarity between the question and document embeddings.
6. Retrieve the five most relevant text chunks by default.
7. Generate an answer using OpenAI GPT-4o-mini or local Ollama Llama 3 8B.
8. Prompt the model to include source citations.

## Technologies

- Python
- NumPy
- LangChain text splitting
- Hugging Face Sentence Transformers
- pypdf
- OpenAI API
- Ollama
- Streamlit interface

## Mathematical Foundation

The retrieval system uses cosine similarity to measure the relevance of document embeddings to a user's question.

Documents with higher similarity scores are ranked ahead of less relevant documents.

This demonstrates the application of vector mathematics to natural language processing and information retrieval.

## Business Applications

- Annual report analysis
- Financial document research
- Internal knowledge management
- Policy document retrieval
- Business decision support

## Limitations

- AI-generated answers may contain inaccuracies.
- Retrieval quality depends on document quality.
- Scanned PDFs may require additional processing.
- Source citations require validation.
- Performance has not yet been formally benchmarked.
- The NumPy vector store may have scalability limitations.

## Responsible AI

The system is intended to support human decision-making rather than replace professional judgement.

Testing should use public or non-confidential documents. Sensitive information should not be submitted to external AI services without appropriate safeguards.

## Future Improvements

- Evaluate retrieval accuracy using a structured test dataset.
- Compare different embedding models.
- Improve embedding model caching.
- Correct sample document loading.
- Measure response time and citation accuracy.
- Explore FAISS and ChromaDB for larger document collections.

## Project Status

Learning prototype under development and evaluation.

## Author

Fatima Hassan

BA (Hons) Business with Finance student,
Abertay University.

Interests: Business Analytics, Artificial Intelligence,
Statistical Modelling and Responsible AI.
