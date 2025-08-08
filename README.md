# LocalVoice - A Real-Time, Voice-Enabled Hotel Booking Assistant

This project is a fully local, voice-first conversational AI agent that can answer questions about a fictional hotel and perform mock bookings. The entire pipeline, from speech-to-text to language model inference to text-to-speech, runs on a local machine without relying on paid cloud APIs.

## Key Features

* **Conversational Q&A:** Answers questions about hotel amenities, policies, and services using a Retrieval-Augmented Generation (RAG) pipeline.
* **Tool-Using Agent:** Can use tools to perform actions like checking room availability or fetching prices for specific dates.
* **Voice-First Interface:** Primary interaction is through spoken commands and synthesized voice responses.
* **100% Local:** All models (LLM, Embeddings, STT) run locally on the user's machine.
* **Low-Latency Focus:** The system is designed to be responsive, with latency measured and reported for each interaction.

## Tech Stack

* **Language:** Python - version 3.10
* **AI/ML Framework:** LangChain
* **LLM (Large Language Model):** Mistral-7B (Quantized GGUF) via `llama-cpp-python`
* **Vector Database:** ChromaDB
* **Embeddings:** `all-MiniLM-L6-v2` (Sentence Transformers)
* **Speech-to-Text (STT):** OpenAI's Whisper (via `SpeechRecognition` library)
* **Text-to-Speech (TTS):** `pyttsx3` (offline TTS engine)
* **Real-time Audio:** `PyAudio`

