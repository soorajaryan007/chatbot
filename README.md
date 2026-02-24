---
title: VoiceRAG Chatbot
emoji: 🤖
colorFrom: purple
colorTo: cyan
sdk: docker
pinned: false
license: mit
short_description: Voice + RAG + MCP chatbot powered by Groq LLM
---

# 🤖 VoiceRAG Chatbot

A full-featured AI chatbot with:

- 🎙️ **Voice Input & Output** (Web Speech API - browser-native, no extra cost)
- 📚 **RAG** (Retrieval-Augmented Generation) — upload PDFs, TXT, MD, JSON
- 🛠️ **MCP** (Model Context Protocol) — extensible tool registry
- ⚡ **Groq LLM** — ultra-fast inference (LLaMA 3, Mixtral, Gemma)
- 🚀 **FastAPI** backend with async support

## Setup

1. Get a free API key from [console.groq.com](https://console.groq.com)
2. Enter it in the sidebar's **⚙️ Groq API Key** field
3. Start chatting!

## Features

| Feature | Details |
|---------|---------|
| Voice Input | Click 🎙️ or press `Ctrl+M` |
| Voice Output | Toggle "Auto TTS" or click 🔊 on any message |
| RAG Upload | Drag & drop files into the sidebar |
| MCP Tools | `get_time`, `word_count`, `search_docs` |
| Models | LLaMA 3 8B/70B, Mixtral 8x7B, Gemma 2 9B |

## Local Development

```bash
pip install -r requirements.txt
python app.py
# → open http://localhost:7860
```

## Architecture

```
┌─────────────────────────────────────────┐
│  Browser (HTML/CSS/JS)                  │
│  ├─ Web Speech API (STT + TTS)          │
│  ├─ Chat UI with bubbles                │
│  └─ File drag-and-drop                  │
└────────────────┬────────────────────────┘
                 │ HTTP/REST
┌────────────────▼────────────────────────┐
│  FastAPI Backend                        │
│  ├─ /chat  — Groq LLM + RAG + MCP      │
│  ├─ /upload — index docs into FAISS     │
│  ├─ /status — health check             │
│  └─ /clear  — session management       │
└──┬──────────────────────┬──────────────┘
   │                      │
   ▼                      ▼
Groq API            FAISS + SentenceTransformers
(LLM inference)     (RAG vector search)
# chatbot
