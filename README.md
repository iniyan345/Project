# 🧠 Edusense AI — Full Stack Setup Guide

## What this app does
- Upload a video file OR paste a YouTube URL OR paste transcript text
- Auto-transcribes audio using Whisper AI (local, offline)
- Summarizes the transcript using Claude AI
- Translates the summary into Tamil, Hindi, Malayalam, Telugu, Kannada
- Extracts difficult vocabulary with meanings & explanations
- Generates 10 MCQ questions with options, correct answers & explanations
- Scoreboard with performance rating

---

## Prerequisites

### 1. Python 3.9+
### 2. FFmpeg (for video audio extraction)

**Ubuntu/Debian:**
```bash
sudo apt install ffmpeg
```
**macOS:**
```bash
brew install ffmpeg
```
**Windows:** Download from https://ffmpeg.org/download.html and add to PATH

---

## Setup

### Step 1 — Clone or copy the project folder

### Step 2 — Create virtual environment
```bash
cd edusense
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
```

### Step 3 — Install dependencies
```bash
pip install flask flask-cors anthropic youtube-transcript-api openai-whisper
```

> Note: `openai-whisper` installs the Whisper model locally (~150MB for "base" model)

### Step 4 — Set your Anthropic API key
```bash
# Linux/Mac
export ANTHROPIC_API_KEY="sk-ant-..."

# Windows
set ANTHROPIC_API_KEY=sk-ant-...
```

Get your API key from: https://console.anthropic.com/

### Step 5 — Run the app
```bash
python app.py
```

Then open: http://127.0.0.1:5000

---

## Features

### 📹 Video Upload
- Supports MP4, MOV, WebM, AVI, MP3, WAV
- Max 100MB
- FFmpeg extracts audio → Whisper transcribes it

### ▶️ YouTube URL
- Auto-fetches transcript using `youtube-transcript-api`
- Works best with videos that have English captions

### 📝 Paste Transcript
- Fastest option — paste any text directly
- Great for lecture notes, PDFs you've copied, etc.

### 🌏 Multi-language Summary
- English, Tamil, Hindi, Malayalam, Telugu, Kannada
- Translations cached — switching languages is instant after first load

### 📚 Vocabulary Builder
- 8-10 difficult words extracted from the transcript
- Click any word card to expand meaning + example sentence

### 🎯 MCQ Quiz
- 10 questions generated from the actual content
- Instant feedback on each answer
- Full explanation shown after each answer
- Scoreboard at the end with performance rating

---

## Troubleshooting

**Whisper slow?**  
First run downloads the model. Subsequent runs are fast. Use GPU with `CUDA` for speed.

**YouTube URL not working?**  
Some videos don't have transcripts. Try "Paste Transcript" tab instead.

**API Key error?**  
Ensure `ANTHROPIC_API_KEY` is set in your terminal session before running `python app.py`.

**FFmpeg not found?**  
Install FFmpeg and make sure it's in your system PATH.

---

## Project Structure
```
edusense/
├── app.py              ← Flask backend
├── requirements.txt    ← Python dependencies
├── README.md           ← This file
└── templates/
    └── index.html      ← Frontend (all-in-one)
```
# new
