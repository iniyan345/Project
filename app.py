import os
import json, re, tempfile, subprocess, io, asyncio, base64, time
from datetime import datetime
from collections import Counter
from flask import Flask, request, jsonify, render_template, send_file
from flask_cors import CORS

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['ABSL_MIN_LOG_LEVEL'] = '3'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

import warnings
warnings.filterwarnings('ignore')
import logging
logging.getLogger('tensorflow').setLevel(logging.ERROR)
logging.getLogger('absl').setLevel(logging.ERROR)

try:
    from flask_socketio import SocketIO, emit
    SOCKETIO_OK = True
except ImportError:
    SOCKETIO_OK = False

from groq import Groq

try:
    import edge_tts
    EDGE_TTS_OK = True
except ImportError:
    EDGE_TTS_OK = False

try:
    from deepface import DeepFace
    import numpy as np, cv2
    DEEPFACE_OK = True
except ImportError:
    DEEPFACE_OK = False

try:
    from youtube_transcript_api import YouTubeTranscriptApi
    YT_OK = True
except ImportError:
    YT_OK = False

try:
    import fitz
    PYMUPDF_OK = True
except ImportError:
    PYMUPDF_OK = False

try:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.lib import colors
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, HRFlowable
    from reportlab.lib.enums import TA_CENTER
    REPORTLAB_OK = True
except ImportError:
    REPORTLAB_OK = False

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 200 * 1024 * 1024
CORS(app)

if SOCKETIO_OK:
    socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')

UPLOAD_FOLDER = tempfile.mkdtemp()
ANALYTICS_FILE = os.path.join(os.path.dirname(__file__), "institution_analytics.json")
client = Groq(api_key=os.environ.get("GROQ_API_KEY", ""))
GROQ_MODEL = "llama-3.3-70b-versatile"

EDGE_VOICES = {
    'ta': 'ta-IN-ValluvarNeural', 'ta-f': 'ta-IN-PallaviNeural',
    'hi': 'hi-IN-MadhurNeural', 'hi-f': 'hi-IN-SwaraNeural',
    'te': 'te-IN-MohanNeural', 'ml': 'ml-IN-MidhunNeural',
    'kn': 'kn-IN-GaganNeural', 'bn': 'bn-IN-BashkarNeural',
    'mr': 'mr-IN-ManoharNeural', 'gu': 'gu-IN-NiranjanNeural',
    'en': 'en-IN-PrabhatNeural'
}

EMOTION_MAP = {
    'happy':   {'score': 95, 'label': 'Engaged & Happy',      'color': '#10b981'},
    'neutral': {'score': 65, 'label': 'Neutral / Listening',  'color': '#6366f1'},
    'surprise':{'score': 80, 'label': 'Curious / Surprised',  'color': '#f59e0b'},
    'sad':     {'score': 25, 'label': 'Disengaged',           'color': '#ef4444'},
    'angry':   {'score': 15, 'label': 'Frustrated',           'color': '#dc2626'},
    'fear':    {'score': 30, 'label': 'Anxious / Stressed',   'color': '#f97316'},
    'disgust': {'score': 20, 'label': 'Confused / Bored',     'color': '#8b5cf6'}
}

# ── Core helpers ──
def call_groq(prompt, max_tokens=4000):
    r = client.chat.completions.create(
        model=GROQ_MODEL, max_tokens=max_tokens,
        messages=[{"role": "user", "content": prompt}]
    )
    return r.choices[0].message.content.strip()

def clean_json(text):
    text = re.sub(r'```(?:json)?\n?', '', text)
    text = re.sub(r'\n?```', '', text).strip()
    s, e = text.find('{'), text.rfind('}')
    if s != -1 and e != -1: text = text[s:e+1]
    def fix(m): return m.group(0).replace('\n','\\n').replace('\r','\\r').replace('\t','\\t')
    return re.sub(r'"(?:[^"\\]|\\.)*"', fix, text, flags=re.DOTALL)

def load_analytics():
    if os.path.exists(ANALYTICS_FILE):
        try:
            with open(ANALYTICS_FILE) as f: return json.load(f)
        except: pass
    return {"sessions": []}

def save_analytics(s):
    a = load_analytics()
    s['timestamp'] = datetime.now().isoformat()
    a['sessions'].append(s)
    a['sessions'] = a['sessions'][-1000:]
    with open(ANALYTICS_FILE, 'w') as f: json.dump(a, f, indent=2)

def analyze_transcript(transcript):
    """Keyword and difficulty analysis — not shown as fake engagement for video."""
    words = re.findall(r'\b[a-zA-Z]{4,}\b', transcript.lower())
    STOP = {'this','that','with','from','have','will','been','they','their','what','when',
            'where','which','while','would','could','should','about','more','also','into',
            'then','than','some','just','only','very','well','here','there','these','those',
            'such','each','both','does','said','after','before','being','were','over','under'}
    kw = [w for w in words if w not in STOP]
    top = [[w, c] for w, c in Counter(kw).most_common(10)]
    wc = len(transcript.split())
    sents = [s.strip() for s in transcript.split('.') if s.strip()]
    avg = wc / max(len(sents), 1)
    diff = "Hard" if avg > 20 else "Medium" if avg > 12 else "Easy"
    dsc = 85 if diff == "Hard" else 55 if diff == "Medium" else 25
    return {
        "word_count": wc,
        "read_time_mins": max(1, round(wc / 150)),
        "sentence_count": len(sents),
        "top_keywords": top,
        "difficulty": diff,
        "difficulty_score": dsc,
        "avg_sentence_len": round(avg, 1)
    }

def process_with_groq(transcript, difficulty="medium"):
    transcript = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', transcript)[:8000]
    di = {
        "easy": "Generate EASY questions suitable for beginners.",
        "medium": "Generate MEDIUM difficulty questions.",
        "hard": "Generate challenging HARD questions."
    }.get(difficulty, "Generate MEDIUM questions.")
    prompt = f"""You are an expert educational AI. Return ONLY valid JSON.
TRANSCRIPT: {transcript}
{di}
Return ONLY this JSON structure:
{{"summary_english":"3-4 paragraph summary","vocabulary":[{{"word":"w","meaning":"m","explanation":"e","example_sentence":"s"}}],"mcqs":[{{"question":"q","options":["A) a","B) b","C) c","D) d"],"correct":"A","explanation":"e"}}],"key_concepts":["c1","c2","c3","c4","c5"],"study_tips":["t1","t2","t3"]}}
RULES: vocabulary=8 items, mcqs=10 items, correct=single letter A/B/C/D only, no newlines inside strings, return ONLY JSON"""
    raw = call_groq(prompt, max_tokens=4000)
    try: return json.loads(clean_json(raw))
    except: return json.loads(re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f]', '', clean_json(raw)))

def translate_summary(eng, lang):
    LANGS = {
        'english':'English','tamil':'Tamil','hindi':'Hindi','malayalam':'Malayalam',
        'telugu':'Telugu','kannada':'Kannada','bengali':'Bengali','marathi':'Marathi'
    }
    if lang == 'english': return eng
    return call_groq(f"Translate to {LANGS.get(lang,'English')}. Return ONLY translated text:\n\n{eng}", max_tokens=2000)

async def gen_audio(text, lang, path):
    v = EDGE_VOICES.get(lang, 'en-IN-PrabhatNeural')
    await edge_tts.Communicate(text, v).save(path)

def gen_mindmap(transcript):
    ctx = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', transcript)[:5000]
    prompt = f"""Extract mind map from transcript. Return ONLY JSON:
{{"center":"Main topic (2-4 words)","branches":[{{"label":"Branch (2-3 words)","leaves":["Leaf 1","Leaf 2"]}}]}}
RULES: 5 branches, 2 leaves each, ONLY JSON
TRANSCRIPT: {ctx}"""
    data = json.loads(clean_json(call_groq(prompt, max_tokens=800)))
    branches = data['branches'][:5]
    for b in branches:
        b['label'] = str(b.get('label', 'Topic'))[:50]
        b['leaves'] = [str(l)[:40] for l in (b.get('leaves') or [])][:2]
        while len(b['leaves']) < 2: b['leaves'].append('')
    return {'center': str(data['center'])[:50], 'branches': branches}

def gen_pdf(data):
    if not REPORTLAB_OK: return None
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4,
        rightMargin=0.75*inch, leftMargin=0.75*inch,
        topMargin=0.75*inch, bottomMargin=0.75*inch)
    styles = getSampleStyleSheet()
    TEAL   = colors.HexColor('#0d9488')
    DARK   = colors.HexColor('#0f172a')
    MUTED  = colors.HexColor('#64748b')
    GOLD   = colors.HexColor('#d97706')
    def ts(n, **kw): return ParagraphStyle(n, parent=styles['Normal'], **kw)
    t_s = ts('T', fontSize=22, textColor=TEAL, spaceAfter=4, alignment=TA_CENTER)
    s_s = ts('S', fontSize=10, textColor=MUTED, spaceAfter=16, alignment=TA_CENTER)
    h_s = ts('H', fontSize=14, textColor=TEAL, spaceBefore=16, spaceAfter=6)
    b_s = ts('B', fontSize=10, textColor=DARK, leading=16, spaceAfter=8)
    w_s = ts('W', fontSize=11, textColor=GOLD,  leading=14, spaceBefore=8)
    m_s = ts('M', fontSize=10, textColor=DARK, leading=14)
    q_s = ts('Q', fontSize=10, textColor=DARK, leading=14, spaceBefore=10, fontName='Helvetica-Bold')
    o_s = ts('O', fontSize=10, textColor=DARK, leading=13, leftIndent=12)
    a_s = ts('A', fontSize=9,  textColor=colors.HexColor('#059669'), leading=13, leftIndent=12)
    story = [
        Paragraph("EduSense AI — Extreme Edition", t_s),
        Paragraph("Smart Lecture Notes", s_s),
        HRFlowable(width="100%", thickness=1, color=TEAL, spaceAfter=16),
        Paragraph("Summary", h_s),
        HRFlowable(width="100%", thickness=0.5, color=colors.HexColor('#e2e8f0'), spaceAfter=8)
    ]
    for p in data.get('summary_english', '').split('\n'):
        if p.strip(): story.append(Paragraph(p.strip(), b_s))
    story += [Spacer(1,12), Paragraph("Vocabulary", h_s),
              HRFlowable(width="100%", thickness=0.5, color=colors.HexColor('#e2e8f0'), spaceAfter=8)]
    for i, v in enumerate(data.get('vocabulary', []), 1):
        story += [Paragraph(f"{i}. {v.get('word','').upper()}", w_s),
                  Paragraph(f"<b>Meaning:</b> {v.get('meaning','')}", m_s),
                  Paragraph(f"<b>Explanation:</b> {v.get('explanation','')}", m_s),
                  Paragraph(f"<i>Example: {v.get('example_sentence','')}</i>", m_s)]
    story += [Spacer(1,12), Paragraph("MCQ Quiz", h_s),
              HRFlowable(width="100%", thickness=0.5, color=colors.HexColor('#e2e8f0'), spaceAfter=8)]
    for i, q in enumerate(data.get('mcqs', []), 1):
        story.append(Paragraph(f"Q{i}. {q.get('question','')}", q_s))
        for o in q.get('options', []): story.append(Paragraph(o, o_s))
        story.append(Paragraph(f"✓ {q.get('correct','')} | {q.get('explanation','')}", a_s))
    story += [Spacer(1,20),
              HRFlowable(width="100%", thickness=1, color=TEAL),
              Paragraph("Generated by EduSense AI Extreme Edition", s_s)]
    doc.build(story)
    buf.seek(0)
    return buf

# ── Emotion WebSocket (Study Session only — not for uploaded videos) ──
if SOCKETIO_OK and DEEPFACE_OK:
    @socketio.on('frame')
    def handle_frame(data):
        try:
            header, encoded = data['frame'].split(",", 1)
            img_b = base64.b64decode(encoded)
            nparr = np.frombuffer(img_b, np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            if frame is None:
                emit('emotion_result', {'error': 'Could not decode image'}); return
            res = DeepFace.analyze(frame, actions=['emotion'], enforce_detection=False, silent=True)
            if not res:
                emit('emotion_result', {'error': 'No face detected'}); return
            r = res[0]; emotion = r['dominant_emotion']
            info = EMOTION_MAP.get(emotion, {'score': 50, 'label': 'Analysing', 'color': '#888'})
            emit('emotion_result', {
                'emotion': emotion,
                'emotion_label': info['label'],
                'emotion_color': info['color'],
                'attention_score': info['score'],
                'all_scores': {k: round(v, 1) for k, v in r['emotion'].items()},
                'alert': info['score'] < 35,
                'alert_msg': '⚠️ Student appears disengaged!' if info['score'] < 35 else '',
                'timestamp': time.time()
            })
        except Exception as ex:
            print(f"Emotion Error: {ex}")
            emit('emotion_result', {'error': str(ex), 'attention_score': 0})

# ── Transcript helpers ──
def get_yt(video_id):
    if not YT_OK: raise Exception("youtube-transcript-api not installed.")
    try:
        ytt = YouTubeTranscriptApi()
        fetched = ytt.fetch(video_id)
        return " ".join(c["text"] for c in fetched.to_raw_data())
    except Exception as e:
        err = str(e)
        if any(x in err for x in ["NameResolution", "getaddrinfo", "Max retries"]):
            raise Exception("YouTube is blocked on this network. Use the Paste Transcript tab instead.")
        raise Exception(f"YouTube error: {err}")

def transcribe_yt(url):
    for pat in [r'(?:v=|\/)([0-9A-Za-z_-]{11})', r'youtu\.be\/([0-9A-Za-z_-]{11})']:
        m = re.search(pat, url)
        if m: return get_yt(m.group(1))
    raise Exception("Could not extract YouTube video ID.")

def extract_audio_fast(vp):
    """Extract audio compressed to mp3 for fast Groq Whisper upload."""
    ap = vp + "_audio.mp3"
    # Compress hard: mono, 16kHz, max 10 min, very fast encoding
    r = subprocess.run([
        'ffmpeg', '-i', vp,
        '-vn',                     # no video
        '-acodec', 'libmp3lame',   # mp3 = much smaller than wav
        '-ar', '16000',            # 16kHz (whisper optimal)
        '-ac', '1',                # mono
        '-b:a', '32k',             # low bitrate = small file
        '-t', '600',               # max 10 min
        ap, '-y'
    ], capture_output=True, text=True, timeout=120)
    if r.returncode != 0:
        # Fallback to wav if mp3 encoder not available
        ap = vp + "_audio.wav"
        r2 = subprocess.run([
            'ffmpeg', '-i', vp, '-vn',
            '-acodec', 'pcm_s16le', '-ar', '16000', '-ac', '1', '-t', '600',
            ap, '-y'
        ], capture_output=True, text=True, timeout=120)
        if r2.returncode != 0:
            raise Exception(f"FFmpeg error: {r2.stderr[-500:]}")
    return ap

def transcribe_groq_whisper(audio_path):
    """
    FAST transcription via Groq's Whisper API.
    Groq runs Whisper at ~200x realtime — a 10-min lecture transcribes in ~3 seconds.
    Falls back to local Whisper if Groq fails.
    """
    try:
        with open(audio_path, 'rb') as f:
            transcription = client.audio.transcriptions.create(
                model="whisper-large-v3-turbo",  # Groq's fastest Whisper
                file=f,
                response_format="text"
            )
        return transcription if isinstance(transcription, str) else transcription.text
    except Exception as groq_err:
        print(f"Groq Whisper failed ({groq_err}), falling back to local Whisper…")
        try:
            import whisper
            model = whisper.load_model("base")
            result = model.transcribe(audio_path)
            return result["text"]
        except ImportError:
            raise Exception(f"Groq Whisper API failed: {groq_err}. Install openai-whisper for local fallback.")

# ── ROUTES ──
@app.route('/')
def index(): return render_template('index.html')

@app.route('/hod')
def hod_page(): return render_template('hod_dashboard.html')

@app.route('/api/process-video', methods=['POST'])
def process_video():
    """Handle video/audio file upload or YouTube URL. No fake engagement metric."""
    try:
        transcript = None
        source_type = 'file'

        if 'youtube_url' in request.form and request.form['youtube_url']:
            source_type = 'youtube'
            transcript = transcribe_yt(request.form['youtube_url'].strip())
        elif 'video' in request.files:
            f = request.files['video']
            if not f.filename: return jsonify({'error': 'No file selected'}), 400
            fp = os.path.join(UPLOAD_FOLDER, f.filename)
            f.save(fp)
            # Fast path: extract compressed audio → Groq Whisper (~3s for 10-min lecture)
            ap = extract_audio_fast(fp)
            transcript = transcribe_groq_whisper(ap)
            for p in [fp, ap]:
                try: os.remove(p)
                except: pass
        else:
            return jsonify({'error': 'No video or URL provided'}), 400

        if not transcript or len(transcript.strip()) < 20:
            return jsonify({'error': 'Could not extract transcript. The audio may be silent or inaudible.'}), 400

        result = process_with_groq(transcript)
        result['transcript'] = transcript
        result['analytics'] = analyze_transcript(transcript)
        result['source_type'] = source_type
        return jsonify({'success': True, 'data': result})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/process-transcript', methods=['POST'])
def process_transcript():
    try:
        data = request.json
        transcript = data.get('transcript', '').strip()
        difficulty = data.get('difficulty', 'medium')
        if not transcript or len(transcript) < 20:
            return jsonify({'error': 'Transcript too short (minimum 20 characters)'}), 400
        result = process_with_groq(transcript, difficulty)
        result['transcript'] = transcript
        result['analytics'] = analyze_transcript(transcript)
        result['source_type'] = 'transcript'
        return jsonify({'success': True, 'data': result})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/translate', methods=['POST'])
def translate():
    try:
        data = request.json
        return jsonify({'success': True, 'translated': translate_summary(
            data.get('summary_english', ''), data.get('language', 'english')
        )})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/generate-audio', methods=['POST'])
def generate_audio():
    try:
        if not EDGE_TTS_OK: return jsonify({'error': 'edge-tts not installed'}), 500
        data = request.json
        summary = data.get('summary', '')
        language = data.get('language', 'en')
        if not summary: return jsonify({'error': 'No summary provided'}), 400
        out = os.path.join(UPLOAD_FOLDER, f"audio_{os.urandom(6).hex()}.mp3")
        asyncio.run(gen_audio(summary, language, out))
        return send_file(out, mimetype='audio/mpeg', as_attachment=True,
                         download_name=f'summary_{language}.mp3')
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/ask', methods=['POST'])
def ask():
    try:
        data = request.json
        question = data.get('question', '').strip()
        transcript = data.get('transcript', '').strip()
        mode = data.get('mode', 'tutor')
        if not question: return jsonify({'error': 'No question provided'}), 400
        if mode == 'socratic':
            prompt = f"""You are a Socratic tutor. Guide the student to discover the answer themselves through thoughtful questions.
TRANSCRIPT: {transcript[:6000]}
STUDENT QUESTION: {question}
Respond with 2-3 probing questions that guide toward understanding. Be warm and encouraging. Do NOT reveal the answer directly."""
        else:
            prompt = f"""You are an expert AI tutor. Use ONLY the lecture transcript to answer.
TRANSCRIPT: {transcript[:6000]}
QUESTION: {question}
Answer clearly in 2-4 sentences. Be friendly and encouraging."""
        return jsonify({'success': True, 'answer': call_groq(prompt, max_tokens=512), 'mode': mode})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/regenerate-mcq', methods=['POST'])
def regenerate_mcq():
    try:
        data = request.json
        transcript = data.get('transcript', '')
        score_pct = data.get('score_pct', 50)
        diff = "easy" if score_pct < 40 else "hard" if score_pct > 75 else "medium"
        result = process_with_groq(transcript, diff)
        return jsonify({'success': True, 'mcqs': result.get('mcqs', []), 'difficulty': diff})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/export-pdf', methods=['POST'])
def export_pdf():
    try:
        buffer = gen_pdf(request.json)
        if buffer is None: return jsonify({'error': 'reportlab not installed'}), 500
        return send_file(buffer, mimetype='application/pdf',
                         as_attachment=True, download_name='edusense_notes.pdf')
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/predict-exam', methods=['POST'])
def predict_exam():
    try:
        syllabus_text = ""; transcript = ""
        if 'syllabus_pdf' in request.files:
            if not PYMUPDF_OK: return jsonify({'error': 'PyMuPDF not installed.'}), 500
            doc = fitz.open(stream=request.files['syllabus_pdf'].read(), filetype="pdf")
            for page in doc: syllabus_text += page.get_text()
            transcript = request.form.get('transcript', '')
        else:
            body = request.get_json(silent=True) or {}
            syllabus_text = body.get('syllabus_text', '')
            transcript = body.get('transcript', '')
        if len(syllabus_text.strip()) < 20:
            return jsonify({'error': 'Syllabus too short'}), 400
        prompt = f"""You are an expert professor predicting exam questions.
SYLLABUS: {syllabus_text[:5000]}
LECTURE: {transcript[:2000]}
Return ONLY JSON:
{{"predicted_questions":[{{"question":"Full question","topic":"Topic","unit":"Unit","probability":"High","probability_score":88,"question_type":"16-mark","reason":"Why likely","answer_hint":"Key points","bloom_level":"Understand"}}],"hot_topics":["T1","T2","T3","T4","T5"],"cold_topics":["U1","U2"],"study_priority":"Which unit first","exam_pattern_prediction":"Pattern description","time_allocation":"How to split study time"}}
RULES: predicted_questions=12 items, ONLY JSON"""
        raw = call_groq(prompt, max_tokens=4000)
        result = json.loads(clean_json(raw))
        return jsonify({'success': True, 'prediction': result})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/learning-path', methods=['POST'])
def learning_path():
    try:
        data = request.json
        transcript = data.get('transcript', '')
        wrong_topics = data.get('wrong_topics', {})
        score_history = data.get('score_history', [])
        student_name = data.get('student_name', 'Student')
        prompt = f"""You are a personalised AI learning coach.
STUDENT: {student_name}
TRANSCRIPT: {transcript[:2000]}
WRONG TOPICS: {json.dumps(wrong_topics)}
SCORE HISTORY: {json.dumps(score_history[-5:])}
Create a 7-day personalised study roadmap. Return ONLY JSON:
{{"student_level":"Beginner","learning_style_recommendation":"Visual","overall_weakness":"Main gap","strengths":["S1","S2"],"daily_plan":[{{"day":1,"title":"Title","theme":"Theme","focus_topic":"Topic","tasks":["T1","T2","T3","T4"],"estimated_time":"45 mins","technique":"Pomodoro","resources":["R1","R2"],"self_test":"Quick question","goal":"What to achieve"}}],"motivational_message":"Encouraging message","success_metrics":["Metric"]}}
RULES: daily_plan=7 items, tasks=4 per day, ONLY JSON"""
        raw = call_groq(prompt, max_tokens=3500)
        result = json.loads(clean_json(raw))
        return jsonify({'success': True, 'learning_path': result})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/detect-ai-content', methods=['POST'])
def detect_ai_content():
    try:
        data = request.json
        student_text = data.get('text', '').strip()
        if len(student_text) < 50: return jsonify({'error': 'Text too short (min 50 chars)'}), 400
        prompt = f"""Analyse if this text was written by AI or a human.
TEXT: {student_text[:3000]}
Return ONLY JSON:
{{"verdict":"AI-Generated","ai_probability":78,"human_probability":22,"confidence":"High","perplexity_score":"Low (AI-like)","burstiness_score":"Low (AI-like)","indicators":[{{"indicator":"Observation","type":"AI","severity":"High","explanation":"Why this signals AI"}}],"sentence_analysis":[{{"sentence_preview":"First 10 words","ai_score":85,"flag":"Reason"}}],"recommendation":"Action for teacher","detailed_reason":"Full analysis paragraph","improvement_suggestion":"How to make more authentic"}}
RULES: indicators=6 items, ONLY JSON"""
        raw = call_groq(prompt, max_tokens=2500)
        result = json.loads(clean_json(raw))
        return jsonify({'success': True, 'detection': result})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/concept-gap', methods=['POST'])
def concept_gap():
    try:
        data = request.json
        transcript = data.get('transcript', '')
        student_notes = data.get('student_notes', '').strip()
        if not student_notes: return jsonify({'error': 'No student notes provided'}), 400
        prompt = f"""Identify what the student missed or misunderstood.
LECTURE: {transcript[:4000]}
STUDENT NOTES: {student_notes[:2000]}
Return ONLY JSON:
{{"overall_comprehension":72,"grade":"B","mastered_concepts":["C1","C2"],"missed_concepts":[{{"concept":"Name","importance":"High","what_student_said":"Brief summary","correct_explanation":"Correct version","suggested_resource":"Resource name"}}],"misconceptions":[{{"misconception":"Wrong idea","correction":"Correct version"}}],"feedback":"Constructive paragraph feedback","next_steps":["Action 1","Action 2","Action 3"]}}
RULES: ONLY JSON"""
        raw = call_groq(prompt, max_tokens=2500)
        result = json.loads(clean_json(raw))
        return jsonify({'success': True, 'gap_analysis': result})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/socratic-hint', methods=['POST'])
def socratic_hint():
    try:
        data = request.json
        transcript = data.get('transcript', '')
        topic = data.get('topic', '')
        level = data.get('level', 1)
        prompt = f"""You are a Socratic tutor for topic: "{topic}".
TRANSCRIPT CONTEXT: {transcript[:3000]}
This is hint level {level} of 3.
Level 1: Ask a broad guiding question to get them thinking.
Level 2: Ask a more specific question pointing toward the answer.
Level 3: Gently reveal the key insight with an encouraging tone.
Respond warmly in 2-3 sentences only."""
        return jsonify({'success': True, 'hint': call_groq(prompt, max_tokens=200)})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/cognitive-load', methods=['POST'])
def cognitive_load():
    try:
        data = request.json
        response_times = data.get('response_times', [])
        accuracy_per_question = data.get('accuracy', [])
        hesitation_count = data.get('hesitations', 0)
        avg_time = sum(response_times) / max(len(response_times), 1)
        accuracy = sum(accuracy_per_question) / max(len(accuracy_per_question), 1) * 100
        load_score = min(100, int((avg_time / 30 * 40) + ((100 - accuracy) * 0.4) + (hesitation_count * 5)))
        load_level = "Low" if load_score < 35 else "Moderate" if load_score < 65 else "High" if load_score < 85 else "Overload"
        recs = {
            "Low": ["Great focus! You're in the zone.", "Consider tackling harder material next."],
            "Moderate": ["Take a 5-minute break to refresh.", "Review the concepts you found tricky."],
            "High": ["You need a break now.", "Summarise what you've learned before continuing."],
            "Overload": ["Stop immediately. Rest for at least 15 minutes.", "Your brain needs recovery time before more studying."]
        }
        return jsonify({
            'success': True,
            'load_score': load_score,
            'load_level': load_level,
            'avg_response_time': round(avg_time, 1),
            'accuracy': round(accuracy, 1),
            'recommendations': recs[load_level]
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/institutional-health', methods=['GET'])
def institutional_health():
    try:
        analytics = load_analytics()
        sessions = analytics.get('sessions', [])
        if not sessions:
            return jsonify({'success': True, 'health_score': 0, 'grade': 'N/A', 'message': 'No data'})
        recent = sessions[-50:]
        avg_score  = sum(s.get('quiz_score', 0) for s in recent) / len(recent)
        avg_eng    = sum(s.get('engagement_score', 0) for s in recent) / len(recent)
        avg_att    = sum(s.get('attention_avg', 0) for s in recent) / len(recent)
        week_ago   = (datetime.now().timestamp() - 7 * 86400)
        recent_active = [s for s in recent if s.get('timestamp','') > datetime.fromtimestamp(week_ago).isoformat()]
        activity_score   = min(100, len(recent_active) * 10)
        langs            = set(s.get('language_used','english') for s in recent)
        diversity_score  = min(100, len(langs) * 20)
        health = int(avg_score*0.35 + avg_eng*0.25 + avg_att*0.2 + activity_score*0.1 + diversity_score*0.1)
        grade  = 'A+' if health>=90 else 'A' if health>=80 else 'B' if health>=70 else 'C' if health>=60 else 'D' if health>=50 else 'F'
        insights = []
        if avg_score < 50: insights.append("Quiz scores are critically low — review teaching methodology")
        if avg_eng   < 40: insights.append("Engagement is poor — try shorter, more interactive lectures")
        if avg_att   < 40: insights.append("Student attention is low — consider more visual content")
        if len(recent_active) < 3: insights.append("Low activity this week — encourage more student usage")
        if not insights: insights.append("Institution is performing well — keep it up!")
        return jsonify({
            'success': True, 'health_score': health, 'grade': grade,
            'components': {
                'quiz_performance': round(avg_score,1), 'engagement': round(avg_eng,1),
                'attention': round(avg_att,1), 'weekly_activity': activity_score,
                'language_diversity': diversity_score
            },
            'insights': insights, 'total_sessions': len(sessions), 'active_this_week': len(recent_active)
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/live-summarize', methods=['POST'])
def live_summarize():
    try:
        data = request.json
        chunk   = data.get('chunk', '').strip()
        context = data.get('context', '')
        if len(chunk) < 30: return jsonify({'error': 'Chunk too short (min 30 words)'}), 400
        prompt = f"""You are a real-time lecture assistant. Given a new chunk of lecture content:
Previous context: {context[-500:] if context else 'None'}
New chunk: {chunk}
Return ONLY JSON:
{{"chunk_summary":"One sentence summary","key_term":"Most important term","key_definition":"Brief definition","check_question":"One comprehension question?"}}"""
        raw = call_groq(prompt, max_tokens=300)
        result = json.loads(clean_json(raw))
        return jsonify({'success': True, 'result': result})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/vocab-battle', methods=['POST'])
def vocab_battle():
    try:
        data = request.json
        words = data.get('words', [])
        if not words: return jsonify({'error': 'No words provided'}), 400
        words_str = ', '.join([w.get('word','') for w in words[:8]])
        prompt = f"""Create a fast-paced vocabulary battle quiz for: {words_str}
Return ONLY JSON:
{{"rounds":[{{"word":"Word","question":"Fill in the blank: The ___ was essential...","options":["A) correct meaning","B) wrong1","C) wrong2","D) wrong3"],"correct":"A","time_limit":15,"points":100}}]}}
RULES: 8 rounds, options start with A) B) C) D), correct=single letter only, ONLY JSON"""
        raw = call_groq(prompt, max_tokens=1500)
        result = json.loads(clean_json(raw))
        return jsonify({'success': True, 'battle': result})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/save-session', methods=['POST'])
def save_session():
    try:
        data = request.json
        save_analytics({
            'department':      data.get('department', 'AI & DS'),
            'student_name':    data.get('student_name', 'Anonymous'),
            'topic':           data.get('topic', ''),
            'difficulty':      data.get('difficulty', 'Medium'),
            'quiz_score':      data.get('quiz_score', 0),
            'engagement_score':data.get('engagement_score', 0),
            'word_count':      data.get('word_count', 0),
            'attention_avg':   data.get('attention_avg', 0),
            'language_used':   data.get('language_used', 'english'),
            'cognitive_load':  data.get('cognitive_load', 0)
        })
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/hod-dashboard', methods=['GET'])
def hod_dashboard():
    try:
        analytics = load_analytics()
        sessions = analytics.get('sessions', [])
        if not sessions:
            return jsonify({'success': True, 'data': {}, 'message': 'No sessions yet'})
        total     = len(sessions)
        avg_score = sum(s.get('quiz_score',0) for s in sessions) / total
        avg_eng   = sum(s.get('engagement_score',0) for s in sessions) / total
        avg_att   = sum(s.get('attention_avg',0) for s in sessions) / total
        avg_cog   = sum(s.get('cognitive_load',0) for s in sessions) / total
        diff_dist = {'Easy':0,'Medium':0,'Hard':0}
        lang_dist = {}; dept_dist = {}
        for s in sessions:
            d = s.get('difficulty','Medium'); diff_dist[d] = diff_dist.get(d,0) + 1
            l = s.get('language_used','english'); lang_dist[l] = lang_dist.get(l,0) + 1
            dep = s.get('department','Unknown'); dept_dist[dep] = dept_dist.get(dep,0) + 1
        low = [s for s in sessions if s.get('quiz_score',100) < 50]
        wt = {}
        for s in low:
            t = s.get('topic','Unknown')[:30]; wt[t] = wt.get(t,0) + 1
        top_weak = sorted(wt.items(), key=lambda x: -x[1])[:5]
        trend = [{'date': s['timestamp'][:10], 'score': s.get('quiz_score',0)} for s in sessions[-10:]]
        return jsonify({'success': True, 'data': {
            'total_sessions': total,
            'avg_quiz_score': round(avg_score,1),
            'avg_engagement': round(avg_eng,1),
            'avg_attention':  round(avg_att,1),
            'avg_cognitive_load': round(avg_cog,1),
            'difficulty_distribution': diff_dist,
            'language_distribution':   lang_dist,
            'department_distribution': dept_dist,
            'weak_topics':     top_weak,
            'score_trend':     trend,
            'recent_sessions': sessions[-15:][::-1]
        }})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    if SOCKETIO_OK:
        socketio.run(app, host='0.0.0.0', port=port, debug=True, allow_unsafe_werkzeug=True)
    else:
        app.run(host='0.0.0.0', port=port, debug=True)