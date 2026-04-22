"""
LIS (Lingua dei Segni Italiana) → Voice Translator
Real-time hand + face tracking via MediaPipe → LLM interpretation → ElevenLabs TTS
Author: Mario Mele / NOOR Srls — mariomele.com
"""

import cv2
import mediapipe as mp
import numpy as np
import base64
import time
import threading
import requests
import math
import os
from flask import Flask, render_template, Response
from flask_socketio import SocketIO, emit

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

app = Flask(__name__)
app.config['SECRET_KEY'] = 'lis-translator-secret'
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')

# ElevenLabs
ELEVENLABS_API_KEY  = os.getenv("ELEVENLABS_API_KEY", "sk_63a250835b16876f4fb1ff2d6f27fa26e312c16b81023ae1")
ELEVENLABS_VOICE_ID = os.getenv("ELEVENLABS_VOICE_ID", "21m00Tcm4TlvDq8ikWAM")
ELEVENLABS_MODEL    = "eleven_multilingual_v2"

# MediaPipe
mp_hands   = mp.solutions.hands
mp_face    = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils

hands_detector = mp_hands.Hands(
    static_image_mode=False, max_num_hands=2,
    min_detection_confidence=0.7, min_tracking_confidence=0.6
)
face_detector = mp_face.FaceMesh(
    static_image_mode=False, max_num_faces=1, refine_landmarks=True,
    min_detection_confidence=0.7, min_tracking_confidence=0.6
)

# LIS Dictionary (50 segni)
LIS_SIGNS = {
    "CIAO":        ("CIAO",        "Ciao",          "Hello"),
    "BUONGIORNO":  ("BUONGIORNO",  "Buongiorno",    "Good morning"),
    "BUONASERA":   ("BUONASERA",   "Buonasera",     "Good evening"),
    "ARRIVEDERCI": ("ARRIVEDERCI", "Arrivederci",   "Goodbye"),
    "GRAZIE":      ("GRAZIE",      "Grazie",        "Thank you"),
    "PREGO":       ("PREGO",       "Prego",         "You're welcome"),
    "SCUSA":       ("SCUSA",       "Scusa",         "Sorry"),
    "PERMESSO":    ("PERMESSO",    "Permesso",      "Excuse me"),
    "IO":          ("IO",          "Io",            "I/Me"),
    "TU":          ("TU",          "Tu",            "You"),
    "LUI":         ("LUI",         "Lui",           "He"),
    "LEI":         ("LEI",         "Lei",           "She"),
    "NOI":         ("NOI",         "Noi",           "We"),
    "LORO":        ("LORO",        "Loro",          "They"),
    "FAMIGLIA":    ("FAMIGLIA",    "Famiglia",      "Family"),
    "MAMMA":       ("MAMMA",       "Mamma",         "Mom"),
    "PAPA":        ("PAPA",        "Papa",          "Dad"),
    "BAMBINO":     ("BAMBINO",     "Bambino",       "Child"),
    "AMICO":       ("AMICO",       "Amico",         "Friend"),
    "SI":          ("SI",          "Si",            "Yes"),
    "NO":          ("NO",          "No",            "No"),
    "FORSE":       ("FORSE",       "Forse",         "Maybe"),
    "NON_SO":      ("NON SO",      "Non so",        "I don't know"),
    "BENE":        ("BENE",        "Bene",          "Good/Fine"),
    "MALE":        ("MALE",        "Male",          "Bad"),
    "FELICE":      ("FELICE",      "Felice",        "Happy"),
    "TRISTE":      ("TRISTE",      "Triste",        "Sad"),
    "STANCO":      ("STANCO",      "Stanco",        "Tired"),
    "AMORE":       ("AMORE",       "Amore",         "Love"),
    "PAURA":       ("PAURA",       "Paura",         "Fear"),
    "AIUTO":       ("AIUTO",       "Aiuto",         "Help"),
    "ACQUA":       ("ACQUA",       "Acqua",         "Water"),
    "MANGIARE":    ("MANGIARE",    "Mangiare",      "Eat"),
    "BERE":        ("BERE",        "Bere",          "Drink"),
    "DORMIRE":     ("DORMIRE",     "Dormire",       "Sleep"),
    "BAGNO":       ("BAGNO",       "Bagno",         "Bathroom"),
    "MEDICINA":    ("MEDICINA",    "Medicina",      "Medicine"),
    "CASA":        ("CASA",        "Casa",          "Home"),
    "SCUOLA":      ("SCUOLA",      "Scuola",        "School"),
    "OSPEDALE":    ("OSPEDALE",    "Ospedale",      "Hospital"),
    "LAVORO":      ("LAVORO",      "Lavoro",        "Work"),
    "VENIRE":      ("VENIRE",      "Venire",        "Come"),
    "ANDARE":      ("ANDARE",      "Andare",        "Go"),
    "CAPIRE":      ("CAPIRE",      "Capire",        "Understand"),
    "PARLARE":     ("PARLARE",     "Parlare",       "Talk/Speak"),
    "ASPETTARE":   ("ASPETTARE",   "Aspettare",     "Wait"),
    "NOME":        ("NOME",        "Nome",          "Name"),
    "OGGI":        ("OGGI",        "Oggi",          "Today"),
    "TEMPO":       ("TEMPO",       "Tempo",         "Time/Weather"),
    "VITA":        ("VITA",        "Vita",          "Life"),
}

state = {
    "running": False, "hand_tracking": True, "emotion_detection": True,
    "llm_enabled": True, "voice_enabled": True,
    "current_sign": None, "sign_confidence": 0.0,
    "current_sentence": [], "translated_sentence": "",
    "emotion": "Neutral", "emotion_scores": {},
    "fps": 0, "frame_count": 0, "last_sign_time": 0,
    "sign_hold_start": 0, "sign_hold_required": 0.8,
    "last_llm_call": 0, "llm_busy": False,
    "ollama_available": False, "elevenlabs_ok": False,
    "modified_words": [],
}

EMOTIONS = ["Happy","Sad","Neutral","Angry","Questioning","Skeptical","Surprised"]
EMOTION_COLORS = {
    "Happy":"#4CAF50","Sad":"#2196F3","Neutral":"#9E9E9E",
    "Angry":"#F44336","Questioning":"#FF9800","Skeptical":"#9C27B0","Surprised":"#00BCD4",
}

def dist(a,b):
    return math.sqrt((a.x-b.x)**2+(a.y-b.y)**2+(a.z-b.z)**2)

def finger_extended(lm,tip,pip):
    return lm[tip].y < lm[pip].y

def all_fingers(lm):
    return [
        lm[4].x < lm[3].x if lm[9].x < lm[0].x else lm[4].x > lm[3].x,
        finger_extended(lm,8,6), finger_extended(lm,12,10),
        finger_extended(lm,16,14), finger_extended(lm,20,18),
    ]

def classify_gesture(hand_landmarks, handedness):
    lm = hand_landmarks.landmark
    fingers = all_fingers(lm)
    thumb,idx,mid,ring,pinky = fingers
    ref = dist(lm[0],lm[9])+1e-6
    thumb_idx_n = dist(lm[4],lm[8])/ref
    idx_mid_n   = dist(lm[8],lm[12])/ref
    hand_y = lm[0].y
    tip_y  = lm[8].y

    if all(fingers) and thumb:
        if hand_y > 0.6: return "GRAZIE", 0.75
        return "CIAO", 0.85
    if idx and not mid and not ring and not pinky and not thumb:
        if tip_y < lm[5].y-0.12: return "OGGI", 0.70
        return "IO", 0.78
    if idx and not mid and not ring and not pinky and thumb:
        return "TU", 0.74
    if idx and mid and not ring and not pinky:
        if idx_mid_n > 0.32: return "SI", 0.80
        if hand_y > 0.50: return "VITA", 0.70
        return "BENE", 0.72
    if idx and mid and not ring and not pinky and idx_mid_n < 0.28:
        return "NO", 0.76
    if thumb and not idx and not mid and not ring and not pinky:
        return "AMORE", 0.70
    if not any(fingers): return "AIUTO", 0.68
    if not thumb and not idx and not mid and not ring and not pinky:
        return "LAVORO", 0.66
    if thumb_idx_n < 0.18:
        if hand_y < 0.45: return "CASA", 0.73
        return "CAPIRE", 0.68
    if idx and mid and ring and not pinky and not thumb:
        return "SCUOLA", 0.68
    if idx and mid and ring and pinky and not thumb:
        if hand_y > 0.60: return "ACQUA", 0.70
        return "NOI", 0.68
    if all(fingers) and hand_y > 0.70: return "BUONGIORNO", 0.70
    if pinky and not idx and not mid and not ring and not thumb:
        return "BAMBINO", 0.65
    if pinky and thumb and not idx and not mid and not ring:
        return "AMICO", 0.70
    if idx and pinky and not mid and not ring and not thumb:
        return "LORO", 0.68
    if idx and pinky and thumb and not mid and not ring:
        return "FAMIGLIA", 0.67
    if not idx and mid and ring and pinky and not thumb:
        return "ASPETTARE", 0.65
    if not idx and not mid and not ring and not pinky and thumb:
        if hand_y < 0.45: return "MANGIARE", 0.70
        return "BERE", 0.68
    if not idx and not mid and ring and pinky and not thumb:
        return "DORMIRE", 0.65
    if idx and mid and not ring and pinky and not thumb:
        return "PARLARE", 0.66
    if thumb and not idx and mid and not ring and not pinky:
        return "NOME", 0.65
    if idx and mid and ring and pinky and thumb and hand_y < 0.35:
        return "ARRIVEDERCI", 0.72
    if idx and not mid and ring and not pinky and not thumb:
        return "FELICE", 0.65
    if not idx and mid and not ring and not pinky and not thumb:
        return "TRISTE", 0.64
    if not idx and not mid and ring and not pinky and not thumb:
        return "STANCO", 0.63
    if idx and not mid and not ring and pinky and thumb:
        return "PAURA", 0.65
    if not idx and mid and ring and not pinky and thumb:
        return "FORSE", 0.64
    if thumb and not idx and not mid and not ring and pinky:
        return "BUONASERA", 0.66
    if idx and mid and ring and pinky and not thumb and hand_y > 0.55:
        return "BAGNO", 0.65
    if thumb and not idx and not mid and ring and not pinky:
        return "MEDICINA", 0.64
    if thumb and idx and mid and not ring and not pinky:
        return "OSPEDALE", 0.65
    if idx and mid and not ring and not pinky and hand_y < 0.35 and idx_mid_n > 0.35:
        return "VENIRE", 0.67
    if idx and mid and not ring and not pinky and hand_y > 0.55 and idx_mid_n > 0.35:
        return "ANDARE", 0.67
    if thumb and idx and not mid and ring and not pinky:
        return "LUI", 0.64
    if thumb and not idx and mid and ring and not pinky:
        return "LEI", 0.64
    if thumb and idx and not mid and not ring and pinky:
        return "PAPA", 0.65
    if thumb and not idx and mid and not ring and pinky:
        return "MAMMA", 0.65
    if thumb and idx and mid and ring and not pinky:
        return "SCUSA", 0.66
    if thumb_idx_n < 0.12 and mid and ring and pinky:
        return "PERMESSO", 0.67
    if idx and mid and ring and pinky and not thumb and hand_y < 0.40:
        return "NON_SO", 0.64
    if idx and not mid and not ring and not pinky and thumb and hand_y > 0.55:
        return "TEMPO", 0.65
    return None, 0.0

def detect_emotion(face_landmarks):
    lm = face_landmarks.landmark
    scores = {e:0.0 for e in EMOTIONS}
    try:
        top_lip=lm[13]; bot_lip=lm[14]
        left_c=lm[61];  right_c=lm[291]
        mouth_h = abs(top_lip.y-bot_lip.y)
        mouth_w = abs(left_c.x-right_c.x)
        smile_r = mouth_w/(mouth_h+1e-6)
        eye_h   = (abs(lm[159].y-lm[145].y)+abs(lm[386].y-lm[374].y))/2
        brow    = ((lm[159].y-lm[105].y)+(lm[386].y-lm[334].y))/2
        c_rise  = ((left_c.y+right_c.y)/2)-top_lip.y
        if smile_r > 4.0: scores["Happy"] += 0.6
        if c_rise < -0.005: scores["Happy"] += 0.3
        if c_rise > 0.005: scores["Sad"] += 0.5
        if eye_h > 0.03: scores["Surprised"] += 0.4
        if brow > 0.04: scores["Surprised"] += 0.3
        if mouth_h > 0.04: scores["Surprised"] += 0.3
        if brow < 0.02: scores["Angry"] += 0.4
        if mouth_h < 0.01 and smile_r < 3: scores["Angry"] += 0.3
        ba = abs((lm[159].y-lm[105].y)-(lm[386].y-lm[334].y))
        if ba > 0.015: scores["Questioning"] += 0.5
        ea = abs(abs(lm[159].y-lm[145].y)-abs(lm[386].y-lm[374].y))
        if ea > 0.008 and smile_r > 3: scores["Skeptical"] += 0.5
        tot = sum(scores.values())
        if tot > 0:
            for k in scores: scores[k] /= tot
        else:
            scores["Neutral"] = 1.0
        if max(scores.values()) < 0.35: scores["Neutral"] = max(scores["Neutral"],0.5)
        tot2 = sum(scores.values())
        for k in scores: scores[k] = round(scores[k]/tot2,3)
        return max(scores,key=scores.get), scores
    except:
        return "Neutral", {e:0.0 for e in EMOTIONS}

def check_elevenlabs():
    try:
        r = requests.get("https://api.elevenlabs.io/v1/user",
            headers={"xi-api-key": ELEVENLABS_API_KEY}, timeout=5)
        state["elevenlabs_ok"] = r.status_code == 200
        print("  ✅ ElevenLabs: connesso" if state["elevenlabs_ok"]
              else f"  ⚠️  ElevenLabs: errore {r.status_code}")
    except Exception as e:
        print(f"  ⚠️  ElevenLabs: {e}")
        state["elevenlabs_ok"] = False

def text_to_speech_elevenlabs(text):
    if not text or not ELEVENLABS_API_KEY or not state["elevenlabs_ok"]:
        return None
    try:
        r = requests.post(
            f"https://api.elevenlabs.io/v1/text-to-speech/{ELEVENLABS_VOICE_ID}",
            headers={"xi-api-key": ELEVENLABS_API_KEY,
                     "Content-Type": "application/json", "Accept": "audio/mpeg"},
            json={"text": text, "model_id": ELEVENLABS_MODEL,
                  "voice_settings": {"stability":0.5,"similarity_boost":0.75,
                                     "style":0.3,"use_speaker_boost":True}},
            timeout=15,
        )
        if r.status_code == 200:
            return base64.b64encode(r.content).decode("utf-8")
        print(f"ElevenLabs error: {r.status_code}")
        return None
    except Exception as e:
        print(f"ElevenLabs exception: {e}")
        return None

def check_ollama():
    try:
        r = requests.get("http://localhost:11434/api/tags", timeout=2)
        if r.status_code == 200:
            models = r.json().get("models", [])
            state["ollama_available"] = len(models) > 0
            return len(models) > 0
    except:
        pass
    state["ollama_available"] = False
    return False

def translate_with_llm(signs, emotion):
    signs_str = " + ".join(signs)
    prompt = f"""Sei un interprete professionale di LIS (Lingua dei Segni Italiana).
Segni: {signs_str}
Emozione: {emotion}
Traduci in una frase italiana naturale. Max 15 parole. Solo la frase, nient'altro."""
    try:
        r = requests.post("http://localhost:11434/api/generate",
            json={"model":"llama3.2","prompt":prompt,"stream":False,
                  "options":{"temperature":0.3,"max_tokens":80}}, timeout=10)
        if r.status_code == 200:
            text = r.json().get("response","").strip()
            orig = set(w.lower() for w in signs_str.replace("+","").split())
            mod  = [i for i,w in enumerate(text.split())
                    if w.lower().strip(".,!?") not in orig and len(w)>2]
            return text, mod
    except:
        pass
    return rule_based_translation(signs, emotion)

def rule_based_translation(signs, emotion):
    words = [LIS_SIGNS[s][1] if s in LIS_SIGNS else s.capitalize() for s in signs]
    text  = " ".join(words)
    if emotion=="Questioning": text+="?"
    elif emotion=="Happy": text+="!"
    elif emotion=="Angry": text=text.upper()
    return text, []

def async_translate():
    state["llm_busy"] = True
    state["last_llm_call"] = time.time()
    signs = state["current_sentence"][-6:]
    if state["ollama_available"]:
        text, modified = translate_with_llm(signs, state["emotion"])
    else:
        text, modified = rule_based_translation(signs, state["emotion"])
    state["translated_sentence"] = text
    state["modified_words"] = modified
    state["llm_busy"] = False
    audio_b64 = None
    if state["voice_enabled"] and text:
        audio_b64 = text_to_speech_elevenlabs(text)
    socketio.emit("translation_update", {
        "sentence": text, "modified_words": modified,
        "signs": signs, "emotion": state["emotion"], "audio_b64": audio_b64,
    })

def process_frame(frame):
    rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
    h,w=frame.shape[:2]
    output=frame.copy()
    detected_sign=None; confidence=0.0
    emotion="Neutral"
    emotion_scores={e:0.0 for e in EMOTIONS}
    emotion_scores["Neutral"]=1.0

    if state["emotion_detection"]:
        fr=face_detector.process(rgb)
        if fr.multi_face_landmarks:
            for fl in fr.multi_face_landmarks:
                mp_drawing.draw_landmarks(output,fl,mp_face.FACEMESH_CONTOURS,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=mp.solutions.drawing_styles.get_default_face_mesh_contours_style())
                emotion,emotion_scores=detect_emotion(fl)

    if state["hand_tracking"]:
        hr=hands_detector.process(rgb)
        if hr.multi_hand_landmarks:
            for hl,hd in zip(hr.multi_hand_landmarks,hr.multi_handedness):
                mp_drawing.draw_landmarks(output,hl,mp_hands.HAND_CONNECTIONS,
                    mp_drawing.DrawingSpec(color=(255,255,255),thickness=2,circle_radius=3),
                    mp_drawing.DrawingSpec(color=(200,200,200),thickness=2))
                s,c=classify_gesture(hl,hd.classification[0].label)
                if c>confidence: detected_sign=s; confidence=c

    now=time.time()
    if detected_sign:
        if state["current_sign"]!=detected_sign:
            state["current_sign"]=detected_sign
            state["sign_hold_start"]=now
            state["sign_confidence"]=confidence
        else:
            held=now-state["sign_hold_start"]
            state["sign_confidence"]=confidence
            if held>=state["sign_hold_required"]:
                if (not state["current_sentence"] or
                        state["current_sentence"][-1]!=detected_sign or
                        now-state["last_sign_time"]>2.0):
                    state["current_sentence"].append(detected_sign)
                    state["last_sign_time"]=now
                    state["sign_hold_start"]=now
                    if state["llm_enabled"] and not state["llm_busy"] and now-state["last_llm_call"]>1.5:
                        threading.Thread(target=async_translate,daemon=True).start()
    else:
        state["current_sign"]=None; state["sign_confidence"]=0.0

    if detected_sign and confidence>0.5:
        info=LIS_SIGNS.get(detected_sign,(detected_sign,detected_sign,detected_sign))
        held_pct=min(1.0,(now-state["sign_hold_start"])/state["sign_hold_required"])
        cv2.rectangle(output,(w//2-120,15),(w//2+120,55),(0,0,0),-1)
        cv2.putText(output,info[0],(w//2-100,45),cv2.FONT_HERSHEY_DUPLEX,1.1,(255,255,255),2)
        bw=int(240*held_pct)
        cv2.rectangle(output,(w//2-120,58),(w//2-120+bw,64),(100,220,100),-1)
    if emotion and emotion!="Neutral":
        cv2.rectangle(output,(w-160,15),(w-10,45),(0,0,0),-1)
        cv2.putText(output,emotion,(w-155,38),cv2.FONT_HERSHEY_SIMPLEX,0.7,(200,200,100),2)
    state["frame_count"]+=1
    cv2.putText(output,f"FPS:{state['fps']}",(10,h-15),cv2.FONT_HERSHEY_SIMPLEX,0.5,(150,150,150),1)
    return output,detected_sign,confidence,emotion,emotion_scores

camera=None; camera_lock=threading.Lock()
fps_counter={"frames":0,"last":time.time()}

def gen_frames():
    global camera
    with camera_lock:
        if camera is None:
            camera=cv2.VideoCapture(0)
            camera.set(cv2.CAP_PROP_FRAME_WIDTH,1280)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT,720)
            camera.set(cv2.CAP_PROP_FPS,30)
    while state["running"]:
        with camera_lock:
            success,frame=camera.read()
        if not success: time.sleep(0.05); continue
        frame=cv2.flip(frame,1)
        fps_counter["frames"]+=1
        now=time.time()
        if now-fps_counter["last"]>=1.0:
            state["fps"]=fps_counter["frames"]
            fps_counter["frames"]=0; fps_counter["last"]=now
        processed,sign,confidence,emotion,emotion_scores=process_frame(frame)
        state["emotion"]=emotion; state["emotion_scores"]=emotion_scores
        _,buffer=cv2.imencode('.jpg',processed,[cv2.IMWRITE_JPEG_QUALITY,80])
        frame_bytes=buffer.tobytes()
        socketio.emit("state_update",{
            "sign":sign,"confidence":round(confidence,2),
            "emotion":emotion,"emotion_scores":emotion_scores,
            "sentence":state["current_sentence"][-8:],
            "translated":state["translated_sentence"],
            "modified_words":state["modified_words"],
            "fps":state["fps"],"llm_busy":state["llm_busy"],
            "ollama":state["ollama_available"],"elevenlabs":state["elevenlabs_ok"],
        })
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n'+frame_bytes+b'\r\n')
    with camera_lock:
        if camera: camera.release(); camera=None

@app.route('/')
def index(): return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    state["running"]=True
    return Response(gen_frames(),mimetype='multipart/x-mixed-replace; boundary=frame')

@socketio.on('connect')
def on_connect():
    check_ollama()
    emit("init",{
        "signs":list(LIS_SIGNS.keys()),
        "signs_data":{k:{"lis":v[0],"it":v[1],"en":v[2]} for k,v in LIS_SIGNS.items()},
        "emotions":EMOTIONS,"emotion_colors":EMOTION_COLORS,
        "ollama":state["ollama_available"],"elevenlabs":state["elevenlabs_ok"],
    })

@socketio.on('toggle')
def on_toggle(data):
    key=data.get("key")
    if key in state: state[key]=not state[key]; emit("toggle_ack",{"key":key,"value":state[key]})

@socketio.on('clear_sentence')
def on_clear():
    state["current_sentence"]=[]; state["translated_sentence"]=""; state["modified_words"]=[]
    emit("sentence_cleared",{})

@socketio.on('force_translate')
def on_force_translate():
    if state["current_sentence"]: threading.Thread(target=async_translate,daemon=True).start()

if __name__=='__main__':
    print("\n🤟 LIS Translator — NOOR Srls / Mario Mele")
    print("="*50)
    check_ollama()
    check_elevenlabs()
    print(f"  📖 Segni LIS: {len(LIS_SIGNS)}")
    print(f"  🌐 http://localhost:5050\n")
    socketio.run(app,host='0.0.0.0',port=5050,debug=False)

@app.route('/tts', methods=['POST'])
def tts_endpoint():
    """REST endpoint per TTS on-demand dal browser."""
    from flask import request, jsonify
    data = request.get_json()
    text = data.get("text","").strip()
    if not text:
        return jsonify({"audio_b64": None})
    audio_b64 = text_to_speech_elevenlabs(text)
    return jsonify({"audio_b64": audio_b64})
