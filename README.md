# 🤟 LIS Translator
**Lingua dei Segni Italiana → Traduzione Vocale in Tempo Reale**

NOOR Srls / Mario Mele — mariomele.com

---

## Come Funziona

```
Webcam → MediaPipe → Classificatore LIS → LLM (Ollama) → Testo/Voce
            ↓                                  ↑
        Face Mesh → Rilevamento Emozione ──────┘
```

### Pipeline in dettaglio

1. **Hand Tracking** — MediaPipe traccia 21 punti su ciascuna mano (42 totali) in tempo reale
2. **Face Tracking** — 468 landmark facciali per rilevare espressioni/emozioni
3. **Classificatore LIS** — regole geometriche sugli angoli e distanze dei landmark → segno LIS
4. **LLM Interpretation** — Ollama (llama3.2) riceve segni + emozione e produce una frase naturale italiana
5. **Voice Output** — Web Speech API per sintesi vocale in italiano

---

## Setup

### 1. Installa le dipendenze Python

```bash
cd lis_translator
pip install mediapipe flask flask-socketio opencv-python numpy requests
```

### 2. (Opzionale) Installa Ollama per LLM locale

```bash
# macOS
brew install ollama
ollama pull llama3.2

# Linux
curl -fsSL https://ollama.ai/install.sh | sh
ollama pull llama3.2
```

> Senza Ollama funziona comunque con una traduzione rule-based semplificata.

### 3. Avvia il server

```bash
python3 run.py
```

### 4. Apri il browser

```
http://localhost:5050
```

---

## Segni LIS Supportati (25)

| LIS | Italiano | English |
|-----|----------|---------|
| CIAO | Ciao | Hello |
| GRAZIE | Grazie | Thank you |
| IO | Io | I/Me |
| TU | Tu | You |
| AMORE | Amore | Love |
| AIUTO | Aiuto | Help |
| BENE | Bene | Good |
| MALE | Male | Bad |
| CASA | Casa | Home |
| VITA | Vita | Life |
| SCUOLA | Scuola | School |
| OGGI | Oggi | Today |
| … | … | … |

---

## Come Usare

1. **Punta la webcam verso di te** — buona illuminazione, sfondo neutro
2. **Mostra un segno LIS** e tienilo fermo per ~1 secondo → viene acquisito
3. **Costruisci una sequenza** di segni → la frase si assembla
4. **Premi "Traduci ora"** o aspetta che l'LLM la elabori automaticamente
5. **Premi "Parla"** per la sintesi vocale

---

## Architettura Tecnica

```
lis_translator/
├── app.py              # Flask + SocketIO + MediaPipe + classificatore
├── run.py              # Launcher con check dipendenze
├── templates/
│   └── index.html      # UI dark cinematic (WebSocket real-time)
└── README.md
```

### Componenti chiave in app.py

- `classify_gesture()` — classificatore rule-based su geometria landmark
- `detect_emotion()` — analisi curvatura bocca, apertura occhi, posizione sopracciglia
- `translate_with_llm()` — prompt engineering per Ollama con contesto emotivo
- `process_frame()` — pipeline frame-by-frame con overlay visivi
- WebSocket `/state_update` — stream dati real-time verso il browser

---

## Roadmap / Miglioramenti Futuri

- [ ] Dataset LIS completo + modello ML (invece di rule-based)
- [ ] Riconoscimento alfabeto manuale (dattilologia)
- [ ] Supporto frasi complesse con grammatica LIS (topic-comment)
- [ ] Export video con sottotitoli
- [ ] App mobile con TFLite

---

## Note

Questo progetto è pensato come **prototipo educativo e dimostrativo**.
La classificazione rule-based copre ~25 segni. Per un sistema production-grade
serve un dataset LIS annotato e un modello ML addestrato (LSTM / Transformer su sequenze di landmark).

**Mario Mele** — [mariomele.com](https://mariomele.com) | [@mariomele.ai](https://instagram.com/mariomele.ai)  
**NOOR Srls** — [noor.studio](https://noor.studio)
