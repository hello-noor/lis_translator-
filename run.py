#!/usr/bin/env python3
"""
Setup check and launcher for LIS Translator.
Run: python3 run.py
"""
import sys
import subprocess

def check_deps():
    required = ["mediapipe", "flask", "flask_socketio", "cv2", "numpy"]
    missing = []
    for pkg in required:
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)
    return missing

def check_ollama():
    try:
        import requests
        r = requests.get("http://localhost:11434/api/tags", timeout=2)
        if r.status_code == 200:
            models = r.json().get("models", [])
            if models:
                print(f"  ✅ Ollama: {len(models)} model(s) — {[m['name'] for m in models[:3]]}")
                return True
            else:
                print("  ⚠️  Ollama attivo ma nessun modello. Esegui: ollama pull llama3.2")
        return False
    except:
        print("  ⚠️  Ollama non attivo — traduzione rule-based attiva")
        print("     Per LLM: brew install ollama && ollama run llama3.2")
        return False

if __name__ == "__main__":
    print("\n🤟 LIS Translator — NOOR Srls / Mario Mele")
    print("=" * 50)

    # Check deps
    missing = check_deps()
    if missing:
        print(f"\n❌ Pacchetti mancanti: {missing}")
        print("   Esegui: pip install mediapipe flask flask-socketio opencv-python numpy requests")
        sys.exit(1)
    else:
        print("  ✅ Dipendenze OK")

    # Check Ollama
    check_ollama()

    print("\n  🌐 Server: http://localhost:5050")
    print("  📷 Assicurati che la webcam sia connessa")
    print("  ⌨️  CTRL+C per fermare\n")

    # Launch
    from app import app, socketio
    socketio.run(app, host='0.0.0.0', port=5050, debug=False)
