import os
import sys

# Configure UTF-8 for console output on Windows
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from dotenv import load_dotenv

# 1. Load Environment Variables
load_dotenv()

print("=" * 60)
print("🔍 Environment & Hardware Diagnostic Test")
print("=" * 60)

# Check Python
print(f"🐍 Python Executable: {sys.executable}")
print(f"🐍 Python Version: {sys.version.split()[0]}")

# 2. Check GPU
print("-" * 60)
print("🎮 Checking NVIDIA GPU...")
from core.cuda_runtime import find_cublas_dir, list_cuda_devices
devices = list_cuda_devices()
for d in devices:
    print(f"  - GPU [{d.index}]: {d.name} ({d.vram_gb:.2f} GB VRAM, Compute Capability {d.cc_major}.{d.cc_minor})")
if not devices:
    print("ℹ️ CUDA 12용 드라이버가 있는 NVIDIA GPU가 없습니다. CPU로 실행됩니다.")
else:
    print(f"cuBLAS: {find_cublas_dir() or '첫 실행 때 내려받습니다'}")

# 3. Check faster-whisper & ctranslate2
print("-" * 60)
print("🎙️ Checking faster-whisper (STT Engine)...")
try:
    import faster_whisper
    from config import WHISPER_COMPUTE_TYPE, WHISPER_HARDWARE_DESC, WHISPER_MODEL_SIZE
    from core.assets import model_dir
    print(f"✅ faster-whisper Version: {faster_whisper.__version__}")
    print(f"Selected device: {WHISPER_HARDWARE_DESC} ({WHISPER_COMPUTE_TYPE})")
    has_model = (model_dir(WHISPER_MODEL_SIZE) / "model.bin").exists()
    print(f"Model [{WHISPER_MODEL_SIZE}]: {'있음' if has_model else '첫 실행 때 내려받습니다'}")
except Exception as e:
    print(f"❌ faster-whisper check error: {e}")

# 4. Check Gemini API Connection
print("-" * 60)
print("✨ Checking Google Gemini API...")
gemini_key = os.getenv("GEMINI_API_KEY")
if not gemini_key or gemini_key.strip() == "" or "your_gemini_api_key_here" in gemini_key:
    print("⚠️ GEMINI_API_KEY is not set or placeholder in .env")
else:
    masked_key = gemini_key[:6] + "..." + gemini_key[-4:] if len(gemini_key) > 10 else "***"
    print(f"🔑 API Key Found: {masked_key}")
    try:
        from core.cleaner_translator import GeminiSubtitleCleaner
        from core.subtitle_parser import SubtitleItem
        item = SubtitleItem(index=1, start_ms=0, end_ms=1000, text="Hello, nice to meet you.")
        GeminiSubtitleCleaner().process_subtitles([item])
        if item.translated_text and item.translated_text != item.text:
            print(f"✅ Gemini API Test Succeeded: {item.text} -> {item.translated_text}")
        else:
            print("❌ Gemini API Test Failed: 번역 결과가 없습니다.")
    except Exception as e:
        print(f"❌ Gemini API Test Failed: {e}")

print("=" * 60)
