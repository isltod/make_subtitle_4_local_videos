"""
Cleans an already-generated Korean subtitle file without re-running STT/translation.

- Collapses runaway repeats ("아아아…" x2000 -> "아아아아…")
- Replaces leftover Japanese long-vowel marks ("아ー" -> "아~")
- Caps overlong lines
- Re-translates lines that still contain Japanese kana via Gemini (skip with --no-retranslate)

The original file is kept as "<name>.bak" (created once, never overwritten).

Usage:
    .venv\\Scripts\\python.exe tools\\clean_subtitle.py "G:\\path\\video.ko.srt" [--no-retranslate]
"""
import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.subtitle_parser import SubtitleParser  # noqa: E402
from core.text_cleanup import contains_kana, finalize_korean_text  # noqa: E402


def clean_file(path: Path, retranslate: bool = True) -> None:
    backup = path.with_name(path.name + ".bak")
    if not backup.exists():
        shutil.copy2(path, backup)
        print(f"💾 원본 백업: {backup.name}")

    items = SubtitleParser.load(path)
    changed = 0
    for it in items:
        cleaned = finalize_korean_text(it.text)
        if cleaned != it.text:
            changed += 1
        it.translated_text = cleaned

    residue = [it for it in items if contains_kana(it.translated_text)]
    print(f"✂️ 정리된 항목: {changed}개 / 전체 {len(items)}개, 일본어 잔여: {len(residue)}개")

    if residue and retranslate:
        from core.cleaner_translator import GeminiSubtitleCleaner

        remaining = GeminiSubtitleCleaner().fix_kana_residue(items)
        print(f"🌐 재번역 완료 (남은 일본어 항목: {remaining}개)")

    SubtitleParser.save_srt(items, path, use_translated=True)
    print(f"✅ 저장 완료: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="생성된 한국어 자막 파일 정리")
    parser.add_argument("paths", nargs="+", help=".srt 파일 경로")
    parser.add_argument("--no-retranslate", action="store_true", help="일본어 잔여 항목 재번역 생략")
    args = parser.parse_args()
    for p in args.paths:
        clean_file(Path(p).resolve(), retranslate=not args.no_retranslate)


if __name__ == "__main__":
    main()
