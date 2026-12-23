"""
Native Windows file/folder dialog, run as a separate process: `python -m webapp.picker files|folder`.

A web page never learns the full path of a chosen file, but the server runs on the same PC, so it
can open the dialog itself. Prints the chosen paths as JSON.
"""
import json
import sys
import tkinter
from tkinter import filedialog

from config import SUPPORTED_AUDIO_EXTS, SUPPORTED_SUBTITLE_EXTS, SUPPORTED_VIDEO_EXTS


def main(kind: str) -> None:
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.shcore.SetProcessDpiAwareness(1)  # otherwise the dialog is blurry on scaled displays
    root = tkinter.Tk()
    root.withdraw()
    root.attributes("-topmost", True)  # the browser is in front; without this the dialog opens behind it
    if kind == "folder":
        chosen = filedialog.askdirectory(parent=root, title="영상이 있는 폴더 선택", mustexist=True)
        paths = [chosen] if chosen else []
    else:
        media = sorted(SUPPORTED_VIDEO_EXTS | SUPPORTED_AUDIO_EXTS)
        subs = sorted(SUPPORTED_SUBTITLE_EXTS)
        paths = list(
            filedialog.askopenfilenames(
                parent=root,
                title="자막을 만들 영상 선택",
                filetypes=[("영상·음성", media), ("자막", subs), ("모든 파일", "*")],
            )
        )
    sys.stdout.buffer.write(json.dumps(paths).encode("ascii"))


if __name__ == "__main__":
    main(sys.argv[1])
