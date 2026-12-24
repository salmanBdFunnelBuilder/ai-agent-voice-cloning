#!/usr/bin/env python3
"""Voice agent that answers in a cloned voice (English and Bangla), running on Apple Silicon.

  speak "text"        say text in the cloned voice
  transcribe FILE     speech to text with Whisper
  reply FILE          answer a recorded question
  chat                live conversation through the microphone
"""
import argparse, re, subprocess, sys, tempfile, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WHISPER = "mlx-community/whisper-large-v3-turbo"
TTS = "k2-fsa/OmniVoice"
PERSONA = (
    "You are a friendly voice assistant. Your reply is read aloud, so use one to three short "
    "sentences of plain text with no markdown, lists or emoji, and spell numbers as words. "
    "Reply in the language of the user's last message: English, or Bangla in Bangla script. "
    "If asked, say you are an AI speaking in a cloned voice."
)
_tts, _prompts = None, {}


def lang_of(text):
    return "bn" if re.search(r"[\u0980-\u09FF]", text) else "en"


def transcribe(path, lang=None):
    import mlx_whisper
    opts = dict(path_or_hf_repo=WHISPER, condition_on_previous_text=False)
    r = mlx_whisper.transcribe(str(path), language=lang, **opts)
    # Whisper often mistakes Bangla for Hindi; this agent only handles English and Bangla.
    if lang is None and r["language"] not in ("en", "bn"):
        r = mlx_whisper.transcribe(str(path), language="bn", **opts)
    return r["text"].strip(), r["language"]


def speak(text, out=None, play=True, steps=32):
    global _tts
    import soundfile as sf, torch
    if _tts is None:
        from omnivoice import OmniVoice
        dev = "mps" if torch.backends.mps.is_available() else "cpu"
        _tts = OmniVoice.from_pretrained(
            TTS, device_map=dev, dtype=torch.float16 if dev == "mps" else torch.float32)
    lang = lang_of(text)
    if lang not in _prompts:
        _prompts[lang] = _tts.create_voice_clone_prompt(
            ref_audio=str(ROOT / f"voice/ref_{lang}.wav"),
            ref_text=(ROOT / f"voice/ref_{lang}.txt").read_text(encoding="utf-8"))
    audio = _tts.generate(text=text, voice_clone_prompt=_prompts[lang], num_step=steps)[0]
    out = Path(out) if out else ROOT / "output" / time.strftime("%Y%m%d-%H%M%S.wav")
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(out, audio, 24000)
    if play:
        subprocess.run(["afplay", str(out)])
    return out


def think(history):
    """Get the reply from Claude through the signed-in Claude Code CLI, with tools off."""
    convo = "\n".join(f"{who}: {said}" for who, said in history[-12:])
    r = subprocess.run(
        ["claude", "-p", "--model", "haiku", "--tools", "", "--system-prompt", PERSONA],
        input=convo + "\nAssistant:", capture_output=True, text=True,
        cwd=tempfile.gettempdir(), timeout=120)
    if r.returncode or not r.stdout.strip():
        sys.exit("Claude did not answer: " + (r.stderr or r.stdout).strip())
    return r.stdout.strip()


def record(path):
    input("\nPress Enter to talk...")
    p = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "avfoundation", "-i", ":default",
                          "-ar", "16000", "-ac", "1", str(path)], stdin=subprocess.PIPE)
    input("Recording. Press Enter to stop.")
    p.communicate(b"q")
    if p.returncode or not Path(path).exists():
        sys.exit("No recording. Allow your terminal in System Settings > Privacy & Security > Microphone.")


def answer(path, history, **kw):
    text, _ = transcribe(path)
    print("You:  ", text)
    if not text:
        return None
    history.append(("User", text))
    reply = think(history)
    history.append(("Assistant", reply))
    print("Agent:", reply)
    return speak(reply, **kw)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, arg in (("speak", "text"), ("transcribe", "file"), ("reply", "file"), ("chat", None)):
        p = sub.add_parser(name)
        if arg:
            p.add_argument(arg)
        if name == "transcribe":
            p.add_argument("--lang", choices=["en", "bn"])
        else:
            p.add_argument("--no-play", action="store_true")
            p.add_argument("--steps", type=int, default=32, help="16 is faster, 32 is better")
        if name in ("speak", "reply"):
            p.add_argument("--out")
    a = ap.parse_args()
    if a.cmd == "transcribe":
        text, lang = transcribe(a.file, a.lang)
        print(f"[{lang}] {text}")
        return
    kw = dict(play=not a.no_play, steps=a.steps)
    if a.cmd == "speak":
        print(speak(a.text, out=a.out, **kw))
    elif a.cmd == "reply":
        print(answer(a.file, [], out=a.out, **kw))
    else:
        history, wav = [], Path(tempfile.mkdtemp()) / "mic.wav"
        print("Ctrl+C to quit.")
        try:
            while True:
                record(wav)
                answer(wav, history, **kw)
        except (KeyboardInterrupt, EOFError):
            print("\nBye.")


if __name__ == "__main__":
    main()
