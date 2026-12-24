# ai-agent-voice-cloning

A local, Apple Silicon voice agent that **transcribes speech, thinks with Claude, and answers aloud in a cloned voice** — supporting both English and Bangla (বাংলা).

The whole pipeline runs from one Python file, `agent.py`, with no server or web UI. Speech recognition uses Whisper via MLX, responses come from the signed-in Claude Code CLI, and speech synthesis uses OmniVoice zero-shot voice cloning with the reference recordings in `voice/`.

## Features

- **Voice cloning in two languages** — English and Bangla, each with its own reference audio and transcript.
- **Bilingual speech recognition** — Whisper large-v3-turbo on MLX, with automatic correction when Bangla is mistaken for Hindi.
- **Conversational replies** — Claude (Haiku) answers in the language of the last user message, constrained to short, speakable plain text; the last 12 messages are kept as context in `chat`.
- **Four modes** — one-off TTS (`speak`), transcription (`transcribe`), single-turn Q&A (`reply`), and live microphone conversation (`chat`).
- **Fully local playback and audio I/O** — WAV output at 24 kHz via `soundfile`, playback via `afplay`, microphone capture via `ffmpeg`/AVFoundation.

## Requirements

| Requirement | Notes |
| --- | --- |
| macOS on Apple Silicon (M-series) | MLX, `mps`, `afplay`, and AVFoundation are macOS/Apple Silicon specific |
| Python 3.11 | Virtual environment recommended (tested with 3.11.15) |
| `claude` CLI (Claude Code) | Must be installed and signed in; used non-interactively with tools disabled |
| `ffmpeg` | For microphone capture (`brew install ffmpeg`) |
| `afplay` | Built into macOS |
| Internet access | First run downloads the Whisper and OmniVoice model weights from Hugging Face |
| Microphone permission | Allow your terminal in **System Settings → Privacy & Security → Microphone** |

Python packages: `mlx-whisper`, `omnivoice`, `torch`, `soundfile` (plus their transitive dependencies such as `mlx`, `torchaudio`, `transformers`, `huggingface_hub`).

Tested versions: Python 3.11.15, `mlx-whisper` 0.4.3, `omnivoice` 0.2.1, `torch` 2.8.0, `soundfile` 0.14.0.

## Installation

1. Clone the repository and enter it:

   ```bash
   git clone <repository-url>
   cd ai-agent-voice-cloning
   ```

2. Create and activate a Python 3.11 virtual environment:

   ```bash
   python3.11 -m venv .venv
   source .venv/bin/activate
   ```

3. Install the Python dependencies:

   ```bash
   pip install mlx-whisper omnivoice torch soundfile
   ```

4. Install `ffmpeg` and make sure the `claude` CLI is available and signed in:

   ```bash
   brew install ffmpeg
   claude --version
   ```

5. Grant microphone access to your terminal in **System Settings → Privacy & Security → Microphone** before using `chat` or `reply` with a live recording.

The first `speak`, `transcribe`, or `reply` call downloads the models from Hugging Face (`mlx-community/whisper-large-v3-turbo` and `k2-fsa/OmniVoice`), so allow a few minutes and disk space on the first run.

## Project Structure

```text
.
├── agent.py              # Entire CLI application (STT, Claude reasoning, voice-clone TTS)
├── voice/                # Reference voice used for cloning
│   ├── ref_en.wav        # English reference recording (~8.2 s, 24 kHz, mono PCM16)
│   ├── ref_en.txt        # Exact transcript of ref_en.wav
│   ├── ref_bn.wav        # Bangla reference recording (~7.9 s, 24 kHz, mono PCM16)
│   └── ref_bn.txt        # Exact transcript of ref_bn.wav
├── output/               # Generated and sample WAV files
│   ├── test_en.wav       # Sample English cloned-speech output
│   ├── test_bn.wav       # Sample Bangla cloned-speech output
│   ├── test_reply.wav    # Sample spoken reply
│   └── demo/             # Empty directory for demo outputs
└── README.md
```

Generated speech is saved to `output/YYYYMMDD-HHMMSS.wav` by default, or to the path given with `--out`.

## Usage

Run all commands from the project root with the virtual environment activated:

```bash
python agent.py <command> [arguments] [options]
```

### `speak` — synthesize text in the cloned voice

Automatically picks the English or Bangla reference voice based on the text (Bangla Unicode range `U+0980–U+09FF`):

```bash
python agent.py speak "Hello, this is my cloned voice."
python agent.py speak "আমার নাম সালমান কবির।" --out output/bangla.wav
python agent.py speak "No audio playback, please" --no-play --steps 16
```

### `transcribe` — speech to text

```bash
python agent.py transcribe output/test_en.wav
python agent.py transcribe output/test_bn.wav --lang bn
```

Prints `[<lang>] <transcript>`. Language is auto-detected by default; `--lang en|bn` forces a specific language. If auto-detection returns something other than English or Bangla (Whisper frequently mistakes Bangla for Hindi), the audio is re-transcribed as Bangla.

### `reply` — answer a recorded question

Transcribes a WAV file, sends the text to Claude, and speaks the reply in the same language:

```bash
python agent.py reply /path/to/question.wav
python agent.py reply /path/to/question.wav --out output/reply.wav --no-play
```

`reply` is single-turn (starts with an empty conversation history).

### `chat` — live conversation through the microphone

```bash
python agent.py chat
python agent.py chat --steps 16
```

The loop prompts `Press Enter to talk...`, records from the default microphone until you press Enter again to stop, then transcribes, prints `You:` and `Agent:`, and plays the cloned-voice reply. Press `Ctrl+C` (or `EOF`) to quit. Conversation history (last 12 messages) is kept for the duration of the session only.

### Options

| Option | Commands | Default | Description |
| --- | --- | --- | --- |
| `--no-play` | `speak`, `reply`, `chat` | off | Save the WAV without playing it through `afplay` |
| `--steps N` | `speak`, `reply`, `chat` | `32` | OmniVoice diffusion steps: `16` is faster, `32` is better quality |
| `--out PATH` | `speak`, `reply` | `output/YYYYMMDD-HHMMSS.wav` | Output WAV file path (parent directories are created as needed) |
| `--lang en\|bn` | `transcribe` | auto-detect | Force the Whisper transcription language |

Run `python agent.py --help` or `python agent.py <command> --help` for the built-in help text.

## How It Works

```text
[speak]  text ──────────────────────────────────────────────► OmniVoice TTS ─► WAV ─► afplay
                                                                   ▲
                                                       voice/ref_{en,bn}.wav + .txt

[transcribe]  audio ─► mlx_whisper (large-v3-turbo) ─► text + language

[reply]  audio ─► Whisper ─► Claude (Haiku, tools off) ─► OmniVoice ─► WAV ─► afplay

[chat]   microphone (ffmpeg/avfoundation) ─► repeat [reply] with 12-turn history
```

Implementation details in `agent.py`:

| Function | Responsibility |
| --- | --- |
| `lang_of(text)` | Returns `"bn"` if the text contains Bangla script, else `"en"`. |
| `transcribe(path, lang=None)` | Runs `mlx_whisper.transcribe` with `path_or_hf_repo="mlx-community/whisper-large-v3-turbo"` and `condition_on_previous_text=False`; retries as Bangla when auto-detection yields a language other than `en`/`bn`. |
| `speak(text, out=None, play=True, steps=32)` | Lazily loads `OmniVoice.from_pretrained("k2-fsa/OmniVoice")` on `mps` (float16) or `cpu` (float32); caches one voice-clone prompt per language; generates audio with `num_step=steps`, writes a 24 kHz WAV, and optionally plays it. |
| `think(history)` | Formats the last 12 messages and invokes `claude -p --model haiku --tools "" --system-prompt PERSONA`, using the existing Claude Code login. Exits with an error if Claude fails or returns nothing. |
| `record(path)` | Captures 16 kHz mono audio from the default input device via `ffmpeg -f avfoundation -i :default`, stopping when the user presses Enter. |
| `answer(path, history, **kw)` | Orchestrates transcribe → `think` → `speak` for one turn. |

### Assistant persona

`PERSONA` at the top of `agent.py` instructs Claude to:

- Reply in one to three short sentences of plain text (no markdown, lists, or emoji) and spell out numbers, since the reply is read aloud.
- Respond in the language of the user's last message: English or Bangla in Bangla script.
- Say that it is an AI speaking in a cloned voice if asked.

### Model and configuration constants

Edit these at the top of `agent.py` to change models or behavior:

```python
WHISPER = "mlx-community/whisper-large-v3-turbo"
TTS = "k2-fsa/OmniVoice"
PERSONA = (...)
```

## Customizing the Cloned Voice

Voice cloning is driven by the two reference pairs in `voice/`:

- `ref_en.wav` + `ref_en.txt` for English
- `ref_bn.wav` + `ref_bn.txt` for Bangla

To clone a different voice, replace each WAV with a clean, single-speaker recording (roughly 8 seconds, 24 kHz mono WAV works well) and put its **exact** spoken transcript in the matching `.txt` file (UTF-8). The transcript must match the audio, including punctuation and spelling, for OmniVoice to build an accurate voice-clone prompt. Voice-clone prompts are cached in memory per language for the lifetime of the process, so restarting `agent.py` is required after changing reference files.

Current English reference: `"This is a test voice for my voice agents who will copy my voice"`.
Current Bangla reference: `"আমার নাম সালমান কবির এবং এই ভয়েস রেকর্ডিংটা এআই এজেন্টকে ব্যবহার করার জন্য পরীক্ষামূলক ভাবে তৈরি করা হয়েছে।"`

## Troubleshooting

| Problem | Fix |
| --- | --- |
| `No recording. Allow your terminal in System Settings > Privacy & Security > Microphone.` | Enable microphone access for your terminal app and retry. |
| `Claude did not answer: ...` | Confirm `claude` is on `PATH`, signed in (`claude login`), and network access is available; the CLI call times out after 120 seconds. |
| `afplay` errors or no sound | Use `--no-play` to write the file only, then open the printed WAV path manually. |
| Bangla transcribed as Hindi | Use `python agent.py transcribe FILE --lang bn`; auto-detection already retries as Bangla for non-`en`/`bn` results. |
| Slow generation | Pass `--steps 16` for roughly half the diffusion steps at some quality cost. |
| First run is slow or fails downloading models | Check internet access and Hugging Face availability; model weights are cached locally by the libraries after the first download. |
| `ModuleNotFoundError` | Activate the virtual environment and install `mlx-whisper omnivoice torch soundfile`. |

## Notes and Limitations

- Designed specifically for macOS on Apple Silicon; it is not portable to Linux or Windows as written (MLX, `mps`, `afplay`, and `avfoundation`).
- Only English and Bangla are handled; other input languages are forced to Bangla on transcription.
- No `requirements.txt`, `pyproject.toml`, or test suite is included — dependencies are installed manually as shown above.
- `output/` contains sample generated WAVs from earlier runs; `speak` and `reply` add timestamped files there by default.
