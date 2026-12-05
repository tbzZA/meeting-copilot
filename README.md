# Meeting Copilot

A Windows side panel for Microsoft Teams calls. It transcribes the meeting locally, spots questions, and shows short Grok answers grounded in your own notes.

This project was built with [Grok Build](https://docs.x.ai/build/overview) (xAI's `grok` CLI). Suggestions run on the [xAI Grok API](https://docs.x.ai/). The API key is the `XAI_API_KEY` environment variable. It is never read from the config file, never written into the panel, and never logged.

There is no Teams bot and no Microsoft Graph. Nothing is posted back to the meeting. Nothing is written to disk unless you turn transcript saving on.

## How it works

The helper listens on this PC only. Meeting audio (`Them`, WASAPI loopback) and your microphone (`Me`) stay as separate streams. [faster-whisper](https://github.com/SYSTRAN/faster-whisper) transcribes locally. By default a card opens when someone else asks a real question. A decision, a number, or a commitment stays in the transcript and gets one line of context. Your own speech does not open a card unless you opt in. Short or unfinished fragments do not open a card.

On Windows the primary window is a browser panel, not a packaged executable. `python -m meeting_copilot --panel` starts the Python helper, serves `ui/` from the same loopback server, and opens Microsoft Edge as an app window:

```text
msedge --app=http://127.0.0.1:8765 --window-size=1200,850
```

Edge is found on `PATH`, then under `Program Files`, `Program Files (x86)`, and `%LOCALAPPDATA%`. If it is not there, the helper opens the default browser instead. The panel talks to the helper over HTTP (control, health, and a server-sent event stream). Pause, mute, clear, and the recording reminder all work in a plain browser.

That path needs only signed binaries. Windows Smart App Control blocks the unsigned Tauri executable. Edge is signed by Microsoft, and `start-panel.cmd` runs the signed `python.exe` from the virtualenv (the official Python installer is Authenticode-signed).

[Tauri 2](https://tauri.app/) is optional, for when Smart App Control is off or you sign the installer yourself. It is a light always-on-top WebView2 window with a global hotkey. v1 does not ship an auto-updater.

This tree can be unit-tested on Linux. WASAPI capture, Edge, and `cargo tauri build` are Windows steps. The browser-panel helper itself runs anywhere Python does; without WASAPI it still serves the panel and reports that capture is unavailable.

## What you see

The panel is light only (no dark theme). The window is two columns: the live transcript on the left and the question cards on the right. Each column scrolls on its own.

- Live transcript, labelled Me and Them. A grey line shows while someone is still talking; the finished sentence replaces it. Consecutive lines from the same speaker a few seconds apart are one paragraph.
- The header status shows the Whisper model and device that are actually running (`small.en · CPU` or `large-v3-turbo · CUDA`).
- Questions, as 3 to 5 short bullets to think about while you talk. The card shows who asked (Them or Me). Older cards stay in the column so you can scroll back.
- **Answer questions from: Them | Me | Both**. The default is `trigger.questions_from`. The choice lasts for the session, including after Clear and a page reload.
- **Download transcript** saves a plain text file, `meeting-transcript-YYYYMMDD-HHMM.txt`.
- Optional local notes can ground the bullets. The panel does not show citation chips, and the bullets do not name the file.

## Requirements

- Python 3.11 or later.
- On Windows, for live capture: a WASAPI loopback device and the `windows` extra (`pyaudiowpatch`).
- An xAI API key, set as `XAI_API_KEY`. Create one in the [xAI console](https://console.x.ai/).
- Optional: an NVIDIA GPU and the `gpu` extra for CUDA Whisper (`large-v3-turbo`). The CPU path uses `small.en`.

Base Python dependencies (from `pyproject.toml`): `numpy`, `faster-whisper`, `soxr`, and `scipy`. Optional extras:

- `windows`: `pyaudiowpatch`
- `gpu`: `nvidia-cublas-cu12` and `nvidia-cudnn-cu12` 9.x
- `dev`: `pytest`

The default LLM model is `grok-4.20-non-reasoning` (an alias of `grok-4.20-0309-non-reasoning`). Calls go to the OpenAI-compatible endpoint `https://api.x.ai/v1/chat/completions` and stream.

## Configure the API key

Set the key in the user environment, not in a file:

```powershell
setx XAI_API_KEY "paste-the-key-from-the-xai-console"
```

Open a new terminal after `setx`. Confirm the variable exists without printing it:

```powershell
if ($env:XAI_API_KEY) { "key is set" } else { "key is missing" }
```

## Windows setup

Allow desktop apps to use the microphone: Settings, Privacy & security, Microphone.

1. Install [Python 3.11+](https://www.python.org/downloads/windows/) from python.org and tick **Add python.exe to PATH**.
2. From this folder:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[windows,gpu]"
copy config.example.toml config.toml
.\start-panel.cmd
```

`faster-whisper` pulls in CTranslate2. `soxr` resamples device audio to 16 kHz mono (SciPy is the fallback). The `gpu` extra adds the CUDA libraries used by CTranslate2. You do not need a separate CUDA toolkit. `start-panel.cmd` prepends `.venv\Lib\site-packages\nvidia\cublas\bin` and `.venv\Lib\site-packages\nvidia\cudnn\bin` to `PATH` when those folders exist.

`config.toml` has to sit next to the script. Copy it from `config.example.toml`. Do not put an API key in that file.

If the folder already has a `.venv` with the package installed, you can just run:

```powershell
.\start-panel.cmd
```

The script runs:

```text
.venv\Scripts\python.exe -m meeting_copilot --panel --config config.toml
```

`[stt] device` defaults to `auto`. When CTranslate2 can see an NVIDIA GPU, the helper loads `cuda_model` (default `large-v3-turbo`, float16). If that load fails, or the first transcribe fails because CUDA libraries are missing, it logs the error and continues on the CPU model (`small.en`, int8). Set `device = "cpu"` to skip the GPU, or `device = "cuda"` to require it. The first launch downloads Whisper weights into the local Hugging Face cache. That download is the model, not your meeting audio.

Optional notes folder:

```toml
[retrieval]
enabled = true
docs_dir = "C:\\Users\\you\\Notes"
```

Retrieval reads `.txt`, `.md`, `.markdown`, and `.rst` from `docs_dir`. Matching is local term overlap, not an embedding API.

## Run

Set the key in the shell you launch from, if it is not already in the user environment. `start-panel.cmd` inherits the environment of the user who double-clicks it.

```powershell
$env:XAI_API_KEY = "paste-the-key-from-the-xai-console"
.\start-panel.cmd
```

The same command without the script, still using the venv interpreter:

```powershell
.\.venv\Scripts\python.exe -m meeting_copilot --panel --config config.toml
```

`--panel` starts the helper on `http://127.0.0.1:8765` (or `sidecar.port` from the config), serves `ui/` from that server, and opens Edge. Health check: `http://127.0.0.1:8765/health`. The response says whether a key is configured. It does not contain the key.

The first screen is the recording reminder. Capture starts only after **Start session**.

- **Pause** stops transcription and suggestions. Resume starts listening again.
- **Mute** drops microphone (`Me`) frames. Meeting audio (`Them`) keeps going.
- **Clear** empties the transcript and questions on screen and on the helper. Listening continues.
- **Download transcript** writes the current transcript to a `.txt` file in the browser.
- **End session** stops capture. The next start shows the reminder again.

The hotkey in `config.toml` (`app.hotkey`) is what the panel listens for. In the browser it is a page shortcut, not a system-wide one. The optional Tauri shell registers that same value globally.

Headless helper only (no window):

```powershell
.\.venv\Scripts\python.exe -m meeting_copilot --config config.toml
```

### Tauri shell (optional)

Use this only when Smart App Control is off, or you can sign the exe yourself. Rust and the [Tauri prerequisites](https://tauri.app/start/prerequisites/) are required for this path only.

```powershell
cd src-tauri
cargo tauri dev
```

Override the interpreter with `MEETING_COPILOT_PYTHON` if `py -3` is not right. Override the config path with `MEETING_COPILOT_CONFIG`.

### Browser preview

`ui/preview.html` is a static sample of the light panel (no sidecar, no network). Open it in a browser.

## Config highlights

Copy `config.example.toml` to `config.toml` and edit as needed. Important defaults:

- `model = "grok-4.20-non-reasoning"`
- `[stt] vocabulary` is a list of generic cyber and AI terms (for example NIST, LLM, SOC, SIEM). Add names and product terms you care about; they lead Whisper's prompt, ahead of the recent transcript.
- `[audio] loopback_device` and `mic_device` are substring matches on the WASAPI device name. Empty uses the system default.
- The helper binds to `127.0.0.1` and refuses any other host.

The host must stay on loopback. If you change `sidecar.port`, the browser panel follows it. The optional Tauri shell loads `ui/` from its own dev server, so also update `connect-src` in `src-tauri/tauri.conf.json` when you use that path.

## Tests

Unit tests mock faster-whisper and the xAI HTTP call. They do not download weights and they do not need a key.

```powershell
pip install -e ".[dev]"
pytest
```

On Linux, tests that need Windows audio hardware are skipped or assert that WASAPI is unavailable. UI tests need Node.js for a few checks.

A latency script is at `scripts/latency_test.py`. With no `XAI_API_KEY`, or with `--dry-run`, it does not contact the network.

## Privacy

Audio stays in memory. The two streams are never mixed and never uploaded. Whisper runs on the machine. The only network call is a streaming chat completion to `api.x.ai`, and only after the local trigger fires. The prompt contains the recent transcript text and, if you enabled retrieval, a short excerpt plus the note's file name. It does not contain the API key, the absolute docs path, or PCM.

The helper binds to `127.0.0.1` and rejects browser `Origin` values that are not the Tauri window or localhost. Control requests that start a session must send `"consent": true`.

## Out of scope

- A Teams bot, a Graph app, or anything that posts into the meeting
- Sending summaries, cloud sync, or an account
- Cloud speech-to-text
- An auto-updater
- Saving audio. Transcripts are saved only when `save_transcripts` is true

## Layout

| Path | What it is |
| --- | --- |
| `meeting_copilot/` | Python helper: WASAPI, Whisper, trigger, retrieval, Grok, HTTP, browser panel |
| `start-panel.cmd` | Double-click Windows launcher. Uses the signed venv `python.exe` and `--panel` |
| `ui/` | Light panel. `index.html` is the live UI. `preview.html` is sample data |
| `src-tauri/` | Optional Tauri 2 shell, when Smart App Control is off: always on top, global hotkey |
| `config.example.toml` | Annotated config. Copy to `config.toml` |
| `scripts/latency_test.py` | Streaming latency comparison |
| `tests/` | pytest |

## License

MIT. See [LICENSE](LICENSE).
