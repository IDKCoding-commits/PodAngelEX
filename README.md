# PodAngelEX 2.0.0

PodAngelEX is a passion project of mine, specifically made for muting inappropriate words and segments in audio. As of the 2.0.0 update, PodAngelEX now not only has a CLI, but also a GUI. In the GUI, the user can search, subscribe to, and clean podcasts all from one interface, removing the need to download the files, place then in the Input folder, transcribe/clean, and listn. Now you can simply select the episodes you want, hit transcribe, walk away, and come back to fully cleaned audio files.

# How it works

PodAngel takes input files and transcribes them using OpenAI's Whisper model. Depending on your specs, you can choose multiple workers, that run asyncronously, to drastically improve how many files get 'cleaned' in a set amount of time. 

Once there is a list of all words and sentences from the audio file, the program first compares each word with a list of swears. Once it finds all the swears, it 'makes note' of the start and end time of each bad word. Then, so as to not skew the context catching, it 'erases' those swear words from the transcription

Then, the 'new' transcription is passed to Detoxify. Detoxify reads a sentence and assigns multiple values to it, denoting how vulgar it is. If any of those values pass the user-set threshold, the segment is flagged for muting.

Once we have the words and segments to be muted, the start and end times for each are passed to FFMPEG, which cuts and concentates the audio file accordingly, resulting in a much more socially appropriate file

*Please note, I cannot promise absolute accuracy. Rarely, the program may miss one or two swears in my experience, using Whisper's Turbo model

# What can be configured

I made PodAngel with the intent of being highly configurable. You can configure:

    1. Worker amount. There is, functionally, no limit to the amount of workers you want active at one time. They still use VRAM though, so don't just set it to a hundred and let it run if you can't support that.

    2. Toxicity thresholds. Each threshold from Detoxify can be increased or decreased in severity. The lower the number, the stricter the context catching. It's a float from 0.0 to 1.0. 1.0 will let everything through, and 0.0 will let about nothing through

    3. File paths. You can set a file path if you'd like to move PodAngel's 'workspace'. This will move every file/folder that PodAngel relies on to that new path, so if you change it, maybe put it in a fresh folder. 

## Requirements

- **Python 3.10+** (uses PEP 604 `X | Y` union type annotations; tested on Python 3.14)
- **FFmpeg** (`ffmpeg` and `ffprobe` available on `PATH`)
- **Python packages**: `pip install -r utils.txt`
- **Optional (GPU Parakeet ASR)**: `parakeet-cli` (`parakeet.cpp`) or `nemo-speech` (`NeMo-Speech.cpp`) on `PATH`; Parakeet GGUF models auto-download on first run, and without a GPU/binary PodAngelEX falls back to Whisper.

# Install and Run CLI

To get started, just:

    1. Run pip install -r utils.txt
    2. Run main.py
    3. Complete config init

Then you can put your audio files into the Input folder that should get created, and run the transcription.

# Install and Run GUI

To run the GUI, you:

    1. Run pip install -r utils.txt
    2. Run gui.py
    3. Edit config freely in settings tab
    4. Search for any podcast in the Search tab and double-click to enter album view
    4.5. Optionally, you can 'subscribe' to podcasts by pressing the '+' icon, and they will show up in your Library tab.
    5. Once in album view, check off the boxes next to the episodes you wish to transcribe, and press the 'transcribe' button. Please note that closing the application will shut down transcription, although minimizing it will not.
    Once transcription is finished, your clean files will show up in the Output folder, just like the CLI.

Side note: I do realize there are a few warnings that show up, at least on Mac. As far as I know, these warnings don't refrence anything important, and are more annoying than anything else. If there is a real issue that I failed to notice, please let me know! 

## License

Proprietary — Copyright (c) 2026 Dante Edmiston, All Rights Reserved. See [Licensing](#licensing) and [LICENSE](LICENSE).

## AI Declaration

I used some AI to help debug the code, provide commit messages on Github, and to organize the files for package uploading. When building the GUI, I tried my best to keep as much work original as possible, but at a few points, I had an agent lend a hand.


## Project layout (2026-12 refactor)

The old 2818-line `functions.py` monolith was split into the headless-safe
`podangel` package; all GUI code now lives only in `gui.py`, and every import
is explicit (no more `from functions import *`).

| Path | Role |
|---|---|
| `main.py` | CLI entry point (menu: configure / run / exit) |
| `gui.py` | All customtkinter GUI code |
| `podangel/config.py` | `config.json` handling (incl. restored `read_config`) |
| `podangel/hardware.py` | GPU / device detection (torch optional) |
| `podangel/state.py` | shared app state + Input-queue cleanup |
| `podangel/search.py` | iTunes catalog + RSS feed parsing |
| `podangel/library.py` | `library.json` persistence |
| `podangel/audio.py` | ffprobe/ffmpeg duration + mute/cut |
| `podangel/cleaning.py` | Detoxify toxicity filtering (logic untouched) |
| `podangel/asr.py` | engine-agnostic ASR core (ported from StreamAngel's `nemo_speech_rocm.py`) + Whisper backend |
| `podangel/parakeet_transformers.py` | optional `transformers` engine helper |
| `podangel/cli.py` | interactive config menu |
| `podangel/pipeline.py` | worker pool: transcribe → clean → mute |

### Speech recognition (swappable Whisper / Parakeet)

`"asr_engine"` in `config.json` selects the backend:

- `"auto"` (default): **Parakeet** (parakeet.cpp / NeMo-Speech.cpp on the GPU)
  when a GPU (AMD ROCm, NVIDIA CUDA, or macOS Metal) and an engine binary are
  present, otherwise **Whisper** (whisper-timestamped).
- `"parakeet"` / `"whisper"`: force one backend.

The ASR core is Python-stdlib only and headless-safe (imports with no DISPLAY
and no GUI libraries installed):

```bash
python3 podangel/asr.py doctor                        # detected engines + GPU
python3 podangel/asr.py transcribe audio.wav -f json  # text + word timestamps
```

From Python, both backends emit word-level **and** segment-level timestamps
through the same `Hypothesis` contract:

```python
from podangel import asr
hyp = asr.transcribe_file("audio.wav")            # backend="auto"
print(hyp.text)
print(hyp.timestamp["word"])                      # [{'word','start','end','confidence'}]
print(hyp.timestamp["segment"])                   # [{'start','end','segment'}]
```

Parakeet models (~1 GB GGUFs) are cached under `models/` (by default a symlink
to the StreamAngel model cache; override with `PODANGEL_MODELS`). The Whisper
backend downloads OpenAI checkpoints to `~/.cache/whisper` as before.

## Licensing

PodAngel is **proprietary** — Copyright (c) 2026 Dante Edmiston, All Rights
Reserved (see [LICENSE](LICENSE)).

Licensing history (recorded 2026-12-05, owner decision): versions published
before that date were released under CC0 1.0 and remain under CC0 for copies
already distributed — those releases are not revoked. Everything from the
license-change commit forward is proprietary, All Rights Reserved.
