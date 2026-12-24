# Novel

Visual Novel Manager & Generator framework for my friends who love literature.

WIP.

> Sega Lee
> 
> 2026/12/23

## Try the classroom dialogue

Alice and Bob are the last two students in a classroom. It's raining, Bob has a bus to catch, and Alice has the only umbrella. The opening is fixed. DeepSeek generates the conversation that follows.

### Set up on Windows

Use Python 3.12 or newer. Run the following PowerShell commands from the root of this repository.

The dialogue generator uses `sgllm` from [MyLLMTools](https://github.com/RdSatellite/MyLLMTools). If you already have a checkout at `../MyLLMTools`, skip the clone command.

```powershell
git clone https://github.com/RdSatellite/MyLLMTools ../MyLLMTools
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -e ../MyLLMTools
```

The install command includes the local library explicitly because its entry in `requirements.txt` is commented out.

### Configure DeepSeek

If you don't already have a `.env` file, create one from the template.

```powershell
Copy-Item .env.example .env
```

Set `DEEPSEEK_API_KEY` in `.env`. Keep the key private. Git ignores `.env`.

### Run the story

```powershell
.\.venv\Scripts\python.exe scripts\classroom_dialogue.py
```

The default run generates two rounds. With Alice and Bob, the authored opening requires no model request. Each successful round makes three DeepSeek requests plus one timing request if the round contains observations. API usage may incur charges.

To inspect each character's perception, intention, and experience alongside the Game Master's decisions, enable tracing.

```powershell
.\.venv\Scripts\python.exe scripts\classroom_dialogue.py --rounds 5 --trace
```

The story goes to standard output. With `--trace`, the script saves a UTF-8 `.trace.log` beside the story JSON and prints both paths to standard error. The trace includes private character information and raw model replies.

### Save and reload a story

Each run creates a timestamped JSON file under `stories/` and prints its path to standard error. The script saves after initialization and each completed round. To pick a filename, use `--output stories/rain.json` with a new path.

The recording includes private facts and actor backgrounds. Keep it private when sharing a public transcript. The default `stories/` folder is Git-ignored.

Read the recording offline from the project root with Python.

```python
from pathlib import Path
from app.dialogue.store import load

story = load(Path("stories/rain.json"))
for event in story:
    print(event.start(), event.location, event.description)
```

The file preserves story events for later rendering. It omits the API key, participant memory, and pending intentions, so it cannot resume a simulation.

### Run the offline checks

The scene checks require no API key and make no model requests.

```powershell
.\.venv\Scripts\python.exe scripts\check_scene.py
```
