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

The default run generates two rounds. With Alice and Bob, a successful run makes one DeepSeek request for the opening and three per round. API usage may incur charges.

To inspect each character's perception, intention, and experience alongside the Game Master's decisions, enable tracing.

```powershell
.\.venv\Scripts\python.exe scripts\classroom_dialogue.py --rounds 5 --trace
```

The story goes to standard output. The trace goes to standard error and includes private character information.

### Run the offline checks

The scene checks require no API key and make no model requests.

```powershell
.\.venv\Scripts\python.exe scripts\check_scene.py
```
