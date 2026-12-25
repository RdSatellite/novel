# Novel

Visual Novel Manager & Generator framework for my friends who love literature.

Simulate a scene once, then tell it in different voices. The **Narrator** resolves what the characters try to do and records what happens in a `Story`. A **Renderer** turns that same sequence of events into prose. You can compare several interpretations without running the simulation again.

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

### Record the scene

Start with a short recording. The examples below all use this file.

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts\classroom_dialogue.py --output stories/rain.json
```

The default run generates two rounds after the authored opening. Each round asks Alice and Bob for their intentions, lets the Game Master resolve them, estimates elapsed time and updates the scene state. The number of DeepSeek requests varies. Both simulation and rendering may incur API charges.

The script prints the scene and saves the opening and each completed round to the same JSON file. It requires a new filename. Omit `--output` to get a timestamped file under `stories/`, then substitute that path in the examples below.

### Turn the recording into prose

**Plodder** writes a plain chronological account for readers who want to know what happened without reading the simulation log.

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts\render_plodder.py stories/rain.json -o stories/rain.txt
```

Read the result in the terminal or open `stories/rain.txt`. Omit `-o` to print only. Plodder won't overwrite an existing file.

**Literary Renderers** can give the same moment different meanings. For example, when Bob moves to the edge of Alice's umbrella, one writer might dwell on his politeness while another follows the rain down his sleeve.

Compare two drafts in the language of the recorded scene.

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts\render_writers.py stories/rain.json --writer austen --writer kawabata --story-language
```

Open `stories/rain.writers/austen.txt` and `stories/rain.writers/kawabata.txt` side by side. To generate all six interpretations in each writer's usual language, run the script without either option.

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts\render_writers.py stories/rain.json
```

| Literary inspiration | `--writer` | Default language |
| --- | --- | --- |
| Anton Chekhov | `chekhov` | Russian |
| Jane Austen | `austen` | English |
| Ernest Hemingway | `hemingway` | English |
| Yasunari Kawabata | `kawabata` | Japanese |
| O. Henry | `ohenry` | English |
| Marcel Proust | `proust` | French |

The default-language drafts go to `stories/rain.writers/native/`. The script skips existing manuscripts. Use `-o` with a new directory to generate another set.

Each Renderer sends the whole visible scene to DeepSeek in one structured request, with up to two retries for invalid responses. This works best for short stories. All seven use public facts and plain event descriptions. Literary Renderers also receive the setting and character backgrounds, so their prose may reveal private details or imagine thoughts. The saved recording stays unchanged.

### Inspect the simulation

To inspect each character's perception, intention, and experience alongside the Game Master's decisions, enable tracing.

```powershell
.\.venv\Scripts\python.exe scripts\classroom_dialogue.py --rounds 5 --trace
```

The story goes to standard output. With `--trace`, the script saves a UTF-8 `.trace.log` beside the story JSON and prints both paths to standard error. The trace includes private character information and raw model replies.

The recording includes private facts and actor backgrounds. Keep it private when sharing a public transcript. The default `stories/` folder is Git-ignored.

### Work with a Story in Python

Load the recording as a `DialogueStory` and inspect its events offline.

```python
from pathlib import Path
from app.dialogue.store import load

story = load(Path("stories/rain.json"))
for event in story:
    print(event.start(), event.location, event.description)
```

The recording omits participant memory and pending intentions, so it cannot resume a simulation. To render the loaded object, pass it to a Renderer. Both calls below use DeepSeek and return strings.

```python
import os
from dotenv import load_dotenv
from sgllm.llm.provider.deepseek import DeepSeek

from app.dialogue.renderer import PlodderRenderer
from app.render import AustenRenderer

load_dotenv(".env", encoding="utf-8-sig")
client = DeepSeek(api_key=os.environ["DEEPSEEK_API_KEY"])

print(PlodderRenderer(client).render(story))
print(AustenRenderer(client).render(story))
```

### Run the offline checks

The simulation and Renderer checks require no API key and make no live model requests.

```powershell
.\.venv\Scripts\python.exe scripts\check_scene.py
.\.venv\Scripts\python.exe scripts\check_writers.py
```
