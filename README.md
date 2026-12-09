# Clipweaver

*Python package: `clipmaker` — every step runs as `clipweaver <step>` (same as `python -m clipmaker.<step>`).*

A pre-production assistant for game video essays. It indexes your own gameplay
captures with a local vision-language model, finds the moments your narration
needs, and hands you a storyboard and a timeline layout for the editor. The
final edit stays in your hands.

**New here?** The [user guide](GUIDE.md) explains each step and walks the full
path from your captures and a narration to an editor timeline.

## Who it is for

People who make narrated videos about games from their own recorded gameplay —
video essays, lore and history pieces, guides — and spend more time hunting for
the right moment in hours of captures than editing. You should be comfortable
with the command line and a Python environment. Indexing wants a CUDA GPU; the
rest runs on CPU.

It is not a video editor, an automatic montage tool, or a b-roll generator.

## What it does — and what it does not

**Does**

- **Catalog.** Watches each capture with Qwen2.5-VL-7B-Instruct (4-bit NF4,
  local GPU) and writes a JSON entry per video: title, summary, tags, a caption
  with the on-screen text every few seconds (EasyOCR), and scene descriptions
  with start and end times.
- **Search.** Finds *moments*, not files: semantic search over the catalog
  (multilingual E5, so a query in one language finds descriptions in another)
  plus regular expressions over the on-screen text for exact item and place
  names and numbers.
- **Storyboard.** Splits the narration into fragments, turns each into short
  descriptions of the picture (a local LLM via Ollama), and proposes catalog
  moments for every fragment, with YouTube matches alongside. A contact sheet
  shows the picks as frames before anything touches the editor.
- **Timeline.** Aligns fragments to the recorded voice-over (faster-whisper),
  writes a `layout.txt` quantized to whole frames, and places the clips relative
  to the narration — with a Vegas Pro 22 script, or as OpenTimelineIO / FCPXML
  files for DaVinci Resolve.

**Does not**

- Edit the video. Pacing, cuts, music, and the picks you disagree with are
  yours.
- Find footage you do not have. It searches your captures; it does not
  download or generate b-roll (YouTube results are links to look at, not
  footage to use).
- Index or transcribe without a CUDA GPU. Search, storyboard, alignment,
  contact sheet and layout run on CPU; given a catalog and a transcript made
  elsewhere, the rest of the pipeline works.
- Understand a narration paragraph directly. A paragraph says what the video
  is *about*; the catalog says what is *on screen*. Without Ollama the
  storyboard falls back to keyword matches by video, without a moment.
- Invent a picture for a paragraph with nothing to film. Such a fragment gets
  no picture queries, and the storyboard says so; you fill it by hand.

## How well it works

Treat every pick as a suggestion. In practice, a narration fragment that names
something visible — a place, an item, a menu, a fight — often brings back a
usable moment near the top of the list, and on-screen text search is the most
precise layer for exact names. Abstract fragments, and moments that exist only
in footage you never indexed, are where it misses most; there you curate by
hand, which the storyboard step is built for (see
[GUIDE.md](GUIDE.md#step-5-fix-the-picks-you-disagree-with)). In the author's own tests,
combining the three search layers (semantic, on-screen text, scenes) found
noticeably more than semantic search alone.

To measure search quality on your own catalog,
`clipweaver retrieval_eval gold` builds a gold set from the clips you actually
placed in finished projects, and `clipweaver retrieval_eval run` reports how
often the right moment comes back in the top results, per search layer.

## Try it without a GPU or video

`examples/sample/` holds four sanitized catalog entries from Assassin's Creed IV
captures — no video, just what the indexer wrote — plus a short synthetic
narration. See [its README](examples/sample/README.md).

```bash
# CPU-only torch is enough here; then the package with semantic search and YouTube
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[search,youtube]"
```

```bash
export CLIPMAKER_CATALOG_DIR=examples/sample/catalog   # PowerShell: $env:CLIPMAKER_CATALOG_DIR="examples/sample/catalog"
python -m clipmaker.ocrgrep "harbou?rmaster" --game assassins_creed_4
```

Semantic search and a storyboard over the same four clips: the ten-minute tour
in [GUIDE.md](GUIDE.md#4-ten-minute-tour-on-the-sample-no-gpu).

## Install

**Requires:** Python 3.11+, ffmpeg and ffprobe on `PATH`. For indexing and
transcription, a CUDA GPU (12 GB or more recommended). Optional:
[Ollama](https://ollama.com) for picture queries and structured transcripts;
Vegas Pro 22 or DaVinci Resolve for the timeline.

```bash
# torch first, from the index that matches your CUDA
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[all,test]"
cp .env.example .env    # then set your footage folders
pytest -q
```

Extras: `vlm` (indexing), `ocr`, `search` (E5 embeddings), `transcribe`
(Whisper), `youtube` (yt-dlp), `resolve` (OTIO export), `all`; `test` and `lint`
for development. `requirements.txt` is generated from `pyproject.toml`
(`python tools/requirements_txt.py`).

`pyproject.toml` holds version ranges; `constraints.txt` pins the exact set the
catalog format was built and tested with. To reproduce indexing exactly,
install with it: `pip install -c constraints.txt -e ".[all,test]"`, after
installing the torch and torchvision versions it lists from the matching CUDA
index.

A regular `pip install ".[all]"` works as well: `.env`, `catalog/`, `projects/`
and the caches then live in the folder you run from, or in `CLIPMAKER_HOME` if
you set it — never inside site-packages. Put `games_local.py` there too.

## First run

1. **Configure.** Machine-specific settings live in `.env` (see
   [`.env.example`](.env.example)): where your raw captures and editor projects
   are, and optional stock-footage API keys. Your games and their capture
   folders go into `clipmaker/games_local.py` (gitignored); without it, `GAMES`
   holds only the sample game. See [GUIDE.md](GUIDE.md#3-folders-and-files).
2. **Index your captures**, then build the semantic index — GUIDE steps
   [1](GUIDE.md#step-1-index-your-captures-once-per-new-footage) and
   [2](GUIDE.md#step-2-build-the-semantic-index).
3. **Start a project and run the storyboard** for your narration — GUIDE steps
   [3](GUIDE.md#step-3-start-a-project) and [4](GUIDE.md#step-4-storyboard).

`clipweaver --help` lists all steps; each has its own `clipweaver <step> --help`.

## Pipeline

```
your captures ──► analyzer (VLM + OCR) ──► catalog/<game>_videos/*.json
                                                │
narration ──► shot_query (Ollama) ──► embed_index / ocrgrep ──► report (storyboard)
                                                │
voice-over ──► transcribe ──► align ──► build_storyboard ──► contact_sheet (check)
                                                │
                     layout ──► layout.txt ──► vegas_scripts/import_layout.cs
                                          └──► resolve_export (OTIO / FCPXML)
```

Progress and warnings go to stderr, results to stdout; `-v/--verbose` adds debug
detail. Step by step, with the files each step reads and writes: [GUIDE.md](GUIDE.md).

## Claude Code skills

`.claude/skills/` holds the instructions Claude Code sessions use for each
step: indexing, catalog search, storyboard, b-roll pipeline, production plan,
shooting list, transcription. They describe the working order and the rules
behind it; read them as documentation even if you do not use Claude Code.

## Structure

```
clipmaker/          # the pipeline, one module per step
tests/              # pytest; the Vegas loader test runs only where Vegas is installed
vegas_scripts/      # import_layout.cs — the one generic Vegas Pro loader
examples/sample/    # four sanitized catalog entries + a synthetic narration
.claude/skills/     # Claude Code instructions per step
```

CI runs ruff, mypy and the test suite on Linux (Python 3.11–3.13) and Windows;
the tests stub the model calls and need no GPU.

## License

MIT — see [LICENSE](LICENSE).
