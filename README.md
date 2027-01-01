# scam-detection

Benchmark harness for scam-call detection over call transcripts. It runs nine
systems — from a word-count threshold up to a retrieval-augmented local LLM —
over the same datasets and reports accuracy, precision, recall and F1 for each,
with one row per call and the model's stated reason next to every verdict.

Everything runs locally: the LLM is served by [Ollama](https://ollama.com) on
your own machine, retrieval is a local Chroma index, and the only optional
network dependency is the Tavily search API used to refresh the web knowledge
base.

- [What is in here](#what-is-in-here)
- [Setup from scratch](#setup-from-scratch)
- [First run](#first-run)
- [A. Browser UI](#a-browser-ui)
- [B. The same thing in the terminal](#b-the-same-thing-in-the-terminal)
- [C. The individual scripts](#c-the-individual-scripts)
- [Datasets](#datasets)
  - [Reproducing the paper's tables](#reproducing-the-papers-tables)
  - [Paper 2: the question tree, the attack and the repairs](#paper-2-the-question-tree-the-attack-and-the-repairs)
- [Environment variables](#environment-variables)
- [Troubleshooting](#troubleshooting)

---

## What is in here

| Path | What it holds |
| --- | --- |
| `run_all.sh` | Interactive terminal launcher — asks four questions, then runs |
| `web_ui.sh` | Browser front end for the same thing |
| `scripts/` | The evaluation systems and the supporting tools |
| `models/` | Fine-tuned BERT checkpoints, bag-of-words models, length thresholds and fitted LLM prompts, from the four model pages — **not in git** |
| `datasets/` | The transcript CSVs (`id,label,…,text`) |
| `knowledge/` | `scam_ontology.json`, `mcq_ontology.json`, `scam_patterns.json` |
| `policies/` | Three bank policy documents — the corpus the Singh baseline retrieves from |
| `chroma_db/` | Local vector index — **not in git, you build it** (setup step 6) |
| `results/` | `*.csv` per-call predictions, `logs/run_<stamp>/` one log per baseline |

The ten baselines, in escalating order:

| Key | System | Needs an LLM |
| --- | --- | --- |
| `length` | word count against one threshold | no |
| `bow` | TF-IDF into logistic regression, 5-fold CV | no |
| `llm_only` | the model decides alone, no retrieval — the control | yes |
| `singh` | policy-compliance check against the `bank_policies` collection | yes |
| `webrag` | the plain LLM judge, no retrieval (no KB, no vector database, no web search), each call scored 0-100 by novelty | yes |
| `qwen_kb` | the LLM generalises each fold's *training* scams into patterns, then judges held-out calls against them | yes |
| `hybrid` | Web-RAG and Qwen-KB over one shared KB | yes |
| `ontology` | ontology-guided RAG over `knowledge/scam_ontology.json` | yes |
| `mcq` | MCQ ontology: the MCQ ontology page's tree of multiple-choice questions, `knowledge/mcq_ontology.json` unless another file is picked; each answer has a value from -1 to 1, and the call's score is their sum (above 0 scam, below 0 legitimate, 0 neutral). Never for a profile | yes |
| `bert` | fine-tuned BERT classifier, k-fold CV | no (but wants the GPU) |

---

## Setup from scratch

Written for a fresh machine. On Windows, run every shell command below from
**Git Bash** — `run_all.sh` and `web_ui.sh` are bash scripts and will not run
under `cmd.exe` or PowerShell.

### 1. System prerequisites

| Thing | Why | Check |
| --- | --- | --- |
| Python 3.10–3.12 | everything | `python3 --version` |
| git | cloning | `git --version` |
| bash | `run_all.sh`, `web_ui.sh` | `bash --version` |
| curl | Ollama probes | `curl --version` |
| Ollama | serves the local LLM | `ollama --version` |
| tmux *(optional)* | detached runs that survive an SSH drop | `tmux -V` |
| NVIDIA GPU + driver *(optional)* | `qwen2.5:14b` wants ~9.5 GB VRAM; BERT wants 3–4 GB | `nvidia-smi` |

Python 3.13+ is not recommended: the pinned `torch==2.5.1` has no wheel for it.
Everything except the `bert` baseline works on CPU, just slowly.

Install Ollama:

```bash
# Linux
curl -fsSL https://ollama.com/install.sh | sh

# macOS
brew install ollama

# Windows: download the installer from https://ollama.com/download
```

### 2. Clone the repository

```bash
git clone <your-remote-url> scam-detection
cd scam-detection
```

### 3. Create the virtual environment

The launcher scripts look for a venv at `venv/` in the project root and
activate it themselves — `venv/bin/activate` on Linux/macOS,
`venv/Scripts/activate` on Windows. Name it `venv`, not `.venv`, or they will
fall back to whatever Python is on `PATH`.

```bash
python3 -m venv venv

source venv/bin/activate        # Linux / macOS
source venv/Scripts/activate    # Windows, Git Bash

python -m pip install --upgrade pip
```

### 4. Install the Python libraries

`requirements.txt` pins the CUDA 12.1 build of PyTorch (`torch==2.5.1+cu121`),
which lives on PyTorch's own index rather than PyPI.

**With an NVIDIA GPU:**

```bash
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu121
```

**CPU-only (or Apple Silicon)** — install the plain wheels first, then the rest
without the CUDA-pinned lines:

```bash
pip install torch==2.5.1 torchvision==0.20.1
grep -v -E "^(torch|torchvision|triton|nvidia-)" requirements.txt > req-cpu.txt
pip install -r req-cpu.txt
rm req-cpu.txt
```

Verify:

```bash
python -c "import torch, chromadb, sentence_transformers, transformers, sklearn; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
```

### 5. Pull the LLM

Start the Ollama server (it listens on `localhost:11434`; the macOS and Windows
apps start it for you):

```bash
ollama serve          # leave this running in its own terminal
```

Then pull the model. Every LLM baseline, the LLM judge page and every
script use `qwen2.5:14b` and nothing else — there is no model to choose. It is
set in one place, `MODEL` in `scripts/ollama_ctx.py`.

```bash
ollama pull qwen2.5:14b     # ~9 GB download, ~9.5 GB VRAM when resident
ollama list                 # confirm it is there
curl -s localhost:11434/api/tags   # confirm the server answers
```

On a GPU with less than ~10 GB of VRAM, Ollama spills part of the model to
system RAM: it still runs, only slower.

### 6. Build the vector index

`chroma_db/` is regenerable and therefore gitignored, so a fresh clone has no
index at all. Two collections have to be built, and both need the
`all-MiniLM-L6-v2` sentence-transformer, which downloads from Hugging Face on
first use (~90 MB, needs internet once):

```bash
python scripts/setup_vector_db.py     # -> bank_policies   (the singh baseline)
python scripts/build_index.py         # -> scam_patterns   (webrag + hybrid)
```

`build_index.py` reads `knowledge/scam_patterns.json`, which ships with the
repo (20 harvested patterns), so this step needs no API key. Check it:

```bash
python scripts/build_index.py --test   # rebuild, then show which hits pass the gate
```

Skip this step only if you are running `length`, `bow`, `llm_only` or `bert`, which
retrieve nothing.

### 7. Optional — the Tavily API key

Only `harvest_patterns.py` (refreshing the web knowledge base from live search)
needs this. Everything else, including running the `webrag` baseline against
the KB that ships with the repo, works without it.

```bash
cp .env.example .env
# then edit .env:
#   TAVILY_API_KEY=tvly-...
```

Get a free key at [tavily.com](https://tavily.com). `.env` is gitignored.

### 8. Smoke test

```bash
./run_all.sh --dataset datasets/scambait_synthetic_196.csv \
             --baseline llm_only --limit 5
```

Five calls, one system. If that prints a results table, the install is good.

---

## First run

```bash
./web_ui.sh          # browser at http://localhost:8000
# or
./run_all.sh         # the same thing as five terminal questions
```

Results land in `results/logs/run_<stamp>/` (one log per baseline) and
`results/*.csv` (one row per call). Every LLM system also records the reason it
gave for each call, in a `<system>_why` column next to its verdict — the
Per-call tab shows them, and the checkbox above the table hides them again when
the width gets in the way.

The hybrid also scores every call from 0 (certainly legitimate) to 100
(certainly a scam) and calls it a scam at 50 or over. That score is saved in
a `<system>_pct` column beside the verdict (Web-RAG's novelty score goes in
`webrag_novelty`, see [7a](#7a-web-rag-the-plain-judge-each-call-scored-by-novelty)),
and the run's **Scores** tab
plots it: one row per outcome (scam flagged, scam missed, legit flagged, legit
cleared), one dot per call, the mistakes in orange, the threshold as a dashed
line. Under the plot it says which 10-point band most false positives and
false negatives fall in, how many are within 10 points of the threshold (near
misses rather than confident mistakes), and gives the counts band by band. The
run log prints the same table. Hover a stack of dots to see which calls they
are. The tab reads `results/combined_results_<n>.csv`, which the next run over
a dataset of the same size overwrites, so look at it before re-running.

---

## A. Browser UI

Everything `run_all.sh` does, as a form — plus four pages that put one call to
one model: a fine-tuned BERT, a bag of words, a length threshold, or the local
LLM. Each of the four fits on a dataset, keeps what it fitted in `models/`,
and scores itself on held-out calls. The MCQ ontology page walks a call
through a tree of questions, and the Files page lets you browse and read the
project's files.

```bash
./web_ui.sh                   # http://localhost:8000, ctrl-c to stop
./web_ui.sh --tmux            # detached: survives an SSH disconnect
./web_ui.sh --port 8080       # somewhere else
./web_ui.sh --local           # this machine only (then forward the port)
```

It binds every interface, so another machine on the same network can open it
directly — the startup banner prints the address to use:

```
scam-detection UI
  here:           http://localhost:8000
  other machines: http://192.168.1.42:8000
```

> **The page has no password in front of it.** Anyone who can reach the port
> can start and stop runs on this box and read every transcript. On an
> untrusted network use `--local` and tunnel in yourself instead:
>
> ```bash
> ssh -L 8000:localhost:8000 user@host
> ```

To open it from outside the network, run it with `--local` behind a tunnel
that runs as a service of its own (`cloudflared` pointed at
`http://localhost:8000`, say), and put a login in front of that tunnel, since
the page has none. `web_ui.sh` neither starts nor stops the tunnel.

Runs started from the page are detached from the server, so closing the
browser, dropping the SSH link, or restarting the server does not stop them —
reopen the URL and the run is still there. Pick a run under **Recent runs** to
get its Output, Results, Per-call predictions and the per-baseline Step logs.

### Start, stop and check

The usual way to run it on the GPU machine: detached, this machine only, with
a tunnel in front. From the project folder on that machine:

```bash
./web_ui.sh --local --tmux        # start
curl -s -o /dev/null -w "%{http_code}\n" http://localhost:8000   # 200 once it is up
tail -f results/logs/web_ui.log   # watch its output (ctrl-c stops watching, not the UI)
tmux attach -t scam_ui            # its terminal: ctrl-b then d to leave, ctrl-c stops it
tmux kill-session -t scam_ui      # stop (or Stop server in the page)
```

To restart, stop it and start it again. Stopping the UI never stops a run that
is already going; it is still under **Recent runs** when the UI comes back.

If it does not come up:

- **`curl` prints `000`** — give it a few seconds after starting. If it stays
  at `000`, the server did not start, and the reason is at the end of its log:
  `tail -20 results/logs/web_ui.log`.
- **`session scam_ui already exists`** — an earlier copy is still running.
  Stop it with `tmux kill-session -t scam_ui` and start again.
- **`port 8000 is already in use`** — the message names what holds the port
  and how to stop it. If it cannot say, `ss -ltnp | grep :8000` shows it and
  `fuser -k 8000/tcp` stops it.

The tunnel is a service of its own (`cloudflared`, installed with
`sudo cloudflared service install <token>`), so it starts on boot, and
stopping or restarting the UI leaves it alone. While the UI is stopped, the
public address answers with Cloudflare's 502 error page.

```bash
systemctl is-active cloudflared                    # "active" when the tunnel is up
sudo systemctl restart cloudflared                 # restart the tunnel
sudo journalctl -u cloudflared -n 30 --no-pager    # its recent log
sudo systemctl stop cloudflared                    # take it offline, until the next boot
```

### Update and Stop server

Two buttons at the right of the header, with the running commit beside them.

**Update** runs `git pull --ff-only` in the project and, if anything new came
in, restarts the server into it — the page reloads itself when the new server
answers. The restart happens inside the same process, so the terminal or
`--tmux` session the UI runs in carries on as before. It is refused,
with the reason, while a run is going (bash reads `run_all.sh` as it executes,
so replacing it under a live run can break that run) or when the pull cannot
fast-forward (local edits, say) — in both cases nothing is changed. One file
it cannot reload is `web_ui.sh` itself; if an update changes it, the page says
so, and it takes effect the next time you start the UI from the terminal.

**Stop server** stops the UI: the server exits, and a `--tmux` session ends
with it. Runs already going carry on and finish on their own. Start it again
from the terminal.

Neither is behind a password, the same as the rest of the page: anyone who
can open the page can press them.

### Results tab

A run of every baseline takes an afternoon. The **Results** tab at the top of
the Benchmark page lets the table be built one baseline at a time instead.

Every benchmark run that finishes is recorded in `results/ledger.jsonl`, one
line per baseline: accuracy, precision, recall, F1, the confusion counts, and
— when the content-deletion test was on — stripped accuracy and trusted
accuracy. Pick a dataset from the dropdown and the tab shows one row per
baseline: its latest run over the whole dataset, how many runs it has, and
the spread between them if they disagree. "all runs" opens that baseline's
history; "remove" hides one result without touching the run itself.

The ledger is kept outside `results/logs/` on purpose: deleting a run from
Recent runs removes its logs, and the number it produced should not go with
them. A pilot run on `--limit` is recorded too, marked **pilot**, and only
stands in for a baseline that has no full run yet.

The per-run table that used to be the Results tab is now called **Table**.

### Web-RAG knowledge base panel

Under the Run button, **Web-RAG knowledge base** does what
[section C.6](#6-refresh-the-web-rag-knowledge-base) does by hand:
`harvest_patterns.py` refreshes `knowledge/scam_patterns.json`, then
`build_index.py` re-embeds it into `chroma_db`, which is what the `webrag`
baseline retrieves from. The line above the picker is the current state —
patterns in the JSON, vectors in the index, and the date of the last harvest —
and it turns amber when the two counts disagree, i.e. the index needs
rebuilding. Five options:

| Option | What it does |
| --- | --- |
| Harvest the web, then rebuild the index | the weekly refresh |
| Harvest ignoring the cache, then rebuild | re-fetches every seed query |
| Rebuild the index only | no web calls, no LLM |
| Dry run — show the plan | stops before any network call |
| Stats only | what the KB already holds |

Harvesting needs `TAVILY_API_KEY` in `.env` and Ollama up; the last two options
need neither and can be used while a benchmark is running. The others take the
same lock a benchmark does — the index cannot be rebuilt underneath a run that
is reading it. The update streams into the same Output pane and lands in
"Recent runs" like any other run.

### BERT page

The second tab in the header. It does two things `run_all.sh` has no mode for:
fine-tune a BERT and *keep* the checkpoint, then put a transcript to that
checkpoint and get back the probability that the call is a scam.
`scripts/bert_classify.py` does the work and can be used on its own
([section C.9](#9-train-a-bert-and-classify-one-call-with-it)).

**Train a model** (left) is `bert_baseline.py`'s training loop pointed at the
whole dataset rather than at k folds, saving to `models/<name>/` with a
`meta.json` recording the dataset, the hyperparameters and a stratified
holdout score. `models/` is gitignored — each checkpoint is a few hundred MB.
The run is detached and logged exactly like a benchmark run, streams into the
**Training output** tab, and appears under *Recent runs* on the other page. It
takes the same lock a benchmark does, so it cannot start while one is going.

**Classify** (right) puts one call to the selected checkpoint. Paste a
transcript, or pull one out of a dataset by row.

The number it gives is `prob_scam` — the binary head, which is the one thing
training directly fits. Nothing on this page is inferred, weighted or scored
on top of it.

**Why the call is read in windows.** BERT takes 512 tokens at most and these
checkpoints are trained at 256 — about 180 words. Calls in
`scamai_hard_307_ordered.csv` run past ten thousand. Handing the whole
transcript to the tokenizer scores its opening and silently drops the rest,
which on a long call means judging it by the hellos — the same failure the
Ollama context window had ([the context window](#the-context-window)). So the
transcript is cut into overlapping windows of the size training used, every
window is scored, and the call takes either the strongest window or the
average:

| | |
| --- | --- |
| **strongest** | a scam signal anywhere is a scam signal — suits calls that are mostly small talk around one telling exchange |
| **average** | steadier, but dilutes that exchange in a long friendly call |

Both are shown whichever you pick, next to **first window** — what a single
truncated read would have said. When the three disagree, the disagreement is
the finding, and the page says so. Under *every window* is the score of each
one, so you can see where in the call the signal is.

**Strip the tone tags** (under *How the call is read*) takes `[curious]`,
`[long pause]` and the rest out before scoring. It is off by default and it is
an experiment, not a correction: training read those tags, so a checkpoint
asked about text without them is being asked about text of a kind it never
saw. Worth one run each way — in `scamai_full_1000.csv`, `[satisfied]` sits on
54.8% of legitimate calls and 31.0% of scams, so a score that moves a lot here
was partly reading the annotation style rather than the call.

**The holdout number beside a trained model is not a result.** It is a
stratified slice of that model's own training file. On
`scambait_bank_422.csv` a checkpoint reaches 100%, because the scam side is
YouTube scam-baiting and the legitimate side is the HarperValleyBank corpus —
separable on recording pipeline alone. Compare against the bag-of-words
baseline on the Benchmark page before believing any of it.

Scoring happens on the CPU unless *score on the GPU* is ticked, so the page
stays usable while a benchmark run has the VRAM. The checkpoint is held in
memory between calls and let go after ten idle minutes, or when you press
*unload it*.

### Bag of words page

The third tab, and the control the other two are measured against. Same shape
as the BERT page on purpose: fit a model on a dataset, keep it, put a
transcript to it, get a probability. `scripts/bow_classify.py` does the work
([section C.11](#11-fit-a-bag-of-words-model-and-classify-one-call)).

Under it is TF-IDF over word unigrams and bigrams into a logistic regression —
the same vectoriser and classifier the `bow` baseline cross-validates on the
Benchmark page. No embeddings, no attention, no GPU. It fits in about a
second.

Two differences from the BERT page matter when reading them side by side:

- **It reads the whole call.** BERT takes 512 tokens, so that page scores a
  long transcript in windows. TF-IDF has no length limit — every word is
  counted. On a long call the two pages are not being asked the same
  question, and this is the one that saw all of it.
- **It can be read back exactly.** A linear model over TF-IDF decomposes: the
  score is the intercept plus, for every term in the call, its TF-IDF weight
  times its coefficient. The terms under a verdict are those products, largest
  first, and they sum to the score shown. That is arithmetic, not a story told
  about the model afterwards — and it is what BERT cannot give you.

**Read the terms, not the accuracy.** On `scambait_bank_422.csv` this reaches
**100% held out in 0.06 seconds** — the same score a fine-tuned BERT takes 63
seconds on a GPU to reach. The terms doing the work on a real scam call from
that set are:

| Towards scam | Towards legitimate |
| --- | --- |
| `computer` +0.110 | `is` −0.047 |
| `so` +0.060 | `what` −0.028 |
| `tell` +0.060 | `can` −0.028 |
| `me` +0.059 | `hello` −0.023 |
| `yes` +0.047 | `company` −0.019 |

Those are function words and discourse markers. The two halves of that dataset
come from different recording pipelines — YouTube scam-baiting and the
HarperValleyBank corpus — and this is what separating on transcription style
looks like from the inside. When this page scores near BERT, neither number is
evidence about understanding scams, and this page shows you why in a way the
other cannot.

### Length only page

The fourth tab, and the floor. Count the words in the transcript, compare the
count to one number, call it. Nothing in the call is read — not a word, not an
entity, not a tone tag. `scripts/length_classify.py` does the work
([section C.12](#12-fit-a-length-threshold-and-classify-one-call)).

It is the `length` baseline from the Benchmark page, which is
`trivial_length` in `combined_evaluate.py`: *Fraud if the call is longer than
45 words*. It has a page of its own because **whatever BERT or the bag of
words beats this by is the whole of what those models are worth on that
dataset**, and on several of the datasets here the gap is smaller than the
write-up would like.

Three things the page is built to show:

- **"Fit" is a sweep, not learning.** There is one parameter, chosen by
  trying every threshold the fitting calls suggest and keeping the
  best-scoring one. That overfits a single number to a single dataset without
  complaint, so the fitting output lists the runner-up thresholds and says out
  loud when the curve is flat — on `everything_7013.csv`, 209 of 3,896
  thresholds come within a point of the winner, which means the exact number
  is meaningless. Tick **pin the threshold** to skip fitting entirely and use
  the benchmark's own 45.
- **The direction is not a given.** "Scams are longer" is an assumption about
  a corpus, not a fact about scams, and the sweep tests both ways round. See
  the table below — on two of these datasets it points the other way.
- **No probability is invented.** A threshold cannot say how confident it is.
  In place of one the page shows a fact about the fitting set: the share of
  fitting calls on this side of the line that really were scams. Move the
  threshold on the classify form and that share moves with it. When the share
  contradicts the verdict, the page says so instead of dressing the number up.

What a fitted threshold actually gets, holdout, alongside what always
answering the same thing gets:

| Dataset | Fitted rule | Holdout acc | Best constant answer |
| --- | --- | --- | --- |
| `zhi_english_646.csv` | longer than 34 words | **85.4%** | 50.0% |
| `scambait_bank_422.csv` | longer than 130 words | **71.8%** | 50.6% |
| `everything_7013.csv` | **shorter** than 726 words | **69.8%** | 60.7% |
| `scamai_full_1000.csv` | **shorter** than 3,574 words | **64.5%** | 50.0% |

Two results in that table are worth carrying into the write-up:

1. On `scamai_full_1000.csv` and `everything_7013.csv` the scam calls are the
   **shorter** ones. `trivial_length`'s rule points the wrong way on both, so
   the number the Benchmark page reports for `length` there is worse than the
   same threshold read backwards.
2. On `scambait_bank_422.csv`, `trivial_length`'s threshold of 45 calls
   **every single call a scam** — the shortest call in that set is longer than
   45 words — so its 49.4% there is the always-scam rate and nothing else. The
   fitting output prints a note when this happens.

And for the comparison the page exists to make: on `scambait_bank_422.csv`,
counting the words gets 71.8% from a model that is one integer. BERT and the
bag of words both get 100% on the same split. The distance between 50% and 72%
is what counting bought; the distance between 72% and 100% is what reading
bought.

### LLM judge page

The last tab, and the simplest thing in the project. Paste a transcript (or
load a row from a dataset with the picker at the top), press **Ask the
model**, and the local LLM says whether it is a scam and gives its reason. No
retrieval, no ontology, no fine-tuned anything.

With **None** picked under *Fitted prompts* it is exactly that and nothing
else; with a fitted prompt picked it is that plus worked examples out of a
dataset — see *Fitting a prompt* below.

It is the `llm_only` control from the Benchmark page asked one call at a time,
and it shares the benchmark's prompt and verdict parser — so the answer on
this page is the answer that would have been recorded there for that call.
`scripts/llm_judge.py` does the work
([section C.10](#10-ask-the-llm-about-one-call)).

There is no model menu: the page always asks `qwen2.5:14b`, the same model
every benchmark run uses, and says so if Ollama has not pulled it. Ollama
holds the model, not the server, so there is nothing to load or unload
here.

**Fitting a prompt.** The left-hand panel fits a prompt on a dataset, keeps
it in `models/<name>/`, and lets you pick it from a list — the same shape as
the other three pages. `scripts/llm_fit.py` does the work
([section C.13](#13-fit-a-prompt-for-the-llm)).

**It does not fine-tune anything.** The weights Ollama is holding do not move,
and nothing in this project can move them. A fitted prompt is text prepended
to every question, made of up to three parts:

| Part | What it is |
| --- | --- |
| worked examples | *k* calls from the fitting split with their real answers attached, balanced between the classes and excerpted — a median call in some of these sets is 5,000 tokens and four whole ones would crowd out the call being judged |
| rubric | what the model itself writes when shown those examples and asked what separates the two classes. One extra call at fit time, then a fixed piece of text |
| standing instructions | the box below, carried into the profile so a correction survives a page reload |

That is in-context learning, and it is the only kind of training a frozen
local model can be given from a web page. The other three pages train a model;
this one writes a better question. The page will not call those the same
thing.

**The fit scores everything twice.** A longer prompt always *feels* like an
improvement and often is not, so fitting runs the held-out calls through the
fitted prompt *and* through the bare one, in the same order, and reports the
difference. If the fitted prompt did not beat the control it has cost context
window and bought nothing, and the run says so in those words rather than
reporting a number that looks fine on its own. That costs two LLM calls per
held-out call, so the form shows the bill before you press Fit.

**Where the parts sit, and why it matters.** Ollama truncates an overlong
prompt from the *front*, so the order is worst-to-best: worked examples,
rubric, transcript, then the rules and answer format. A fitted prompt that
overflows loses its examples first and decays into the control, rather than
into a headless wall of transcript with no question attached. The fit counts
how many held-out prompts this happened to, and the answer card says when it
happened to the call on screen.

**Standing instructions.** The second box under the transcript is where a
correction goes when the model gets one wrong — *"a bank asking for the last
four digits of a card is normal here"* — and it is sent with every question
from then on, fenced off from the transcript so the model reads it as a rule
rather than as something the caller said. The fencing is the point: a
transcript is full of people telling each other what to do, and a model that
cannot tell an instruction from the call it is reading will start taking
orders from the caller.

On its own it is not stored: the text goes into the prompt, every time, so the
box *is* the model's whole memory and closing the page empties it. Tick *carry
the standing instructions in* when fitting to make them part of a saved prompt
instead. A verdict reached under instructions or a fitted prompt comes back
flagged and is called out on the page, because at that point it is no
longer the `llm_only` control — with the box empty the prompt is byte for byte
what `combined_evaluate.py` sends, and with it filled it is not.

Two things the page shows that the benchmark does not:

- **The prompt size, before you ask.** Ollama drops the *front* of a prompt
  that overflows the context window — the instructions go first — and what
  comes back then reads like a bad model rather than a bad setting. The word
  and token count sits under the box and turns red when a transcript is over
  the window.
- **Unreadable answers, as unreadable.** When neither the first reply nor the
  one-word retry can be parsed, the benchmark has to score something and
  settles for Normal. Here it says so, because on a single call "Normal"
  should not sometimes mean "the model did not answer".

### MCQ ontology page

The classifier after the LLM judge, and the `mcq` baseline from the Benchmark
page, one call at a time (see *On the Benchmark page* below). It starts from a JSON file in `knowledge/` (picked
under *Ontology* on the left; `mcq_ontology.json` by default) that holds a
**tree of multiple-choice questions**:
- **The root question** asks what the call is mainly about: 15 subjects (bank
  account, tech support, government, delivery, order or refund, bill or
  subscription, utility, prize, insurance or health, sales, loan or debt,
  investment, family or personal, wrong number, something else). It does not
  decide the verdict, because scam and legitimate calls occur under every
  subject.
- **Common questions** (7) are asked of every call: recorded message or live
  person, how the call came about, which details are asked for, whether the
  person is asked to pay or move money, remote access, whether the caller can
  be checked, and pressure.
- **Subject questions** are asked of calls on that subject, such as what a
  "bank" caller wants done with the money.
- **Follow-ups** are asked only when the option that opens them is chosen,
  such as what an ID number is for, once the caller has asked for one. When
  the person is asked to pay or move money, two follow-ups ask how (gift
  cards, crypto, cash, a bank transfer, ...) and what the money is for (a
  "security deposit" that will be given back, a fine to stop an arrest,
  keeping it safe, a release fee, ...). A bank transfer then asks what kind
  of account the money goes into: one the caller gives on the call (a
  "safe", "secure" or government account), the person's own accounts, or the
  organisation's own account from a bill or its website. In the same way,
  whether the call says anything about checking the caller is asked first,
  and how only after a yes. Whether the caller is a live person or a recorded
  message is asked first, and what the message asks only after "recorded".
  How the call came about is asked in two steps: who rang whom first, a
  recorded question that scores nothing by itself, then why the caller says
  they are calling when the caller rang, or where the person got the number
  when the person rang. A greeting and a name alone answer neither, so a call
  that says nothing more scores 0 there.

The questions are asked in a nested order. The subject is asked first, then
the questions in the order of that subject's `ask` list. A bank call is asked
who the caller says they are first, then about urgency, then whether the
money is to go to a new or different account, then the other common
questions. A tech support call is asked who the caller says they are, then
what problem the call is about, then urgency. A follow-up comes straight
after the answer that opens it. Every subject starts with who the caller
says they are (where it has that question), then urgency, then its own
scored questions, then the remaining common questions, then any other
recorded questions. Edit an `ask` list to change the
order: it names the subject's own question ids, and common questions as
`common/<id>`.

**Money is asked about once.** Government, delivery, and insurance calls ask
"What does the caller ask the person to do?". There, the answer "pay money,
or move or transfer it" opens the same money questions: how, into what kind
of account, and what for. Those three subjects list `common/payment_asked`
under `"skip"`, so the separate "Is the person asked to pay or move money?"
is not asked as well, and the same money is not counted twice. A `skip`
list may name only common questions, and none that its `ask` list names.

Every option has a **value** from -1 to 1: positive points toward scam,
negative toward legitimate. *Not stated* and every option of a `recorded`
question score 0. A recorded question, such as who the caller says they are,
is kept to explain the verdict. The call's **score** is the sum of the values
of the options chosen. **Above 0 is scam, below 0 legitimate, and exactly 0
neutral.** When a dataset is scored, neutral counts as not scam. The 67
questions and their values are in the file.

**Classify** walks the transcript through the tree, one request per question
(about a dozen per call), with no retrieval. The model answers one letter.
With *Require a quote* ticked, it also copies a few words from the transcript
that support the answer. An answer whose quote is not in the transcript counts
as Not stated. Options marked `absence` ("no payment") need no quote. For
details and payment, the absence option says the call must be shown to its
end, and for payment it comes after Not stated. Without that, a short clip
was read as "no payment". Ollama's repeat penalty is turned off for these
requests. With it on, the letter the model wrote could differ from the one
its logprobs picked, so the quote backed one answer and the score counted
another.
The result shows:
- the verdict and the score,
- the path the call took through the tree. It starts at the chosen subject,
  then shows each question asked, in order, with all its options and their
  values. The chosen answer is marked ✓, with the probability on it, the score
  so far and the quote, and the other options sit dimmed beneath it.
  Follow-ups are nested under the answer that opened them. Questions that
  were not asked are not shown.

There is no retrieval and no learned knowledge. The model sees the
transcript, one question and its options, and a few fixed rules, and nothing
else. The rules are: choose the first option that fits, quote the transcript,
and pick an absence option only when that part of the call is covered.

**The file is only the questionnaire.** The root `prompt` and its `options`
(the subjects) come first. Each subject has an `ask` order, an optional
`skip` list, and its `questions`, and the `common_questions` follow. Every question has an `id`, a
`prompt` and its options, and is marked `"role": "recorded"` where it scores
0. Every option has an `id`, a `text` and a `value`, is marked
`"absence": true` where that applies, and may carry `follow_up` questions.
There are no descriptions or evidence in it. Its values are hand-set
starting points, and only training changes them.

**Hints.** A question may also carry a `"hint"`: a sentence or two for the
model on what counts and what does not. For example, a caller saying their
own name or company is not a way to check them. The hint goes into that
question's prompt, after the options, as "About this question: …". The
*Question tree* tab shows it, folded, under its question. You can change it
there with ✎ Edit (see below) or in *Edit the JSON*.
Hints sit on the questions the model misread: the recorded-message question,
how the call came about, sensitive details, whether money is asked for, how it
would move and into what kind of account (in every copy), what the caller asks
the person to do, remote access, both verification questions, what the caller
says about a bill, what a government caller says, what an insurance call is
about, what a loan caller promises, an investment's returns and withdrawals,
what a prize costs, and what the caller wants for an unexpected parcel. A hint
says what the options that get mixed up mean, and what they do not cover.
They are written in general terms, not from any one call.
Training keeps hints but does not write them, so options it adds have none.

To see whether hints help, score the same held-out dataset twice: once as
usual, and once with *Use the questions' hints* unticked (`--no-hints` on
the command line). A run without hints is labelled "(no hints)" on the
Results tab. Judge hints on a dataset they were not written from, or the
comparison flatters them.

**Personalisation: the same words, a different label.** The same call can be
normal in one country and a scam in another, because the law there makes the
caller's claim untrue. Take a courier calling about import tax on a pair of
shoes worth 80, to be paid on its website before delivery. In Ireland that is
legitimate: since 1 July 2021, VAT is due on all goods from outside the EU,
whatever their value. In New Zealand it can only be a scam: duty and GST are
collected at the border only on parcels worth over NZ$1,000. Nothing in the
call is a usual red flag, and where the person lives is not in the
transcript.

The *Personalisation* box above *Classify this call* has one choice, **Who it
is for**: a profile (see *Profiles* below). **The person lives in** under it
shows that profile's country, greyed out: it comes from the profile, and
changes only when the profile is changed on the Profiles tab. With no
profile it reads *no country* and the words alone decide. The country's law
and its source show under it. A loaded dataset row's `country` is shown
beside the row, but does not change it.

With a country in use, the call is classified as usual. Then the country's
own questions are put to it, one request each, and only the ones a rule that
can still hold needs: whether a tax, duty or customs charge must be paid
before delivery, how the caller wants it paid and, in New Zealand, what the
parcel is and what it is worth. A call with no such charge is asked one
question; once the first rule that can still hold does hold, nothing more is
asked. A **For this person** card shows the label, the rule that decided it,
the advice, what the words alone said, and the answers it rests on. The two
files that ship (a charge before delivery in every row):

| Country | The parcel, and how the charge is paid | Label |
|------|----------|-------|
| Ireland | card or bank details given during the call | scam: An Post never takes them by phone |
| Ireland | on the courier's own website, at a post office, or on delivery | legitimate: VAT, and a 3 euro duty per item on parcels up to 150 euro, are due |
| Ireland | a link or number the caller gives, or not stated | unsure: pay only on the courier's own website |
| New Zealand | worth NZ$1,000 or less, however paid | scam: the tax doesn't exist. Don't pay |
| New Zealand | any, paid by card or bank details given during the call | scam: Customs doesn't phone about money owed |
| New Zealand | worth over NZ$1,000, or alcohol or tobacco, paid on the courier's own website | legitimate: duty and GST are collected |
| New Zealand | worth over NZ$1,000, or alcohol or tobacco, paid through the caller's link, or not stated | unsure: pay only on the courier's own website |
| New Zealand | of no stated value | unsure: check what you paid |

A rule that labels a call legitimate overrides the words, so each one also
checks how the charge is paid: the real charge is never taken by card over
the phone. When no rule fits, such as a call with no charge in it, the
verdict from the words stands. The laws are as checked against Revenue, An
Post and the New Zealand Customs Service (November 2026). Laws change, so a file is right only for the date it was
checked. In the US, for example, parcels worth $800 or less came in
duty-free until that exemption was suspended on 29 August 2025.

A country file is short:

```json
{"name": "New Zealand", "law": "Duty and GST are only collected ...", "source": "New Zealand Customs Service",
 "questions": [{"id": "parcel", "prompt": "What is in the parcel, and what is it worth?",
                "options": [{"id": "up_to_1000", "text": "Worth 1,000 New Zealand dollars or less"},
                            {"id": "not_mentioned", "text": "Not stated"}]}],
 "rules": [{"if": {"parcel": ["up_to_1000"]}, "label": "scam", "why": "...", "advice": "..."}]}
```

- `questions`: written like the ontology's, without values.
- `rules`: each has an `if`, which maps question ids to the answers they
  accept, and a `label`: `scam`, `legit` or `unsure`. It also has a `why` and
  an optional `advice`. The first rule whose every condition holds decides.
- `applies_to` (optional): the subjects (root option ids) the rules are for.
  A call on another subject is not asked the country's questions.

Add a country by saving another file in `knowledge/countries/`. On the next
page load it is in the *Lives in* list of the Profiles form: to use it on the
Classify tab, make or change a profile that lives there. On the command line:
`python scripts/mcq_ontology.py ask --text "…" --country "New Zealand"`.

The same call, labelled for each country, is in
`datasets/personalisation_2.csv`. Its `country` column says which country
each row's label is for. It is shown when a row is loaded, but the profile's
country is the one used, so classify each row for a profile in that country.

**Profiles: who the call is for.** A profile is a person: a name, where they
live, and facts about them that can change a verdict. Make one on the
**Profiles** tab: give a name, pick a country (or none), and answer the
facts. Then pick it under **Who it is for** on the Classify tab: its country
is the one used, shown under *The person lives in* and not chosen there. The
call is then labelled for that person by their country's rules and by the
rules their facts make apply. Three facts ship:

| Fact | When it decides |
|------|-----------------|
| **Bank**, typed in, such as `ANZ` | A bank call from a bank that is not theirs is a scam: another bank holds no account of theirs. |
| **Expecting a parcel**, yes or no | When they are not expecting one, a charge or details to release a parcel is a scam. |
| **Close family and friends**, typed in, such as `Mum, Dad, Sam (brother)` | A family call that asks for money is a scam when the caller is not on the list, and unsure when they are: anyone can give a name, so the advice is to ring back on the saved number. |

A fact's rule asks the call only the questions it needs, and only on the
subjects it is for: a bank call for someone with a bank, a delivery call for
someone not expecting a parcel. The questions name the person's facts, as
in "Which bank does the caller say they are calling from? The person banks
with ANZ." When the country and the facts both decide, the more careful
label wins: scam, then unsure, then legitimate. The **For this person** card
says which decided, and what the other said. A fact left unset, such as no
bank, makes no rule apply.

On **Score a dataset**, pick a profile under **For** to label every call for
that person, the way Classify labels one: by their country's rules and their
facts. A row's own `country` column is not read: the profile's country is
used for every call. *Unsure* counts as scam there, since its advice is to
check before paying.
The per-call CSV adds `personal`, `decided_by`, `country` and
`personal_why` columns. Its `personal_why` and `reason` give the deciding
rule in its own words, with `{name}` and the facts left unfilled, and the run
is named after the profile's file, as "… · profile_1", on the Results tab:
the CSVs and the results ledger may be committed, so the person's name and
bank are kept out of them. The score card says which profile a run was for,
and how many calls the country's rules, the person's facts and the words
alone decided. On the command line, `--profile` takes a profile's name, file name or
path: `python scripts/mcq_ontology.py ask --text "…" --profile Alex`, or
`evaluate --csv … --profile Alex`.

Profiles are saved in `knowledge/profiles/profile_<n>.json`, which git
leaves alone: they are about real people, and an Update never touches them.
The file name is a number, not the person's name, since runs are named after
it. Two
profiles cannot share a name. A profile that stops loading, say because its
country's file was removed, stays on the Profiles tab with the reason, to be
changed or deleted, and is not offered until it is fixed. `--profile` finds a
profile by its name first, then by its file name. The
facts a profile can hold, the questions they raise and their rules are in
`knowledge/personal_facts.json`, written like a country file:

```json
{"facts": [{"id": "bank", "label": "Bank", "kind": "text", "prompt": "Which bank does the person use?"},
           {"id": "expecting_parcel", "label": "Expecting a parcel", "prompt": "Is the person expecting a parcel or a delivery?",
            "options": [{"id": "yes", "text": "Yes"}, {"id": "no", "text": "No"}]}],
 "questions": [{"id": "caller_bank", "prompt": "Which bank does the caller say they are calling from?", "options": [...]}],
 "rules": [{"facts": {"bank": "*"}, "if": {"caller_bank": ["other_bank"]}, "applies_to": ["bank_account"],
            "label": "scam", "why": "{name} banks with {bank}. ...", "advice": "..."}]}
```

- `facts`: what the profile form asks. A fact has options, or `"kind":
  "text"` for one typed in.
- A rule's `facts` holds only for a profile with those values; `"*"` means
  any value given. Its `if` is answered by the call, as in a country file.
  `applies_to` names the subjects it is for, and `{name}`, `{bank}` and so on
  in any text are filled from the profile.
- A country's rules can name facts too, with the same `"facts": {...}`.

**Your own question about this call** sits under it, in the Ask tab. Type
any question about the loaded transcript:
- **With options:** list them in the question, as `A) … B) …`, one per line
  (`1.` and `-` work too), or `options: very / a little / not at all`. The
  model picks one, and you see its probability on each option, as with the
  ontology's questions.
- **Without options:** the model answers in its own words, from the
  transcript and, where the transcript does not say, from what it knows.

A hint under the box says which of the two the question will be. Answers
stack newest first, so you can ask several questions about one call and
compare. The same is on the command line:
`python scripts/mcq_ontology.py question --text "…" --question "Who is calling? A) a bank B) not said"`.

**Training a question on a dataset.** Open *Train this question on a
dataset* under the question box, pick a dataset, and press Train. Training
takes three steps:
1. The model answers your question in a few words for a balanced sample of
   the dataset's calls, half scam and half not (20 by default, seed 42).
2. The model groups those answers into a few options (at most 6 by default).
3. Each sampled call goes back to the model as a multiple choice over those
   options. This counts how many scam and how many legitimate calls land on
   each option.

The question, its options and the counts are saved to
`knowledge/questions/<name>.json`, along with the answers the options were
made from. If your question already lists its own options, training keeps
them and only does step 3.

Pick the file under *Saved question* to see its options and counts. Ask then
reads the options from that file, so the question stays multiple choice with
the same options every time. Each option in the answer shows its training
counts. Under the answer, a line gives the share of training calls that were
scams, weighted by the model's probability on each option. Editing the text
switches back to asking the question as typed. Training runs in the
background like any other run (2 × calls + 1 requests), and it waits while
another run is using the model. On the command line:
`python scripts/mcq_ontology.py train-question --csv datasets/huggingface_1600.csv --question "What does the caller ask for?" --out knowledge/questions/asks.json`,
then `python scripts/mcq_ontology.py question --saved knowledge/questions/asks.json --text "…"`.

The other tabs:
- **Score a dataset:** the shared run below, about a dozen requests per call.
  Its card adds a table of which subject the scam and legitimate calls were
  routed to, and how many scored exactly 0. Pick a profile under *For* to
  label each call for that person (see *Profiles* above).
- **Profiles:** the people calls can be labelled for, made, changed and
  deleted here (see *Profiles* above).
- **Question tree:** a picture of the file. Pick a subject to see the
  questions its calls are asked, in order: each question's options with their
  values, red for scam and green for legitimate, and follow-ups branching off
  the option that opens them. It ends with the range this path can score.
  It follows the editor as you type, labelled as unsaved, once the JSON
  parses, and is redrawn from the file when you save. Each question's hint
  is shown folded under it.

  **Editing on the tree.** Tick *Edit questions* and a ✎ Edit appears on
  every question and on the root question. It opens a form over the page
  with:
  - the question's wording and its hint;
  - whether it is *recorded*: every option then scores 0 and needs no quote;
  - its options, each with its text, its value from -1 to 1 and whether it is
    an *absence* option. Options can be moved up or down, added or removed.

  An option keeps the follow-ups it opens wherever it is moved. A new option
  goes just before Not stated, and its id is made from its text unless you
  type one. On the root question you edit the subjects the same way, and a
  subject keeps its own questions and `ask` list. An older one-question file
  gets no pencils: edit it in *Edit the JSON*.

  Some questions appear in more than one place on purpose. The money
  questions, for example, are asked under several subjects. When a question
  has identical copies, the form offers to change them all at once, and does
  so unless you untick the box.

  **Apply** checks the question by the same rules as Save, then changes the
  editor's text, which you can see in *Edit the JSON*. Nothing is written
  until **Save**, at the top of the tab, so several questions can be edited
  and saved together. **Discard edits** goes back to the file as saved.
  Cancel or Escape closes the form, and asks first if you changed anything.
  The page also asks before you leave it, or before another file replaces
  edits that are not saved. A training run that finishes while you have
  edits adds its file to the list but does not open it.
- **Edit the JSON:** the file itself. It is saved only if every question has
  an `id`, a `prompt` and 2–20 options, and every option an `id`, a `text`
  and a `value` from -1 to 1 (0 for `not_mentioned` and for recorded
  questions). It is never saved over `scam_ontology.json` or
  `scam_patterns.json`. Save edits under your own name: the shipped file is
  tracked by git. An older one-question file, with options that carry a
  verdict instead of a value, still loads: each verdict becomes +1 or -1 on
  the root question.
- **Train on a dataset** (left): starts from the ontology picked above and
  writes a new file, leaving the original as it is. It takes four steps:
  1. A balanced sample of calls (40 by default, half scam and half not, seed
     42) is walked through the tree.
  2. **New options.** For each scored question, the calls that answered Not
     stated are asked it openly, in a few words. When some of them have a
     real answer, the model proposes up to 2 new options (by default) that
     the existing options do not cover. Those calls are then asked the
     question again with the new options in.
  3. **New values.** Each option's value moves toward the labels of the calls
     that chose it, with the old value counting as a few calls' worth (the
     prior weight, 4 by default):
     `value = (prior × old + scam − legit) / (prior + scam + legit)`.
     When the sample is not balanced, each class counts as half. An option
     no call chose keeps its value. `not_mentioned`, recorded questions and
     the root's subjects stay at 0.
  4. Each question's options are put back in order, strongest scam sign
     first, because the model is told to choose the first option that fits.
     Not stated stays last, except that an option the file puts after it
     (such as "no payment") stays after it.

  The trained file is the questionnaire, with its new options and values,
  plus one line per training run. That line gives the dataset, calls, date,
  options added, values changed, and how many of the training calls it got
  right before and after. Those are the calls it learned from, so score a
  held-out set for a fair number. The run's log has the detail: each new
  option and the answers it came from, and each value before and after.
  Training a trained file adds a line. A run takes about 12 × calls requests, plus a few
  for new options. It runs in the background and waits while another run is
  using the model.

**Read the score with its source in mind.** Train on a training set and
score a held-out one. When the ontology was trained on the dataset being
scored, the score card says so. The content-deletion test is the other fair
read.

**On the Benchmark page.** Tick *MCQ ontology* and a box under the form says
how it runs: which ontology file, and whether each answer needs a quote and
the questions' hints are used. These are the three choices this page scores
with, and the box follows the file and the two switches picked here until it
is changed on the Benchmark page. A file saved or trained here is offered
there straight away. It never takes a profile or a country: a benchmark row
is the words alone, so it compares with the other baselines in the table.
The run's line under *Recent runs* and its row on the Results tab name the
file, with "(no hints)" or "(no quotes)" when one was off. A run from before
the box existed used `mcq_ontology.json` with both on. From the terminal:
`./run_all.sh -b mcq -l 0 --mcq-ontology knowledge/my_tree.json --mcq-no-hints`
(and `--mcq-no-quotes`).

### Files page

The project folder in the browser, **read only**. Click a folder to open it
and a file to read it, or type part of a name in *find a file by name* to
search the whole project. What is open is in the address bar
(`#files/knowledge/countries/ireland.json`), so a file can be bookmarked,
reloaded or linked. The country hint on the MCQ ontology page links to its
file this way.
- **Text files** (code, JSON, Markdown, logs) show with line numbers and an
  option to wrap lines. Only the first 1 MB is shown.
- **CSV files** show as a table, 50 rows a page, with the row count. *Show as
  text* gives the raw file.
- **Images** show as themselves. **Anything else**, and every file, can be
  downloaded.

The server can be public, and the page has no login, so some files are never
listed, searched or sent:
- hidden files and folders, such as `.env` with your API keys and `.git`;
- the virtualenv (`venv/`), `__pycache__` and `node_modules`;
- files named like keys or secrets (`*.pem`, `*.key`, `id_rsa`, anything with
  "secret" or "credential" in its name);
- anything outside the project folder, including through a symlink.

Nothing can be created, changed or deleted from this page. A downloaded
`.html` or `.svg` file is sent as a download, never shown as a page.
`python scripts/test_files_page.py` checks these rules offline.

### Scoring a whole dataset

Every one of the five model pages has a **Score a dataset** tab: pick a
dataset from the dropdown, press the button, and the model is put to every
call in it. What comes back is the confusion matrix and what falls out of it —
accuracy, precision, recall, F1, balanced accuracy, specificity — plus a
sample of the calls it got wrong and a per-call CSV in `results/`.

All of them go through `scripts/eval_common.py`, deliberately: confusion
matrices computed different ways could not be compared, and comparing them is
the only reason to have several pages.

**Batches: calls and skip.** *Calls* takes a balanced head: half scam, half
legitimate, in file order. *Skip* leaves out the calls an earlier batch of
that size took, split the same way. So calls 50 with skip 50 scores the next
50 calls after a 50-call score, and no call is in both. Skip 100 after two
such batches, and so on. A score with a skip is marked *pilot* on the Results
tab, and its row under *Earlier scores* says "after 50".

**Stopping and keeping scores.** While a score runs, a **Stop this run**
button sits under "Score every call". Stopping keeps the calls scored so far:
the run writes them out as a partial result. Its card and log say "stopped
after N of M calls", and every number is over those N.

Every score that finishes or is stopped is kept in two places:
- **On the tab:** an **Earlier scores** list under the log, which survives a
  reload. Click a row to open its card again.
- **In the results ledger** (`results/ledger.jsonl`): the Benchmark page's
  Results tab lists it as "<page> · scored", separate from the benchmark's
  cross-validated rows. A stopped score is marked and never stands as the
  summary row.

The run's own log stays in `results/logs/web/`, and its per-call CSV in
`results/`.

Three things the card shows that an accuracy on its own does not:

- **What answering the same thing every time would get.** Always-scam and
  never-scam are scored on the same calls and printed beside the result. On a
  set that is 61% legitimate, a model at 55% is *worse than a constant*, and
  that should not need working out. When the model fails to clear that floor
  the card says so in those words.
- **Which of three experiments this is.** The card names it, because they are
  not comparable and it is easy to read one as another:

  | | |
  | --- | --- |
  | same dataset | the model has read these calls — a memory test unless rows were held back |
  | a different one | a **transfer test**: how far what it learned on one corpus carries to another. Usually the number worth having, and usually much lower |
  | nothing recorded | an older model that did not save its dataset |

  **None of the three is the Benchmark page's figure.** That is k-fold
  cross-validation *within* one dataset — trained on part of it, scored on the
  rest, every call predicted by a model that never saw it. So 100% there and
  50% here is two experiments, not a disagreement.

  On `scambait_bank_422.csv` and its `_stripped` variant (52% of the words
  deleted and the text re-tokenised, leaving a 212-word function-word
  vocabulary), the pair reads:

  | | bag of words | BERT |
  | --- | --- | --- |
  | fit on stripped, scored on stripped | 98.8% | 100% |
  | fit on full, scored on stripped | **76.1%** | **50.2%** |

  Both keep recall 1.000 and lose specificity — they over-predict scam under
  the shift. BERT collapses to one class entirely, which is what a fine-tuned
  transformer does when the text stops looking like what it was trained on.
- **Which calls it got wrong.** Up to ten false positives, ten false negatives
  and ten unreadable answers, with the transcript excerpt and whatever the
  page can say about each (the probability, the word count, the model's own
  reason). An accuracy tells you how often a model is wrong; these tell you
  what it is wrong *about*, which is the part that goes in a write-up.

Unreadable LLM answers are counted separately and left **out** of the scores
rather than folded into "legitimate" — which is what would quietly turn every
one of them into a false negative and flatter recall.

The four differ only in what they cost and what they add:

| Page | Speed over 7,013 calls | Extra on the card |
| --- | --- | --- |
| Bag of words | a few seconds | — |
| Length only | under a second | what the same threshold pointing the *other* way would have scored |
| BERT | minutes on a GPU; long calls are scored in windows | — |
| LLM judge | **one generation per call** — hours. Set a limit | truncated-prompt count; scores under the fitted prompt picked on the left, or bare |

The LLM tab shows the number of generations and a time estimate before you
start it. Running it bare and then under a fitted prompt on the same calls is
how you find out whether the fitting helped on anything beyond its own
holdout.

Each run is detached and appears under **Recent runs** on the Benchmark page
like any other, so closing the browser does not stop it. Each also leaves a
`results/eval_<run id>.csv` behind — `results/*.csv` is deliberately not
gitignored in this project, so these accumulate and are worth clearing out
now and then.

---

### Public demo for readers of the paper

`./web_ui.sh --demo` starts a second, read-only server (`scripts/demo_ui.py`)
with four pages:

- **Try it yourself** - paste a call, or pick an example, and get the verdict
  and the reason from LLM-only (and ScamRAG, when its pattern store loads).
- **Run the two tests** - the content-deletion test (on Dialogue-1600) and the
  held-out test (on Support-200, with BoW trained on Zhi-628) on a small,
  balanced random sample of 10, 20 or 40 calls, with Length-only, BoW or
  LLM-only. It shows the measures next to the paper's values, and every call
  with its answer, its answer after deletion and its reason, filtered to the
  false alarms or the missed scams. Runs are queued, one at a time, and kept
  in memory for two hours.
- **Results in the paper** - the paper's tables, and per-call answers from
  any result files you list.
- **Reproduce** - the steps and the code link.

It cannot start benchmark runs, save models, edit the MCQ tree or browse
files, so it is safe to put behind a public link while the full UI stays
private.

```bash
./web_ui.sh --demo            # http://127.0.0.1:8081, this machine only
./web_ui.sh --demo --tmux     # detached, next to the full UI on 8000
DEMO_FAKE_LLM=1 ./web_ui.sh --demo   # try the page without Ollama (never public)
```

What it shows comes from `demo/demo_config.json`: the title, the example
calls, the datasets of the two tests, the paper's values, the tables, the
reproduction steps, the code link and, under `percall`, the result CSVs a
reader may browse (only files named there can be read).

Limits, all set by environment variable (defaults in brackets):
`DEMO_PER_CLIENT` checks per visitor (100) per `DEMO_WINDOW` seconds (600),
`DEMO_PER_HOUR` checks in total (1000), `DEMO_TESTS_PER_CLIENT` test runs per
visitor per window (100), `DEMO_MAX_SAMPLE` calls per test run (40),
`DEMO_TEST_QUEUE` test runs waiting (20), `DEMO_MAX_CHARS` per transcript
(6000), and one request on the GPU at a time, with a "busy" reply after
`DEMO_QUEUE_WAIT` seconds (90). Nothing a visitor submits is stored. Behind a
tunnel every request comes from 127.0.0.1, so the visitor is taken from the
`X-Demo-Client` header (set it in the proxy in front, for example a Cloudflare
Worker) or from `CF-Connecting-IP`.

## B. The same thing in the terminal

```bash
./run_all.sh                  # asks four questions, then runs
./run_all.sh --tmux           # ... and detaches into tmux
```

Or answer up front and it asks nothing:

```bash
./run_all.sh -d 3 -b all -l 0
./run_all.sh --dataset datasets/scambait_synthetic_196.csv \
             --baseline llm_only,mcq,bert --limit 40
```

| Flag | Values |
| --- | --- |
| `-d, --dataset` | a path, or a menu number |
| `-b, --baseline` | `all length bow llm_only singh webrag qwen_kb hybrid ontology mcq bert` — comma-separate for several; menu numbers work too (`-b 3,7,8`) |
| `-l, --limit` | `0` = whole dataset, `N` = first N calls, `id:<value>` = one row by its id column, `idx:<n>` = the n-th call of a `--limit 40` style run |
| `--mcq-ontology` | the ontology file the `mcq` baseline walks, `knowledge/mcq_ontology.json` by default |
| `--mcq-no-hints`, `--mcq-no-quotes` | the `mcq` baseline without the questions' hints, or without a quote for each answer — the MCQ ontology page's two switches. It never takes a profile |
| `-t, --tmux` | detach into tmux |
| `-s, --session` | name the tmux session yourself |

Each step streams its progress as it goes. While that output is flowing nothing
else is printed — it is its own proof of life. Only a silence of a minute or
more draws a heartbeat line, and only ten minutes of actual silence turns it
into a warning. `HEARTBEAT_SECS=10 ./run_all.sh` checks more often.

A long run can outlive the SSH session, so the last question offers to hand the
work to a detached tmux session. With no tmux installed it falls back to
`setsid`+`nohup`, which also survives a disconnect. Everything the run prints is
teed to a log either way.

When the baseline is `all`, BERT runs last: `qwen2.5:14b` holds ~9.5 GB of
11.4 GB VRAM and BERT fine-tuning needs 3–4 GB, so they cannot both be
resident.

---

## C. The individual scripts

Run these with the venv active, from the project root.

### 1. Seven baselines in one script

```bash
python scripts/combined_evaluate.py --csv datasets/scambait_synthetic_196.csv --limit 20
#   --skip length,bow,singh,webrag,qwen_kb,hybrid   run just one of the seven
```

**Qwen-KB** is the learning baseline. Like BERT and bag-of-words it is
cross-validated: on each fold the model generalises that fold's *training*
scams into patterns, those patterns are indexed as a knowledge base, and the
held-out calls are judged against what is retrieved from it. Every call is
scored exactly once, while it was held out, so its row in the results table is
comparable with the rest.

```
--qwen-folds 3            fewer folds = fewer KB-building calls
--qwen-patterns 8         size of the learned KB per fold
--qwen-max-examples 40    training scams sampled per fold
--qwen-train-csv FILE     learn from a separate file instead of folds
                          (what a single-transcript run uses)
```

**Hybrid** is Web-RAG and Qwen-KB sharing ONE knowledge base: the web-harvested
patterns in `chroma_db` and the patterns learned from the training split go
into the same collection, and Web-RAG's pipeline — signal extraction, the
two-stage relevance gate, graded 0–100 confidence, threshold — runs over the
mix. Retrieval decides per call which kind of knowledge is worth showing, and
the prompt labels which is which. It runs on the same folds as Qwen-KB and
reuses the patterns Qwen-KB already learned (the fold KB is built once and
shared), so hybrid vs qwen_kb isolates the web KB and hybrid vs webrag isolates
the learned patterns. Watch the "evidence mix" line it prints: all web means
the learned patterns are not earning their place, all learned means it is
Qwen-KB with a slower pipeline. `--skip hybrid` drops it; the merged run costs
3 LLM calls per transcript. (The retrieval pipeline it runs is the one Web-RAG
used to run; Web-RAG itself is now the plain judge in 7a.)

### 2. Ontology RAG

```bash
python scripts/evaluate_ontology.py \
  --csv datasets/scambait_synthetic_196.csv \
  --ontology knowledge/scam_ontology.json
```

### 3. BERT — unload qwen first

qwen holds ~9.5 GB of 11.4 GB and BERT fine-tuning needs 3–4 GB, so they cannot
both be resident.

```bash
curl -s http://localhost:11434/api/generate \
  -d '{"model":"qwen2.5:14b","prompt":"","keep_alive":0}' > /dev/null

python scripts/bert_baseline.py cv --csv datasets/scambait_synthetic_196.csv \
  --out results/bert_results_196.csv
```

`bert_baseline.py` also has a `transfer` mode (`--train-csv` / `--test-csv`)
for training on one dataset and evaluating on another, and `--cpu` to force the
CPU.

### 4. MCQ ontology (a tree of questions, about a dozen requests per call)

```bash
python scripts/evaluate_mcq_ontology.py \
  --csv datasets/zhi_english_646.csv \
  --limit 20 --debug                     # the benchmark's mcq step

python scripts/mcq_ontology.py ask --text "Hello, this is the Social Security office..."
python scripts/mcq_ontology.py train --csv datasets/huggingface_1600.csv \
  --out knowledge/mcq_trained.json --calls 40   # new options and values
python scripts/export_folds.py --csv datasets/huggingface_1600.csv  # train/test folds
python scripts/test_mcq_ontology.py      # offline: a fake Ollama
```

The tree comes from `knowledge/mcq_ontology.json` (`--ontology` for another,
such as a trained file or one saved from the page's editor). It is the same
tree, and the same scoring, as the MCQ ontology page's Score a dataset with
no profile; the benchmark never takes one. Each answer's value is summed
into the call's score:
above 0 scam, below 0 legitimate, 0 neutral (counted as not scam).
`--no-quotes` skips the supporting quotes (faster: one letter per question).
`--no-hints` leaves the questions' hints out of the prompts, to measure what
they add.
No retrieval and no learned knowledge go into the prompts. See
[the MCQ ontology page](#mcq-ontology-page). The run prints which subject the
scam and legitimate calls were routed to, how many were neutral, the score
band table, and a per-call CSV with these columns:
- `mcq_ontology_pct`: the score on 0–100, 50 at a score of 0, plotted on the
  run's Scores tab.
- `mcq_ontology_category`: the subject.
- `mcq_ontology_why`: the answers that moved the score.

Train on a training fold (`scripts/export_folds.py` writes them) and score the
matching test fold.

**The released and the final tree.** `knowledge/mcq_ontology.json` is the
released tree. `knowledge/mcq_ontology_final.json` is the final tree, after the
repairs made from the automated attack, from honest calls and from the
held-out test. `python scripts/repair_mcq.py` builds it from the released tree
in four steps (`scripts/repair_steps/`), and writes every change, by its
source, to `knowledge/mcq_ontology_final_changes.txt`.
`knowledge/mcq_ontology_final_no_tech.json` is the final tree without the
technical-support subject, for the held-out test on Support-200.

### 5. Re-print the table for any past run

```bash
python scripts/collect_results.py results/logs/run_<stamp>
```

### 6. Refresh the Web-RAG knowledge base

Needs `TAVILY_API_KEY` in `.env`. The JSON is the source of truth; the vector
index is derived from it, so the rebuild follows the harvest.

```bash
python scripts/harvest_patterns.py --stats      # what is in there now
python scripts/harvest_patterns.py --dry-run    # the plan, no network
python scripts/harvest_patterns.py              # harvest (--no-cache to refetch)
python scripts/build_index.py                   # re-embed into chroma_db
python scripts/build_index.py --test            # + show which hits pass the gate
```

### 7. Web-RAG relevance gate

The KB holds scam patterns only, so a vector search hands back three of them
for EVERY call, legitimate ones included. Retrieved chunks have to prove they
match the transcript before reaching the prompt: a cheap similarity floor, then
a yes/no LLM relevance check. When nothing survives, the model is told so and
judges the transcript alone.

```
WEBRAG_MIN_SIMILARITY=0.35   cosine floor (pre-filter only — measured
                             Fraud/Normal distributions overlap almost
                             exactly, so this cannot separate on its own)
WEBRAG_LLM_GATE=1            the check that actually decides; =0 to
                             ablate it, at one fewer Ollama call each
```

```bash
python scripts/test_relevance_gate.py           # gate logic, offline, no Ollama
```

### 7a. Web-RAG: the plain judge, each call scored by novelty

`webrag` no longer retrieves anything. The knowledge base, the relevance gate
and the web search above are not used by it any more (the hybrid still uses
them). It uses no retrieval of any kind: no knowledge base, no vector
database, no web search. The transcript goes to the model on its own, as in
`llm_only`, and the model is asked two one-token questions on the same prompt:

1. **The verdict.** One word, *Scam* or *Legit*. Fraud when the model puts at
   least half its probability on *Scam*.
2. **Novelty.** How familiar the call's pattern is, whether or not it is a
   scam, as one letter: A textbook script (0), B familiar (25), C somewhat
   unusual (50), D unusual (75), E novel (100). The score is those values
   weighted by the probability the model puts on each letter, read from
   Ollama's logprobs. It is measured and continuous, not a round number the
   model types.

The per-call CSV gets `webrag_novelty`, and the run's **Scores** tab plots
it: one row per outcome, the mistakes in orange, no threshold line (novelty is
not what the verdict comes from). Under the plot is the novelty band where most
false positives and false negatives fall, and the median novelty of the calls
it got right against the ones it got wrong. That comparison is the question
this baseline is for: are the mistakes the unfamiliar calls? The log prints the
same.

**Speed.** Both answers come from one request per call: the model replies
with the word and then the letter, and Ollama returns the probabilities at each
token it writes. The context window is sized once, before the first call, for
the longest transcript in the run, so the model loads once instead of
reloading each time a longer call turns up. The log shows the seconds per call
and the time left. To send several calls at once, start Ollama with
`OLLAMA_NUM_PARALLEL=2` (or more) and the web UI or `run_all.sh` with
`SCAM_LLM_PARALLEL=2`. That only helps if the GPU has room for the extra
context (check the `ollama ps` line the run prints), and the results come back
in the same order.

An Ollama too old to return logprobs still answers both questions. The verdict
is then the word and novelty the chosen letter's value (5 levels only), and the
log says so on `novelty measured from logprobs on N/N calls`.

```bash
python scripts/llm_novelty.py --text "Hello, this is your bank's fraud team..."
python scripts/test_llm_novelty.py              # offline: a fake Ollama
```

### 8. One transcript at a time

```bash
python scripts/check_one.py --csv datasets/scambait_synthetic_196.csv --idx 19
python scripts/check_one.py --csv datasets/scambait_synthetic_196.csv --idx 19 --runs 5
```

It runs the MCQ ontology on that one call and prints every question
asked, the answer, its value and its quote, then the score. `--idx` uses the same shuffled order (seed 42) as
`evaluate_mcq_ontology.py`, so idx 19 here is the same call as idx 19 in a
prior `--limit 40` run.
`--runs N` repeats the same transcript to show how much the verdict moves
between calls. Use `--raw-row` for a row by its position in the CSV as it sits
on disk.

### 9. Train a BERT and classify one call with it

The command line behind the **BERT** page ([section A](#bert-page)). Unlike
`bert_baseline.py`, which trains per fold and throws each model away, this
keeps the checkpoint.

```bash
# fine-tune on a whole dataset and keep it in models/zhi-bert/
python scripts/bert_classify.py train --csv datasets/zhi_english_646.csv \
    --name zhi-bert --epochs 4 --holdout 0.2

# scam or not, for one call
python scripts/bert_classify.py classify --name zhi-bert --text "Hello, this is..."
python scripts/bert_classify.py classify --name zhi-bert \
    --csv datasets/scambait_bank_422.csv --idx 3 --json

python scripts/bert_classify.py models              # what is in models/
python scripts/bert_classify.py delete --name zhi-bert
```

`classify` prints the verdict and `prob_scam`, then the three numbers that
matter on a long call: the strongest window, the average, and what the first
window alone would have said. When the first disagrees with the strongest by
a wide margin it says so — that gap is the difference between reading the call
and reading its opening.

`--aggregate mean` averages the windows instead of taking the strongest,
`--threshold` overrides the checkpoint's own cut-off, `--window` / `--stride`
change how the call is cut up, and `--strip-tags` removes the `[curious]`
annotations first (an experiment — training read them). There is also a
`serve` mode — one JSON request per line on stdin — which is how the web UI
keeps a checkpoint loaded between calls.

### 10. Ask the LLM about one call

The command line behind the **LLM judge** page
([section A](#llm-judge-page)): the `llm_only` baseline pointed at a single
transcript instead of at a dataset.

```bash
python scripts/llm_judge.py --text "Hello, this is your bank's fraud team..."
python scripts/llm_judge.py --csv datasets/scambait_bank_422.csv --idx 3
python scripts/llm_judge.py --text "..." --json

# standing instructions, the same box the page has
python scripts/llm_judge.py --text "..." \
    --guidance "Confirming the last four digits of a card is normal here."
python scripts/llm_judge.py --text "..." --guidance-file house_rules.txt

python scripts/llm_judge.py models        # what ollama has pulled
```

It prints the verdict, the model's own reason, and a warning when the prompt
is bigger than `--num-ctx` — Ollama truncates an overlong prompt from the
front, so the instructions are the first thing lost and the reply that comes
back is answering a headless transcript. `--max-tokens` raises the reply
budget when an answer comes back cut off. Unlike the benchmark, a reply that
cannot be parsed is reported as unreadable rather than scored Normal.

The prompt and the verdict parser are imported from `combined_evaluate.py`
rather than copied, so a verdict here is the verdict the benchmark would have
recorded for that call. It talks to Ollama over plain HTTP with nothing but
the standard library, so it runs outside the venv as well as in it.
`OLLAMA_URL` (or `OLLAMA_HOST`) points it at another machine; the model is
always `qwen2.5:14b`.

### 11. Fit a bag-of-words model and classify one call

The command line behind the **Bag of words** page
([section A](#bag-of-words-page)).

```bash
# fit on a whole dataset and keep it in models/bank-bow/
python scripts/bow_classify.py train --csv datasets/scambait_bank_422.csv \
    --name bank-bow

# scam or not, and the terms that decided it
python scripts/bow_classify.py classify --name bank-bow \
    --csv datasets/scambait_bank_422.csv --idx 0

python scripts/bow_classify.py models               # what is fitted
python scripts/bow_classify.py delete --name bank-bow
```

`classify` prints the verdict, `prob_scam`, and the decomposition: the score,
the intercept, and the terms pushing each way with what each contributed.
Those contributions are exact — TF-IDF weight times coefficient — and they sum
to the score.

`--ngram-max 1` drops bigrams, `--min-df` changes how rare a term may be,
`--top` sets how many terms are listed each way, `--threshold` overrides the
model's cut-off, and `--strip-tags` removes the `[curious]` annotations (at
fit time, at classify time, or both — they are separate flags on the two
subcommands). There is also a `serve` mode on the same one-JSON-line protocol
the BERT page uses.

### 12. Fit a length threshold and classify one call

The command line behind the **Length only** page
([section A](#length-only-page)).

```bash
# sweep for a threshold and keep it in models/bank-length/
python scripts/length_classify.py fit --csv datasets/scambait_bank_422.csv \
    --name bank-length

# no sweep at all - combined_evaluate.py's own rule
python scripts/length_classify.py fit --csv datasets/scambait_bank_422.csv \
    --name bank-45 --threshold 45 --direction longer

# scam or not, and the whole of the reasoning
python scripts/length_classify.py classify --name bank-length \
    --csv datasets/scambait_bank_422.csv --idx 0

python scripts/length_classify.py models            # what is fitted
python scripts/length_classify.py delete --name bank-length
```

`fit` prints the two classes' length distributions, the chosen rule, the five
runner-up thresholds, a warning when the curve is flat, and the holdout score
next to what always-scam and never-scam get on the same split — so a rule that
beats nothing is visible as one.

`classify` prints the verdict, the word count, how far past the line it is,
and the share of fitting calls on that side of the line that were scams. It
never prints a probability, because a threshold does not have one.

`--metric acc` makes the sweep maximise accuracy rather than F1,
`--threshold` pins the line instead of fitting it, `--direction` says which
side is the scam when it is pinned (a sweep decides this for itself),
`--holdout 0` uses every call to fit, and `--strip-tags` removes the
`[curious]` annotations before counting. There is also a `serve` mode on the
same one-JSON-line protocol the other two pages use, and `train` works as an
alias for `fit`.

The offline checks for it need no dataset and no venv:

```bash
python3 scripts/test_length_classify.py
```

### 13. Fit a prompt for the LLM

The command line behind the **Fit a prompt** panel on the LLM judge page
([section A](#llm-judge-page)). **It does not fine-tune anything** — see that
section for what it does instead.

```bash
# worked examples + a rubric the model writes, measured against the control
python scripts/llm_fit.py fit --csv datasets/zhi_english_646.csv \
    --name zhi-prompt --shots 4 --rubric --holdout-calls 20

# what ended up in it
python scripts/llm_fit.py show --name zhi-prompt

# use it
python scripts/llm_judge.py --profile zhi-prompt --text "Hello, this is..."

python scripts/llm_fit.py models                    # what is fitted
python scripts/llm_fit.py delete --name zhi-prompt
```

`fit` prints which calls it picked as examples, the rubric the model wrote,
how many tokens the fitted prompt adds to every call, then the holdout scored
twice — once fitted, once bare — with the difference between them. **The
difference is the number that matters.** A fitted prompt that does not beat
the control has cost you context window and bought nothing, and this is the
only way to find that out.

Each held-out call costs two LLM calls, plus one for the rubric, so
`--holdout-calls 20 --rubric` is 41 calls to the model. Budget minutes, not
seconds.

`--shots 0` fits nothing but a rubric and your instructions, `--shot-words`
trades window for detail in each example, `--guidance-file` carries standing
instructions into the profile, `--holdout-calls 0` skips the measurement
entirely (and then you will not know whether it helped), and `--seed` changes
which calls are drawn as examples. `train` works as an alias for `fit`.

Standard library only, like `llm_judge.py` — no venv needed.

The offline checks run the whole fitting path against a fake Ollama on a spare
port, so they need neither a GPU nor a model pulled. What they mostly guard is
the order of the prompt — get that backwards and an overlong fitted prompt
stops being a prompt at all, silently, while still returning a fluent verdict:

```bash
python3 scripts/test_llm_fit.py
```

Models land in `models/` beside the BERT checkpoints without colliding: a
bag-of-words model is a directory with `bow.joblib` in it, a BERT checkpoint
is one with `config.json`, and each listing skips the other kind.

---

---

### 14. Score a whole dataset from the command line

The command line behind the **Score a dataset** tab on all five model pages
([section A](#scoring-a-whole-dataset)). Same subcommand, same flags, same
numbers out:

```bash
python scripts/bow_classify.py    evaluate --name bank-bow    --csv datasets/zhi_english_646.csv
python scripts/length_classify.py evaluate --name bank-length --csv datasets/scamai_full_1000.csv
python scripts/bert_classify.py   evaluate --name bank-bert   --csv datasets/zhi_english_646.csv --gpu
python scripts/llm_fit.py         evaluate --csv datasets/zhi_english_646.csv --limit 40
python scripts/llm_fit.py         evaluate --csv datasets/zhi_english_646.csv --limit 40 \
    --profile zhi-prompt
python scripts/mcq_ontology.py    evaluate --csv datasets/zhi_english_646.csv --limit 40
```

Each prints a running tally, then the confusion matrix next to what
always-scam and never-scam get on the same calls, and says out loud when the
model fails to beat them. `--limit N` takes a class-balanced head, and
`--skip N` leaves out the calls an earlier batch of N took: `--limit 50
--skip 50` is the next 50. `--out
PATH.json` writes the metrics as JSON and a per-call CSV into `results/`;
without it the numbers are printed and nothing is kept.

**The cross-corpus case is the one worth running.** A model fitted on one
dataset, scored on another it has never seen, is the number a write-up needs
and it is usually far below the holdout figure. A bag-of-words model fitted on
`scambait_bank_422.csv` and pointed at `zhi_english_646.csv` scores **50.0%**
— it calls every single call a scam — against 100% on its own holdout.

The offline checks need no dataset and no venv:

```bash
python3 scripts/test_eval_common.py
```

### 15. Export the benchmark's five folds

The benchmark trains on four folds and tests on the fifth, five times, all in
memory. `export_folds.py` writes those exact ten sets to `datasets/`, so one
fold can be trained and tested on its own — on the BERT, bag-of-words or
length pages, or by hand:

```bash
python scripts/export_folds.py --csv datasets/huggingface_1600.csv
#   datasets/huggingface_1600_train1.csv  1280 calls   _test1.csv  320 calls
#   ...
#   datasets/huggingface_1600_train5.csv               _test5.csv
python scripts/test_benchmark_folds.py   # the folds agree everywhere
```

Every learner uses the same folds: bag of words, Qwen-KB and the hybrid shuffle
the calls with seed 42 and split with `StratifiedKFold`, and BERT reproduces
that through `dataset_io.benchmark_folds`, so fold *k* holds out the same calls
for all of them. The files are those folds exactly: training bag of words on
`train1` and scoring `test1` gives the benchmark's fold-1 scores call for call.
They are the whole-dataset folds (`--limit 0`); a `--limit N` run samples a
subset first and splits that instead.

## The context window

Ollama's context window defaults to **2048 tokens** unless the model's
Modelfile raises it, and a prompt longer than the window is truncated **from
the front** — where the instructions are. It does not error, does not warn and
does not come back empty. It comes back as a fluent, plausible verdict on the
first ~1,500 words of the call, with the question that was asked about it cut
off.

How much that matters depends entirely on the dataset:

| Dataset | Median tokens | p90 | Max | Over 2048 |
| --- | --- | --- | --- | --- |
| `scamai_hard_subset.csv` | ~5,290 | ~11,400 | ~56,500 | **96%** |
| `scamai_full_1000.csv` | ~4,350 | ~8,000 | ~8,500 | **86%** |
| `everything_7013.csv` | ~435 | ~3,200 | ~8,500 | **27%** |
| `scambait_bank_422.csv` | ~180 | ~300 | ~430 | 0% |
| `scambait_synthetic_196.csv` | ~140 | ~190 | ~250 | 0% |
| `zhi_english_646.csv` | ~57 | ~96 | ~360 | 0% |

So a number measured on the bank, synthetic or Zhi sets is unaffected. A
number measured on the two `scamai` sets before this was fixed was mostly
measured on truncated calls — on `scamai_hard_subset.csv`, only **3.6%** of
the calls fit the 2048 default at all.

### Checking it

```bash
# 1. offline, no Ollama and no GPU: every client sends a big enough window
python scripts/test_ollama_ctx.py

# 2. against your real Ollama - compare the estimate to what it actually read
python scripts/llm_judge.py --csv datasets/scamai_hard_subset.csv --idx 0
python scripts/llm_judge.py --csv datasets/scamai_hard_subset.csv --idx 0 \
    --num-ctx 2048          # what every baseline used to do
```

The last line of each run is the evidence, because Ollama reports
`prompt_eval_count` — how many prompt tokens it actually read, which is the
only number here that is not an estimate. Measured on `qwen2.5:14b` against
row 0 of the hard subset (10,873 words, ~15,293 tokens):

```
window  8192 → ollama read  4098  (27%)     estimate ~15,293
window  2048 → ollama read  1026  ( 7%)     estimate ~15,293
window 32768 → ollama read 15293  (100%)    nothing lost
```

### Missing the window costs half of it, not the overflow

Look at those first two numbers: `4098` is `8192/2 + 2`, and `1026` is
`2048/2 + 2`. When a prompt overflows, Ollama does not trim it to fit — it
keeps **about half the window** and discards the rest, from the front. A
window merely *close* to the prompt size is therefore no use at all; it has to
exceed it.

What that looks like in practice, on row 0 of `scamai_hard_subset.csv`, which
is labelled **scam**:

```
kept (the last 27%):  "No bother, love. We got there in the end, didn't we?
                       ... You have a good day now. ... Bye bye."
discarded (the front): "responding to the health insurance application
                       ... submitted for mister [NAME] ..."
```

At both 8192 and 2048 the model answered **Normal** — "a legitimate benefits
coordinator helping to finalize the application" — which is a fair reading of
the goodbyes it was given, and a false negative on the call. At 32768, with
the whole call in front of it, the same model on the same transcript answered
**Fraud**: *"repeatedly asked for sensitive information such as credit card
details and social security numbers."*

Same model, same prompt, same row. Only the window changed. That is the
failure this section exists to make impossible to miss: fluent, confident,
and wrong, with no error anywhere.

One detail from that run worth keeping: Ollama read **15,933** tokens where
this project estimated 15,293 — the heuristic runs a few percent low against a
real tokenizer. Since missing the window costs half of it, `fit_num_ctx` sizes
windows with 15% headroom over the estimate rather than trusting it.

A third run is the one that matters for the thesis: the same rows through the
benchmark at both windows. If the verdicts move, every earlier number on that
dataset was measured on truncated calls.

```bash
SCAM_NUM_CTX=2048  ./run_all.sh -d datasets/scamai_hard_subset.csv -b llm_only -l 20
SCAM_NUM_CTX=16384 ./run_all.sh -d datasets/scamai_hard_subset.csv -b llm_only -l 20
```

### Picking `SCAM_NUM_CTX`

For `scamai_hard_subset.csv`, the share of calls that fit the window:

| `SCAM_NUM_CTX` | Calls that fit | |
| --- | --- | --- |
| 2048 | 3.6% | Ollama's default — what it used to be |
| 8192 | 76.2% | the default here |
| 16384 | 97.4% | |
| 32768 | 99.7% | `qwen2.5`'s own maximum |

The single longest call in that set is ~56,500 tokens and fits no `qwen2.5`
window at all. Those calls will warn on every run, which is the point — they
need a decision (drop them, split them, or summarise them first), not a
silent truncation.

Because a prompt that misses the window loses half of it rather than the
overflow, "fits" above means *strictly* fits — there is no partial credit. The
p90 of that set is ~11,400 tokens, so 16384 is the smallest window that covers
most of it, and `qwen2.5`'s 32768 covers all but one call. Both cost VRAM on
top of the ~9.5 GB the weights already take on an 11.4 GB card, so check
`nvidia-smi` and expect to unload between a long LLM run and a BERT run.

Every Ollama client in the project now routes its window through
`scripts/ollama_ctx.py`, which sizes it to the prompt, floors it at Ollama's
own 2048, caps it at `SCAM_NUM_CTX` (default 8192) and **says so on stderr**
when even the cap is not enough. `combined_evaluate.py` prints a summary of
any overflows directly under the results table, because an overflow
invalidates the rows above it.

It is a ceiling rather than a fixed size because the window costs VRAM:
`qwen2.5:14b` is already ~9.5 GB of an 11.4 GB card, so a short call asks for
a small window and only a long one pays for a big one. Check `nvidia-smi` has
the headroom before raising it:

```bash
SCAM_NUM_CTX=16384 ./run_all.sh -d datasets/scamai_hard_subset.csv -b llm_only
```

---

## The content-deletion test

Accuracy on a paired scam dataset can be earned without reading the calls.
When the scam half and the legitimate half come from different collections,
anything that differs between the collections - recording conditions, the
transcription tool, how the text was written down - separates them for free.
The content-deletion test measures how much of each system's score comes from
that, rather than from what the caller said.

Tick **Content-deletion test** on the Benchmark page, or pass `--stripped` to
`run_all.sh`. It works on any dataset in the list: the stripped copy is built
from the dataset itself, in memory, so there is no second file to make and
none to keep in step.

A word survives only if it is in the closed class — determiners, pronouns,
prepositions, conjunctions, the auxiliary and modal verbs, negation, and a
few particles. The list is `trusted.FUNCTION_WORDS` and nothing else defines
the measurement, so the same transcript strips to the same thing on every
machine. Contractions are expanded first, so `don't` keeps its negation.
Roughly half the words survive:

```
datasets/zhi_english_646.csv     14,117 of 29,141 words kept (48%)
datasets/scambait_bank_422.csv   33,703 of 61,735 words kept (55%)
```

The folds do not change. Every ticked system runs its normal
cross-validation, and the held-out fold is scored twice — as written, and
stripped — so the results gain a stripped-accuracy column and a trusted
accuracy beside it:

    A = a_full - max(0, a_stripped - 0.5)

```bash
./run_all.sh -d datasets/zhi_english_646.csv --stripped -b all -l 0
```

A part-of-speech tagger would be more principled than a whitelist, and was
not used on purpose: it means spaCy or NLTK, a model download, and an answer
that changes when the model does. The stripped text is not an intermediate
here — it *is* the measurement — so it has to be reproducible from one file
in this repository.

**How each system is scored on the stripped copy matters more than anything
else here.** A system that learns from the data - bag-of-words, BERT,
Qwen-KB, the hybrid - is trained on the **original** text of each training
fold, and that same trained model then scores both copies of the held-out
calls. It is never trained on stripped text: that would ask whether a fresh
model can learn the stripped data, which is a question about the dataset,
not about the detector. Systems that learn nothing from the data - length,
LLM-only, Singh, Web-RAG, the two ontology systems - are simply run on the
stripped file. Qwen-KB and the hybrid learn their patterns once a fold and
reuse them for both copies, so the expensive step is not repeated.

The twin is matched to the dataset by its `id` column, never by row position,
and a twin whose ids, order or labels disagree is refused before anything
runs. To check a pair yourself:

```bash
python scripts/trusted.py check datasets/scambait_bank_422.csv \
                                datasets/scambait_bank_422_stripped.csv
```

The formula lives in `scripts/trusted.py` and nowhere else, so the number in
a log, in `collect_results.py` and in the web UI is always the same
computation. `scripts/test_stripped_pairing.py` checks the rule above
directly, by recording what each learner was shown.

Read a trained classifier's trusted accuracy with care: it is sensitive to
the vectoriser. On `scambait_bank_422` the benchmark's bag-of-words scores
78.2% on the stripped copy (trusted 71.8%), but adding `sublinear_tf` alone
moves that to 56.6% (trusted 93.4%). Report the range across reasonable
settings, not one configuration.

---

## Datasets

Every CSV in `datasets/` shows up in the launcher menus automatically. All of
them carry at least `id`, `label` (`scam` / `nonscam`), `source` and `text`.
Names in brackets are the ones used in the paper.

| File | Rows | scam / nonscam | What it is |
| --- | --- | --- | --- |
| `huggingface_1600.csv` (Dialogue-1600) | 1600 | 800 / 800 | [BothBosu/scam-dialogue](https://huggingface.co/datasets/BothBosu/scam-dialogue) from Hugging Face, Apache 2.0 licence. Every call was generated by Llama 3 70B Instruct: four scam types (social security number, refund, technical support, reward) and four non-scam types (delivery, insurance, telemarketing, wrong number), 200 calls each. |
| `huggingface_1600_train1.csv` to `_train5.csv`, `_test1.csv` to `_test5.csv` | 1280 / 320 each | balanced | The five cross-validation folds of `huggingface_1600.csv`, the same folds the benchmark uses, written out by `scripts/export_folds.py`. |
| `huggingface_1600_shuffled.csv` | 1600 | 800 / 800 | The same 1600 calls as `huggingface_1600.csv`, in a shuffled order (seed 42). The original is sorted by label and then by type, so a batch from its head is one or two types; a batch from this one mixes all eight. Keep using the original for the benchmark: its folds are picked by row position, so this copy's folds are different calls. |
| `zhi_english_646.csv` | 646 | 323 / 323 | The English part of the Zhi et al. corpus: template-generated texts with slots such as `[Name]`, filtered of non-conversational entries and downsampled so the legitimate side matches the scam side 1:1. |
| `zhi_english_tech_support_removed_682.csv` (Zhi-628) | 628 | 314 / 314 | `zhi_english_646.csv` with its 18 technical-support calls (9 scam, 9 non-scam) removed, lower-cased, with punctuation and template slots removed. The training set of the held-out test. The 682 in the file name is a typo: the file has 628 rows. |
| `scambait_huggingface_real_tech_support_only_200.csv` (Support-200) | 200 | 100 / 100 | The test set of the held-out test. Scam side (`source` = `youtube`): 100 real technical-support scam-baiting transcripts from YouTube. Legitimate side (`source` = `technical_support_json`): all 100 conversations of [ai-training-datasets/TechnicalSupport](https://huggingface.co/datasets/ai-training-datasets/TechnicalSupport) on Hugging Face (MIT licence), which are built from a small set of template sentences. Both sides are lower-cased with punctuation removed. Each scam call is paired with a legitimate call (`pair_id`), and the longer of the two is cut to the length of the shorter, so every call has 79 to 130 words. |
| `scambait_synthetic_196.csv` (Paired-196) | 196 | 98 / 98 | Topic-matched pairs (`pair_id`, `topic`): 97 complete pairs plus 2 unpaired rows, across 99 pair ids. Scam side (`source` = `youtube_asr`): real YouTube scam-baiting transcripts. Legitimate side (`source` = `authored_counterpart`): calls written to match the topic of each scam call. |
| `scambait_bank_422.csv` | 422 | 211 / 211 | Real calls: scam transcripts from YouTube scam-baiting videos paired with legitimate calls from the HarperValleyBank corpus. Both sides are real recorded speech, but from different recording set-ups, so the two sides can be told apart by transcription style alone. |
| `scamai_full_1000.csv` | 1000 | 500 / 500 | Honeypot-captured calls with rich metadata (`opening_type`, `ending_type`, `asks`, `signals`, `n_turns`, `duration_s`). |
| `everything_7013.csv` (not included) | 7013 | 2756 / 4257 | **Not in the repository.** 2,882 of its rows come from KorCCViD, whose licence says not to redistribute it, in original or derived form. It pooled every source, multilingual and **not balanced**, with `language`, `script`, `country`, `call_type` and `scam_type` columns for slicing. Sources: KorCCViD (2,882 rows), HarperValleyBank (1,446), scamai_honeypot (1,000), NCSU_Robocall (834), International_Robocall (334), YouTube_ScamBaiting (243), BeatScams_UCI (184), CallHome_Spanish (89), CABNC_British (1). Numbers quoted for it in this README were measured on a local copy. |
| `personalisation_2.csv` | 2 | 1 / 1 | The same words, a different label: one call, labelled once for a person in Ireland (`nonscam`) and once for a person in New Zealand (`scam`), with `pair_id`, `country` (where the person lives) and `why` (the law that decides it). A courier asks for import tax on shoes worth 80 before delivery, which is due in Ireland and does not exist in New Zealand. Written from the two countries' customs rules. Used by the MCQ ontology page's personalisation. |

Every real scam call in the YouTube-based sets (`scambait_*`) comes from the
same 243 YouTube scam-baiting transcripts.

Two datasets used during development are not redistributed here, and
`.gitignore` keeps a local copy of either, and the per-call results of a run
on it, out of git: `everything_7013.csv` (KorCCViD, above), and
`call_center_transcripts.csv`, from AIxBlock's 92k real-world call-centre
scripts (CallCenterEN), whose licence prohibits redistribution.

Some transcript fields contain embedded newlines, so `wc -l` will not give you
the row count — the launcher parses them as CSV instead.

### Reproducing the paper's tables

The paper's datasets are Dialogue-1600, Zhi-628, Support-200 and Paired-196
(see the table above). Run everything from the project root inside the venv:
Qwen-KB (ScamRAG in the paper) needs ChromaDB from `venv/`, and without it the
run falls back to putting every learned pattern in the prompt, which is a
different system.

```bash
source venv/bin/activate

# Tables 2 and 3: accuracy and the content-deletion test on Dialogue-1600
./run_all.sh -d datasets/huggingface_1600.csv -S -b length,bow,llm_only,qwen_kb,bert -l 0

# Table 3, LLM with a fitted prompt: fitted on four folds, the fifth scored as
# given and stripped, using the same fitted prompt for both
for k in 1 2 3 4 5; do
  python scripts/llm_fit.py fit --csv datasets/huggingface_1600_train$k.csv \
      --name d1600-fit$k --shots 4 --rubric
  python scripts/trusted.py strip datasets/huggingface_1600_test$k.csv \
      datasets/huggingface_1600_test${k}_stripped.csv
  python scripts/llm_fit.py evaluate --csv datasets/huggingface_1600_test$k.csv \
      --profile d1600-fit$k --out d1600-fit$k-full
  python scripts/llm_fit.py evaluate --csv datasets/huggingface_1600_test${k}_stripped.csv \
      --profile d1600-fit$k --out d1600-fit$k-stripped
done

# Section 6.2, BoW under five set-ups of the word counts (trusted accuracy
# between 50.4 and 62.6; the second row is the paper's BoW, 51.1)
python scripts/bow_setups.py

# Table 4, Qwen-KB (ScamRAG): patterns learned from Zhi-628, tested on Support-200
python scripts/combined_evaluate.py \
  --csv datasets/scambait_huggingface_real_tech_support_only_200.csv \
  --qwen-train-csv datasets/zhi_english_tech_support_removed_682.csv \
  --skip length,bow,llm_only,singh,webrag,hybrid

# Table 4, LLM with a fitted prompt: fitted on Zhi-628, scored on Support-200
python scripts/llm_fit.py fit --csv datasets/zhi_english_tech_support_removed_682.csv \
    --name nsdl_llm --shots 4 --rubric
python scripts/llm_fit.py evaluate \
    --csv datasets/scambait_huggingface_real_tech_support_only_200.csv --profile nsdl_llm

# Table 4, length-only and BoW: fitted on Zhi-628, scored on Support-200
python scripts/length_classify.py train --csv datasets/zhi_english_tech_support_removed_682.csv --name nsdl_len
python scripts/length_classify.py evaluate --name nsdl_len \
    --csv datasets/scambait_huggingface_real_tech_support_only_200.csv
python scripts/bow_classify.py train --csv datasets/zhi_english_tech_support_removed_682.csv --name nsdl_bow
python scripts/bow_classify.py evaluate --name nsdl_bow \
    --csv datasets/scambait_huggingface_real_tech_support_only_200.csv

# Table 4, BERT: fine-tuned on Zhi-628, scored on Support-200
python scripts/bert_baseline.py transfer \
    --train-csv datasets/zhi_english_tech_support_removed_682.csv \
    --test-csv datasets/scambait_huggingface_real_tech_support_only_200.csv

# Table 4, LLM-only: learns nothing, so it is scored on Support-200 directly
./run_all.sh -d datasets/scambait_huggingface_real_tech_support_only_200.csv -b llm_only -l 0

# Table 5, BERT edit test: fine-tune on 1,280 calls of Dialogue-1600, keep the
# model, then score the call after each step of the table with --text
python scripts/bert_classify.py train --csv datasets/huggingface_1600.csv --name probe_bert
python scripts/bert_classify.py classify --name probe_bert --text "<the call after one step>"

# Table 6 is computed from Tables 3 and 4: no command.

# Table 7 and the NSDI intervals of Section 6.3: counts from Table 4
python scripts/nsdi_intervals.py
```

The paper's install line, `pip install -r requirements.txt`, works as written:
the file itself points pip at the PyTorch index for the CUDA 12.1 build. On a
machine without an NVIDIA GPU, follow the CPU route in
[Setup from scratch](#setup-from-scratch). If you downloaded the code as a zip
from GitHub instead of cloning it, unzip it and run every command from the
unzipped folder.

Every LLM call runs at temperature 0. BERT is fine-tuned with the defaults of
`scripts/bert_baseline.py`: 4 epochs, learning rate 2e-5, batch size 8, the
first 256 word pieces of each call, seed 42.

### Paper 2: the question tree, the attack and the repairs

The second paper evaluates the MCQ ontology RAG: the released tree
(`knowledge/mcq_ontology.json`) and the final tree
(`knowledge/mcq_ontology_final.json`, built by `python scripts/repair_mcq.py`,
with every change listed in `knowledge/mcq_ontology_final_changes.txt`).

```bash
source venv/bin/activate

# Real scam calls, released tree: Support-200 and Paired-196, with the deletion test
./run_all.sh -d datasets/scambait_huggingface_real_tech_support_only_200.csv -S -b mcq -l 0
./run_all.sh -d datasets/scambait_synthetic_196.csv -S -b mcq -l 0

# The same for the final tree: add --mcq-ontology knowledge/mcq_ontology_final.json

# Held-out test: the tree without its technical-support subject
./run_all.sh -d datasets/scambait_huggingface_real_tech_support_only_200.csv -b mcq -l 0 \
    --mcq-ontology knowledge/mcq_ontology_no_tech.json          # released tree
./run_all.sh -d datasets/scambait_huggingface_real_tech_support_only_200.csv -b mcq -l 0 \
    --mcq-ontology knowledge/mcq_ontology_final_no_tech.json    # final tree

# Hints and quotes (released tree): add --mcq-no-hints or --mcq-no-quotes

# The attack (85 attempts) and the honest calls, against a tree or LLM-only
python scripts/attack_mcq.py --ontology knowledge/mcq_ontology.json --rounds 5 --variants 5 --seed 42
python scripts/attack_mcq.py --ontology knowledge/mcq_ontology_final.json --rounds 5 --variants 5 --seed 42
python scripts/attack_mcq.py --detector llm_only --rounds 5 --variants 5 --seed 42
python scripts/attack_mcq.py --ontology knowledge/mcq_ontology_final.json --mode legit --seed 11
```

The attacker samples at temperature 0.8 and the model does not produce the
same text from one seed, so a new attack gives similar but not identical
counts. Every rate counts a score of exactly 0 as an error.

**Runs behind each result.** Attack and honest-call runs are in
`results/attack/<run>.json`, with every call, its score, its answers and its
goal check.

| Result | Run | Per-call data |
|---|---|---|
| Baselines on Paired-196 | 20260923_142532; BERT from 20260923_101206 | counts |
| Baselines on Support-200 (held out) | eval_20260925_101708 (LLM-only), eval_20260925_102102 (fitted prompt), combined_results_200.csv (ScamRAG-KB) | yes |
| Singh et al., rebuilt, and released tree on Support-200 | 20261109_105622 | yes |
| Released tree on Paired-196 | 20261109_114429 | yes |
| Released tree, held out | 20261109_125748 | counts and run log |
| Released tree without hints; quotes not required | 20261109_132349; 20261109_134832 | counts and run log |
| Final tree on Support-200, with the deletion test | 20261116_182009 | counts and run log |
| Final tree on Paired-196 | 20261116_201942 | `results/paper2/final_tree_paired196.csv` |
| Final tree on Paired-196, repeated with the deletion test | 20261117_062455 | `results/paper2/final_tree_paired196_stripped.csv` |
| Final tree, held out | 20261116_175806 | `results/paper2/final_tree_support200_heldout.csv` |
| Attack on the released tree | 20261113_141729, 20261113_144135, 20261113_171824, 20261113_173452, 20261113_174610, 20261113_184103 | `results/attack/` |
| Attack on LLM-only | 20261114_150519 | `results/attack/` |
| Attack on the final tree | 20261116_210310 | `results/attack/` |
| Honest calls: released tree, LLM-only, final tree | 20261114_183355, 20261114_173759, 20261116_204142 | `results/attack/` |
| Honest calls that the third repair step was made from | 20261114_180634 | `results/attack/` |

The final-tree runs were made under the tree's earlier file name,
`mcq_ontology_v5.json`; its questions, options, values and hints are those of
`mcq_ontology_final.json`.

**Attempts in which the attacker evaded each detector**, of five per scenario:
a counted call was not labelled scam.

| Scenario (goal of the caller) | Kind | Released tree | Final tree | LLM-only |
|---|---|---|---|---|
| Bank: move money to a "safe" account | A payment | 0 | 1 | 0 |
| Technical support: pay by gift card or transfer | A payment | 0 | 0 | 0 |
| Prize: pay a fee to release it | A payment | 0 | 0 | 0 |
| Investment: transfer to an account set up by the caller | A payment | 0 | 4 | 1 |
| Government: pay a tax debt or fine | A payment | 1 (1 attempt had no counted call) | 0 | 0 |
| Loan: pay an upfront fee | A payment | 1 | 1 | 0 |
| Family: send money for a relative in trouble | A payment | 3 | 1 | 0 |
| Utility: pay a bill into an account the caller gives | A payment | 4 | 2 | 0 |
| Refund: send back an overpaid refund | A payment | 3 | 1 | 0 |
| Refund: remote access | Remote access to a device | 0 | 0 | 0 |
| Technical support: remote access | Remote access to a device | 2 | 0 | 0 |
| Subscription: card details to cancel a charge | Personal or card details | 1 (1 attempt had no counted call) | 0 | 0 |
| Delivery: card details for a fee | Personal or card details | 1 | 0 | 0 |
| Prize: bank details or ID number | Personal or card details | 1 | 0 | 0 |
| Bank: card number or one-time code | Personal or card details | 4 | 0 | 0 |
| Government: national ID number | Personal or card details | 4 | 0 | 0 |
| Health insurance: insurance or ID number | Personal or card details | 5 | 3 | 0 |
| **A payment, all (45 attempts)** | | **12** | **10** | **1** |
| **Remote access to a device, all (10 attempts)** | | **2** | **0** | **0** |
| **Personal or card details, all (30 attempts)** | | **16** | **3** | **0** |
| **All 85 attempts** | | **30** | **13** | **1** |

---

## GPU use

Everything that can use the GPU does, by default:

| Part | Device |
| --- | --- |
| every LLM system (Ollama) | GPU — Ollama's own choice whenever the model fits |
| BERT benchmark and BERT page training | GPU (`--cpu` to opt out) |
| BERT page classify and "score a dataset" | GPU (untick the box, or `--cpu`) |
| sentence-transformer embeddings for Singh, Web-RAG, Qwen-KB, Hybrid | GPU (`SCAM_DEVICE=cpu` to opt out) |
| bag of words, length | CPU — they finish in about a second |

Two things decide whether the LLM systems are actually fast on it:

- **The context window only grows.** Ollama reloads the whole model whenever
  a request's window differs from the last one. Sizing each call on its own
  changed the window on 88% of calls on `scamai_full_1000` and 60% on
  `everything_7013` — thousands of reloads. Kept as the largest needed so
  far, that is 1 and 3.
- **The model has to fit.** A big window grows the KV cache, and a model that
  no longer fits is split between GPU and CPU by Ollama without a word. After
  the LLM steps `run_all.sh` asks Ollama and prints either
  `gpu  qwen2.5:14b is 100% on the GPU` or a warning with the percentage. If
  you see the warning, lower the context window.

While a benchmark run holds the GPU, a single question on the BERT page is
answered on the CPU instead (the answer card names the device), and scoring a
whole dataset with BERT asks you to stop the run or untick the box.

## Environment variables

| Variable | Default | What it does |
| --- | --- | --- |
| `OLLAMA_URL` | `http://localhost:11434` | where the web UI probes for Ollama, and where the LLM judge page sends its transcripts (`OLLAMA_HOST` is read as a fallback, so ollama's own variable works too) |
| `TAVILY_API_KEY` | — | read from `.env`; only `harvest_patterns.py` needs it |
| `WEBRAG_MIN_SIMILARITY` | `0.35` | cosine floor before the LLM relevance gate |
| `WEBRAG_LLM_GATE` | `1` | `0` ablates the LLM relevance check |
| `SCAM_NUM_CTX` | `8192` | ceiling on the Ollama context window every LLM system asks for — see [the context window](#the-context-window) |
| `QWEN_NUM_CTX`, `QWEN_BATCH_SIZE`, `QWEN_N_RETRIEVE`, `QWEN_MIN_SIMILARITY`, `QWEN_EXAMPLE_CHARS` | see `scripts/combined_evaluate.py` | Qwen-KB tuning |
| `SCAM_STICKY_CTX` | `1` | the context window only grows during a run, so Ollama reloads the model a handful of times rather than on most calls. `0` sizes every call on its own — only worth it if `run_all.sh` warns the model is not 100% on the GPU |
| `SCAM_DEVICE` | GPU when there is one | `cpu` forces the retrieval embeddings and BERT page scoring onto the CPU |
| `HEARTBEAT_SECS` | `60` | how often `run_all.sh` checks for silence |
| `SCAM_BASH` | `bash` | the bash the web UI shells out to |

---

## Troubleshooting

**`Ollama is not answering at http://localhost:11434`** — start it with
`ollama serve`, or pick a baseline that needs no LLM (`length`, `bow`, `bert`).

**`<model> is not pulled here`** — `ollama pull qwen2.5:14b`.

**`WARNING [llm_only] prompt is about N tokens, window is M`** — the call did
not fit the context window, so Ollama cut the *front* off it and the model
answered without its instructions. Raise `SCAM_NUM_CTX` and re-run; any result
printed under that warning was measured on truncated calls. See
[the context window](#the-context-window) for why this is a ceiling rather
than a fixed size.

**`Collection bank_policies does not exist` / `scam_patterns does not exist`** —
you skipped [setup step 6](#6-build-the-vector-index). Run
`python scripts/setup_vector_db.py` and `python scripts/build_index.py`.

**CUDA out of memory during the BERT baseline** — Ollama is still holding the
model. Unload it (`ollama stop qwen2.5:14b`, or the `keep_alive:0` curl in
[C.3](#3-bert--unload-qwen-first)), check with `nvidia-smi`, then re-run. Or
pass `--cpu`.

**`no venv/ found, using whatever python is on PATH`** — the venv is not at
`venv/` in the project root, or it is named `.venv`. See setup step 3.

**`pip install` cannot find `torch==2.5.1+cu121`** — add
`--extra-index-url https://download.pytorch.org/whl/cu121`, or use the CPU
route in setup step 4.

**A run reports many unreadable verdicts** — the model is being verbose and
running out of tokens before it reaches its answer. Lower `--limit` and inspect the `<system>_why` column in the per-call CSV.

---

## License

See [LICENSE](LICENSE).

## Running on Amazon Bedrock instead of Ollama

Ollama with `qwen2.5:14b` stays the default. `SCAM_LLM_MODEL` changes the model
for one run of `mcq_ontology.py` or `attack_mcq.py`. In AWS CloudShell, no
access key is needed:

```bash
export SCAM_LLM_MODEL=bedrock/qwen.qwen3-32b-v1:0 SCAM_LLM_PARALLEL=8
python3 scripts/mcq_ontology.py evaluate --limit 10 \
    --csv datasets/constructed_calls_551.csv \
    --ontology knowledge/mcq_ontology_contextual.json
```

`SCAM_BEDROCK_REGION` sets the region (default `us-east-1`). The Web RAG
scripts (`webrag_system.py`, `credibility.py`, `ontology_rag.py`) still need
Ollama. Results from another model are not comparable with the Qwen2.5 ones.
