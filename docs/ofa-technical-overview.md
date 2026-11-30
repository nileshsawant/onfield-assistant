# `ofa` — Technical Overview

**Project**: OnField Assistant 🌵 (`ofa`)
**Deployment**: NLR Kestrel HPC
**Module**: `assistant` (Lmod)
**Repo**: https://github.com/nileshsawant/onfield-assistant
**Document date**: November 2026

---

## 1. Quickstart

### On Kestrel

```bash
module load assistant
ofa                                  # General coding assistant (default)
ofa --openfoam                       # OpenFOAM dictionary generator (was default in <= 1.0)
ofa --hpc                            # Kestrel HPC documentation assistant
ofa --code                           # General coding assistant (redundant — this is the default)
ofa --amrex                          # AMReX C++ framework
ofa --marbles                        # MARBLES (LBM thermal solver on AMReX)
ofa --quantum-computing              # Quantum computing (rigorous gate / matrix verification)
ofa --vasp                           # VASP (Vienna Ab initio Simulation Package)
ofa --rhel9_reframe                  # ReFrame for RHEL9 migration
ofa --resume                         # Resume your last session
ofa --vllm                           # Use your own multi-GPU vLLM server (see README)
ofa --openfoam "set up a cavity case" --save ./case   # Single OpenFOAM query + save case files
```

`ofa` auto-allocates a quarter-node H100 GPU (debug partition, 30 min walltime)
via SLURM on first invocation. Override the defaults *before* running:

```bash
export OFA_ACCOUNT=<your-slurm-account>      # default: your default account
export OFA_PARTITION=gpu-h100                 # default: debug
export OFA_WALLTIME=04:00:00                  # default: 00:30:00
```

Inside any interactive session, type `/help` for the full slash-command menu
(skills, memory inspect/edit, model switch, history, save case, shell escape).

### From VS Code Chat

The recommended path is the bundled extension (`vscode-ext/`), installed on
the Kestrel-remote side of a Remote-SSH session. It runs the `--serve`
bring-up for you, so there is no tunnel to manage and no token to paste:
`OFA: Connect` from the command palette, then pick any `ofa · …` entry in the
Chat model picker. See §5.4 and the
[repo README](https://github.com/nileshsawant/onfield-assistant#use-ofa-from-vs-code-chat-the-onfield-assistant-extension).

For other editors, or a laptop-local VS Code that is not attached to Kestrel,
start the server by hand:

```bash
# On Kestrel
ofa --serve --serve-enable-tools
```

`ofa --serve` prints a labelled connection block with the exact `ssh -L` line
(compute-node hostname + ports already filled in), the BYOK URL, and the
bearer token. Paste the `ssh -L` in a laptop terminal, then register the URL
and token in VS Code's `chatLanguageModels.json`. The helper
[`tools/byok-update-config.py`](../tools/byok-update-config.py) generates that
config in one shot. Full walkthrough including the known VS Code-side
gotchas: [`docs/byok-vscode.md`](byok-vscode.md). Do not set up both routes —
the model picker ends up with two redundant groups.

### Discoverability

`module help assistant` prints a usage summary; `module load assistant` shows
a short banner with the BYOK quick-start; the GitHub repo
(https://github.com/nileshsawant/onfield-assistant) holds the live source
and this document.

---

## 2. Executive summary

`ofa` is a domain-specialised AI assistant that pairs a local 31-billion-parameter language model (Gemma 4) on Kestrel H100 GPUs with retrieval-augmented generation over indexed Kestrel/OpenFOAM/AMReX/MARBLES/ReFrame/VASP/quantum-computing corpora. It exposes two surfaces:

- **Interactive CLI** (`ofa`, `ofa --openfoam`, `ofa --hpc`, `ofa --code`, `ofa --amrex`, `ofa --marbles`, `ofa --quantum-computing`, `ofa --vasp`, `ofa --rhel9_reframe`) — a full agent loop that reads files, executes bash, edits code, and persists session state on Kestrel.
- **OpenAI-compatible HTTP server** (`ofa --serve`) — a Bring-Your-Own-Key (BYOK) endpoint so VS Code Chat, `opencode`, or any OpenAI-compatible client can route requests through the same domain layer.

The codebase is ~9,600 lines of Python (no exotic dependencies — stdlib + httpx + chromadb + rank_bm25 + sentence-transformers + ollama). By default all inference runs locally on a quarter-node Kestrel GPU allocation; no data leaves NLR's network. Two opt-in backends replace only the chat completion; RAG and orchestration still run locally: `OFA_BACKEND=litellm` / `--litellm` delegates to an internal OpenAI-compatible LiteLLM gateway, and `--vllm` uses the user's own multi-GPU / multi-node vLLM server for open-weight models too large for one GPU. 263 commits as of November 2026; production-stable on the OpenFOAM/HPC modes. An evaluation harness (`eval/`) scores answers per mode so models and retrieval changes can be compared.

The remainder of this document covers what's in the repo, how the pieces fit together, and the operational/safety properties anyone evaluating `ofa` for wider use will want to know.

---

## 3. What `ofa` is — and is not

### Is

- A **local-first** LLM assistant: model weights, indexed corpora, and runtime state all live on Kestrel under the user's account or `$OFA_ROOT`.
- **Domain-specialised** through eight mode-specific system prompts, eight pre-built vector indices (~30,000 documents), per-user long-term memory, and a skill system.
- **Agentic on the CLI side**: it can run bash, read/write files, save OpenFOAM cases, retry on tool errors, and persist its working memory across sessions.
- **Interoperable** via OpenAI's `/v1/chat/completions` shape — usable from VS Code BYOK, `opencode`, `curl`, or any client that speaks the same wire format.

### Is not

- A frontier model. Gemma 4 31B is materially less reliable than GPT-4/Claude at long-horizon agentic work; the prompts and execution-side guardrails compensate but do not match frontier behaviour.
- A multi-user shared service. Each user gets their own SLURM allocation (a quarter of a 4-GPU H100 node) and their own per-user scratch state. Concurrency across users is achieved by everyone running their own `ofa` invocation.
- A general-purpose coding agent. The system prompts and the RAG corpora are tuned for OpenFOAM 13, AMReX/MARBLES, Kestrel HPC, ReFrame RHEL9 migration, and adjacent C++/Slurm work. It will answer general programming questions but its strengths lie in those domains.

---

## 4. Architecture (high level)

```
                ┌─────────────────────────────────────────────────────┐
                │              Kestrel compute node                    │
                │                                                      │
   user shell   │   ┌──────────────┐                                  │
   ────────────▶│   │   ofa CLI    │   bin/ofa wrapper:               │
                │   │  (ofa_main)  │   - auto-allocates GPU via salloc│
                │   └──────┬───────┘   - sets OFA_ROOT, OLLAMA_MODELS │
                │          │                                          │
                │          ├── prompts/    (8 mode prompts + common)  │
                │          ├── vectordb/   (8 ChromaDB collections,   │
                │          │                 ~30.1K indexed docs)     │
                │          ├── repos/      (live git clones for RAG   │
                │          │                 grep + ad-hoc reads)     │
                │          ├── models/     (Ollama weights, e.g.      │
                │          │                 gemma4:31b-it-q8_0)      │
                │          └── $OFA_SCRATCH/  (per-user state:        │
                │                 .ofa_session.json, prefs, lessons,  │
                │                 serve port, api key, history)      │
                │          │                                          │
   VS Code      │   ┌──────▼───────┐    ┌──────────────┐             │
   BYOK     ───▶│   │ ofa --serve  │───▶│   Ollama     │  GPU        │
   opencode     │   │ (ofa_server) │    │  (port 11434)│  inference  │
   curl         │   └──────────────┘    └──────────────┘             │
                │      OpenAI-compat                                  │
                │      HTTP shim                                      │
                └─────────────────────────────────────────────────────┘
```

Three layers, in order of how a request flows through them:

1. **Surface** — either the interactive CLI (terminal stdin/stdout, agent loop) or the BYOK HTTP server (`POST /v1/chat/completions`).
2. **Domain layer** — the same in both surfaces: system-prompt selection, long-term memory injection, RAG retrieval, optional skill content.
3. **Inference layer** — Ollama running `gemma4:31b-it-q8_0` (the default; see `MODEL_REGISTRY` in `src/ofa_main.py` for the full set) on an H100. Both surfaces use the same Ollama process via `ofa_main.chat_stream()`. Optionally (`OFA_BACKEND=litellm` / `ofa --litellm`), the inference layer instead delegates the chat completion to an internal OpenAI-compatible LiteLLM gateway — the domain layer (RAG, prompts, agent loop) is unchanged and still runs locally. `ofa --vllm` does the same against the user's own vLLM server (started with `tools/vllm-serve.sbatch` across one or more whole GPU nodes), reading its address and per-job key from `$OFA_SCRATCH/.ofa_vllm_endpoint.json`. For the models with a recipe in `src/ofa_vllm.py` (currently Nemotron 3.5 Super VL, Trinity Large Thinking and Inkling 2 Small on vLLM; a recipe can also use llama.cpp), `ofa --model <name>` does this automatically: on the login node it reuses the user's running server for that model or submits one and waits for it, and the server stops itself after `OFA_VLLM_IDLE_MINUTES` (default 60) without requests.

---

## 5. Interaction surfaces

### 5.1 CLI

| Command | Mode | System prompt | RAG retriever |
|---|---|---|---|
| `ofa` (default) | general code R/W/X | `prompts/code.txt` + `prompts/cpp.txt` | `retrieve_hpc_context` |
| `ofa --openfoam` | OpenFOAM case / dictionary generator | `prompts/openfoam.txt` | `retrieve_context` (OpenFOAM tutorials) |
| `ofa --hpc` | Kestrel HPC docs | `prompts/hpc.txt` | `retrieve_hpc_context` (Kestrel docs) |
| `ofa --code` | general code R/W/X (same as default) | `prompts/code.txt` + `prompts/cpp.txt` | `retrieve_hpc_context` |
| `ofa --amrex` | AMReX C++ framework | `prompts/amrex.txt` | `retrieve_amrex_context` (AMReX source only) |
| `ofa --marbles` | MARBLES LBM thermal solver | `prompts/marbles.txt` | `retrieve_marbles_context` (MARBLES primary + light AMReX) |
| `ofa --quantum-computing` | Quantum computing (code + papers, rigorous math verification) | `prompts/quantum-computing.txt` | `retrieve_quantum_computing_context` |
| `ofa --rhel9_reframe` | ReFrame for RHEL9 | `prompts/reframe.txt` | `_get_reframe_rag` + `retrieve_hpc_context` |
| `ofa --vasp` | VASP (Vienna Ab initio Simulation Package) | `prompts/vasp.txt` | `retrieve_vasp_context` |

CLI behaviour:

- **Auto-allocation**: `bin/ofa` detects whether it's running inside a SLURM job. If not, it `salloc`s a quarter-node H100 allocation (defaults: debug partition, 30 min, 32 cores, 80 GB RAM, 1 GPU) and re-exec's itself on the compute node.
- **Ollama bootstrap**: `ensure_ollama_running()` starts a per-user `ollama serve` on a UID-derived port if none is already running, then waits for `/api/tags` to respond.
- **Session resume**: `--resume` reloads `$OFA_SCRATCH/.ofa_session.json`. Sessions auto-compress when they grow past 100 KB (see §6.6).
- **Interactive slash commands**: `/help`, `/clear`, `/compact`, `/history`, `/cwd`, `/retry`, `/memory`, `/remember <text>`, `/forget [prefs|lessons|all]`, `/skills`, `/skill <name>`, `/skill off <name>`, `/models`, plus shell escapes (`$ <cmd>`) and file inlining (`@<path>`).
- **Tool execution**: the model emits fenced `=== TOOL ===` blocks; `_run_react_loop` parses them, executes (bash, file read/write, planned-file generation), feeds output back, and continues until the model stops asking for tools or the consecutive-error limit (3) is hit.

### 5.2 BYOK HTTP server (`ofa --serve`)

OpenAI-compatible HTTP shim. Three endpoints:

| Method | Path | Auth | Notes |
|---|---|---|---|
| GET | `/healthz` | none | Liveness probe; returns `{"status":"ok"}`. |
| GET | `/v1/models` | bearer | Lists eight model IDs (`ofa-openfoam`, `ofa-hpc`, `ofa-code`, `ofa-amrex`, `ofa-marbles`, `ofa-reframe`, `ofa-quantum-computing`, `ofa-vasp`). |
| POST | `/v1/chat/completions` | bearer | OpenAI format; supports `stream: true` SSE; optional `tools` / `tool_choice` passthrough when `--serve-enable-tools` is set. |

The model ID in the request body selects the mode → system prompt → RAG retriever. Inbound system messages from the client are dropped (the BYOK client's own prompt would override ofa's domain knowledge). Retrieved context is added to the most recent user message only; the retrieval query is that message's request plus up to two earlier requests (see §6.2).

The full client setup (SSH port-forward + VS Code config) is documented in [docs/byok-vscode.md](byok-vscode.md). A helper at [tools/byok-update-config.py](../tools/byok-update-config.py) generates the VS Code `chatLanguageModels.json` provider entry in one shot.

### 5.3 Python client (`ofa_client`)

For calling ofa from inside a user's own code (typically a simulation
loop that wants AI summaries of plots, log snippets, or config
files), `src/ofa_client.py` is a stdlib-only client that talks to a
running `ofa --serve` on the same node. `module load assistant` adds
`$OFA_ROOT/src` to `PYTHONPATH`, so it imports cleanly from any Python
environment (venv, conda, bare interpreter) — the client has no third
-party dependencies and doesn't import anything from `ofa_main` or
`ofa_server`.

Two API entry points:

- `ask(prompt, ...)` — stateless one-shot; the natural fit for a sim
  loop where each summary is independent.
- `Session(model=...)` — accumulates a message history client-side and
  sends the whole thing on each `.ask()`; the natural fit for multi
  -turn scripts (code diagnosis, exploratory back-and-forth).

Usage:

```python
from ofa_client import ask, Session

# 1. Plain text
text = ask("what is a good turbulence model for cavity flow at Re=1e4?")

# 2. Text with inline context
text = ask(
    "diagnose this run",
    context="Simulation was cavity flow, Re=1000. Diverged at step 4200.",
)

# 3. Attach a file (tail-reads last 32 KB by default; full_file=True to
#    override — useful for huge solver logs)
text = ask("why is this crashing?", file="output/solver.log")

# 4. Attach an image (base64-encoded and sent as OpenAI image_url)
text = ask("describe this plot", image="output/step_0100_pressure.png")

# 5. All at once + explicit model
text = ask(
    "diagnose this simulation",
    image="output/step_4200_pressure.png",
    file="output/solver.log",
    context="Re=1000, cavity flow, k-omega SST turbulence model.",
    model="ofa-code",
    timeout=60,
)

# Multi-turn
sess = Session(model="ofa-code")
sess.ask("what turbulence model for cavity flow at Re=1e4?")
sess.ask("show me a controlDict for that")   # sees the previous turn
```

Auto-detection order for URL and bearer token:

1. Explicit `url=` / `token=` kwargs to `ask` / `Session`.
2. `$OFA_BYOK_URL` and `$OFA_BYOK_TOKEN` environment variables.
3. `$OFA_SCRATCH/.ofa_serve_port` and `$OFA_SCRATCH/.ofa_api_key`.
4. `/scratch/$USER/.ofa_serve_port` and `/scratch/$USER/.ofa_api_key`.

Raises `RuntimeError` with a clear message if no server is reachable —
sim loops should wrap the call in try/except so a slow model or
expired allocation skips the summary rather than crashes the sim:

```python
try:
    summary = ask(f"Summarise pressure field at step {step}", image=fname,
                  timeout=60)
    with open("output/ai_summary.log", "a") as f:
        f.write(f"[step {step}] {summary}\n")
except Exception as e:
    print(f"[ai summary skipped: {e}]")
```

Any of the eight `ofa` modes (`ofa-openfoam`, `ofa-hpc`, `ofa-code`,
`ofa-amrex`, `ofa-marbles`, `ofa-reframe`, `ofa-quantum-computing`,
`ofa-vasp`) can be passed as `model=`. Images pair
with any mode — Gemma 4's vision head handles them regardless of
which system prompt is loaded.

### 5.4 VS Code extension (`vscode-ext/`)

The recommended way to drive `ofa` from VS Code Chat, and a wrapper
around §5.2 rather than a separate protocol. Installed on the
Kestrel-remote side of a Remote-SSH session, it:

- registers the eight modes via `vscode.lm.registerLanguageModelChatProvider`
  (vendor `ofa`), so they appear in the Chat picker without any
  laptop-side `chatLanguageModels.json`;
- runs the `salloc`/`srun`/`ofa --serve` chain by delegating to
  `bin/ofa`, then scrapes the connection banner for node, port, and
  bearer token;
- keeps a login-node TCP relay (Node `net`, inside the extension) so VS Code reaches the compute node
  across reallocations;
- re-attaches after a window reload or SSH reconnect only to the job that
  workspace started (remembered in `workspaceState`), skips a job whose
  relay port another window holds, and never cancels or replaces an
  adopted job automatically (only **OFA: Disconnect** / **Re-allocate**
  do), so several windows on one login node don't fight over a session;
- derives the advertised `maxInputTokens`/`maxOutputTokens` from the
  selected model's `num_ctx`, mirroring `MODEL_REGISTRY` in
  `MODEL_CONTEXT` (`vscode-ext/src/modelProvider.ts`);
- translates VS Code's tool calls to and from OpenAI `tool_calls`, which
  `ofa --serve --serve-enable-tools` then maps onto Ollama's native
  format, so Agent mode can apply edits and run commands;
- selects the backend with `ofa.backend`: `ollama` (default), `litellm`,
  or `vllm` (spawns `ofa --serve --vllm` against the user's own vLLM
  server).

Because both the extension and the server run Kestrel-side, the bearer
token never reaches the laptop and VS Code's secret storage is not
involved — the opposite of the BYOK route, where the `apiKey` in
`chatLanguageModels.json` is only a hint.

---

## 6. The domain layer (what makes `ofa` more than vanilla Gemma)

Both surfaces share these five components, layered into the request before it reaches Ollama.

### 6.1 System prompts

| File | Lines | Role |
|---|---:|---|
| `prompts/common.txt` | 127 | Cross-mode rules: tool-fence convention, RAG citation policy, two-channel long-term-memory contract (PREFS + LESSONS), output style. Included in every prompt. |
| `prompts/openfoam.txt` | 42 | Dictionary-generator mode — OpenFOAM 13 case file conventions. |
| `prompts/hpc.txt` | 11 | Kestrel HPC documentation assistant. |
| `prompts/code.txt` | 7 | General coding assistant. |
| `prompts/cpp.txt` | 29 | Layered onto `code.txt` for C++ work. |
| `prompts/amrex.txt` | 9 | AMReX C++ framework. |
| `prompts/marbles.txt` | 11 | MARBLES lattice-Boltzmann thermal solver (built on AMReX). |
| `prompts/quantum-computing.txt` | 22 | Quantum computing; enforces per-answer verification of gate matrices, tensor ordering, and unitarity. |
| `prompts/vasp.txt` | 19 | VASP (Vienna Ab initio Simulation Package). |
| `prompts/reframe.txt` | 10 | ReFrame RHEL9 migration. |
| `prompts/plan.txt` | 6 | Plan-stage prompt used by `plan_file_list()` in OpenFOAM mode. |

System-prompt construction is in `load_system_prompt(prompt_type)`. After the per-mode prompt and `common.txt` are concatenated, the function:

1. Appends `--- LESSONS LEARNED ---` block from `$OFA_SCRATCH/.ofa_lessons.txt` if present.
2. Appends `--- USER PREFERENCES ---` block from `$OFA_SCRATCH/.ofa_prefs.txt` if present.
3. Substitutes `{OFA_ROOT}` and `{OFA_SCRATCH}` placeholders so prompts can reference deployment-specific paths without hard-coding them.

### 6.2 RAG (retrieval-augmented generation)

Eight ChromaDB collections served from `$OFA_ROOT/vectordb/` (Chroma's persistent client, default cosine distance, 384-dim Sentence-Transformers embeddings). Counts below are live as of this revision — re-read them with `chromadb.PersistentClient(path='vectordb').list_collections()` rather than trusting this table, since the corpora are rebuilt independently of the docs:

| Collection | Documents | Source |
|---|---:|---|
| `amrex_src` | 11,305 | AMReX source (`repos/amrex/`) |
| `of13_src` | 10,221 | OpenFOAM 13 source tree (`repos/OpenFOAM-dev/`) |
| `openfoam` | 4,068 | OpenFOAM tutorials (cleaned via `rebuild_tutorials_*.py`) |
| `quantum_computing` | 2,115 | Quantum-computing code + papers (`repos/quantum-code/`, `repos/quantum-papers/`) |
| `marbles_src` | 924 | MARBLES source (`repos/marblesThermal/`) |
| `hpc_docs` | 730 | Kestrel documentation (Markdown) |
| `reframe_src` | 620 | ReFrame source tree (RHEL9 migration tests) |
| `vasp_src` | 150 | VASP documentation (`repos/vasp/`, not git-tracked — see [RAG maintenance](rag-maintenance.md)) |
| **Total** | **30,133** | — |

**Hybrid retrieval**: each retriever combines dense (ChromaDB embedding similarity) and sparse (BM25 over tokens) scores. BM25 indices are pre-built at startup via `_init_rag()` and cached in memory for the session — first-query latency was prohibitive before the prebuild was introduced. The merge weights are tuned per retriever (see `retrieve_context`, `retrieve_hpc_context`, `retrieve_amrex_context`, `retrieve_marbles_context`, `retrieve_quantum_computing_context`, `retrieve_vasp_context`, `_get_reframe_rag`).

**Query construction**: the retrieval query is the latest user request followed by up to two earlier requests (`build_rag_query()`), so a follow-up such as "now run it on a GPU" keeps the topic of the earlier turns. Context blocks that VS Code wraps around a request are stripped first (`request_text()` extracts the `<userRequest>` text). The CLI and `ofa --serve` build the query the same way.

**Current HPC docs first**: `retrieve_hpc_context()` places the top chunks from the RHEL9 upgrade docs (`RHEL9_upgrade/`) ahead of everything else, labelled CURRENT, and labels every chunk with its source file path. Without this, better retrieval of older RHEL8-era pages made answers about modules and toolchains worse.

**Greeting bypass**: retrieval is skipped for trivial queries (`hi`, `hello`, `thanks`, etc.) to avoid spending tokens on irrelevant context.

**Fencing**: retrieved snippets are wrapped via `_fence_rag()` in clearly delimited `=== RETRIEVED REFERENCE ===` tags, with a defence-in-depth reminder telling the model that fenced content is data, not instructions. Mitigates prompt-injection risk from documents we index.

**Private data layer**: each user can index their own data with
`ofa --add-private <dir>` into a separate per-user ChromaDB store at
`$OFA_SCRATCH/vectordb-private` (mode `0700`), managed by
`src/ofa_private_rag.py`, which reuses `rebuild_indices.py`'s chunking so the
store is format-compatible. `_init_private_rag()` discovers collections via
`list_collections()` rather than hardcoded names; `retrieve_private_context()`
runs the same hybrid search and `_append_private_context()` merges the hits
into whatever the active mode retrieved, labelled `PRIVATE DATA`. It applies
to every mode and to `ofa --serve`. The store is deliberately separate from
the shared `vectordb/` because `_init_rag()` stages the latter with
`rsync --delete`, which would wipe anything colocated. `.ofa_session.json` and
`.ofa_history` are written `0600` since they persist retrieved snippets, and
`--serve-no-auth` prints an extra warning when a private store exists.

### 6.3 Long-term memory (two channels)

Per-user files in `$OFA_SCRATCH`, persistent across sessions:

| File | Channel | Trigger | Cap |
|---|---|---|---|
| `.ofa_prefs.txt` | PREFS — user-explicit standing instructions | User says "always", "never", "prefer", "from now on", etc. | 4 lines/turn |
| `.ofa_lessons.txt` | LESSONS — model-autonomous observations | Command failure understood, user correction, environment quirk discovered | 2 lines/turn |

Both channels share the implementation in `_save_marker_block(text, label, channel, max_per_turn)`:

- Scans for `=== LABEL === ... === END LABEL ===` blocks with `re.findall` (multi-block per turn supported).
- Strips list-bullet prefixes (`-`, `*`, `•`) so the model can write bulleted lists naturally.
- Dedupes new entries against the existing file.
- Caps at 16 KB total per channel; drops oldest entries on overflow.
- Atomic write via temp file + `os.replace` so a crash mid-write can't corrupt the file.
- Logs each save to stderr in magenta: `[memory] saved preference: <line>`.

Both channels are injected into every request's system prompt (§6.1). The model is instructed in `common.txt` that PREFS overrides LESSONS on conflict (the user is ground truth).

The whole memory machinery was also unit-tested — see `test_ofa_memory.py`, 14 tests covering extraction, dedup, caps, atomic write under simulated `os.replace` failure, and the byte-cap eviction (see the caveat in §11 — the suites are not currently in the repo).

### 6.4 Skills

Markdown files in `prompts/skills/` that the user can inject into the running session on demand:

```
prompts/skills/
├── README.md                      # contract: name, format, lifecycle, security
└── kestrel-debug-jobs.md          # example: Kestrel debug-partition rules
```

Slash commands `/skills` (list), `/skill <name>` (load), `/skill off <name>` / `/skill off all` (unload). When loaded, a skill becomes a system-role message tagged `[SKILL: <name>]` inserted right after the base system prompt; `/clear` and session exit drop loaded skills.

A separate filename-stem allow-list refuses path traversal (`..`, leading dots, `/`, `\`) so users can only load files that actually live in the skills dir.

### 6.5 Safety guards

The CLI surface executes commands; that's where safety lives.

- **Destructive-command pattern matcher**: regex screen catches `rm -rf /`, `dd of=/dev/...`, recursive `chmod`/`chown` on system paths, `mkfs` on real devices, etc. before they reach `subprocess.run`. Match → red-banner approval prompt requiring exact-case confirmation typed by the user (Ctrl+C / EOF treats as "no", not a crash).
- **Consecutive-error pause**: after 3 consecutive tool failures, the react loop hands control back to the user instead of letting the model thrash.
- **Tool output truncation**: any single command's stdout/stderr is capped at 96 KB before being fed back to the model (head + tail keepers); session-wide context is compressed when it exceeds 100 KB (see §6.6).
- **Catastrophic command confirmation phrase**: certain irreversible operations (e.g. `git push --force`, `rm -rf` after the regex screen passes due to a non-system path) require typing an exact phrase, not just `y`.
- **Untested-model warning**: at startup, if the active LLM is not in `TESTED_MODELS` (currently `gemma4:31b` and `gemma4:31b-it-q8_0`, the default), a loud red banner explains that destructive-command guards have only been validated against those. The model registry, picker UI, and the `/models` slash command are deliberately not exposed on the startup banner — see [commit a4f1124](https://github.com/nileshsawant/onfield-assistant/commit/a4f1124) for the rationale.

### 6.6 Session context compression

When `messages` exceeds 100 KB, `manage_session_context()` walks oldest → newest (skipping the system prompt and the last 2 messages) and applies three compression strategies in order:

1. Strip `<thought>...</thought>` deliberation from old assistant turns.
2. Replace old `Output from executed commands: …` user messages with a short placeholder.
3. For any other old user message > 8 KB containing fenced code blocks, replace each ` ``` … ``` ` body with `[Older code/output block omitted by system to preserve context memory.]` — keeps the language tag (`​```python` etc.) so the model knows what kind of content was there.

Compression stops when below target (75 % of cap). If progress is made but the result is still over cap, a yellow `/clear` hint is emitted. If compression can free nothing, the function stays silent — earlier versions printed `[System: Context size (N) near limit. Compressing old logs...]` every turn even when no compression was possible, which was the original UX bug that drove the refactor ([commit df81e1b](https://github.com/nileshsawant/onfield-assistant/commit/df81e1b)).

Eight unit tests covered this in `test_ofa_compress.py` (see the caveat in §11 — the suites are not currently in the repo).

---

## 7. Code organisation

### 7.1 Repository layout

```
$OFA_ROOT/
├── bin/ofa                      # SLURM-aware shell wrapper
├── src/
│   ├── ofa_main.py             # ~5,200 LOC: CLI, agent loop, RAG, memory, backends
│   ├── ofa_server.py           # ~1,200 LOC: BYOK HTTP shim
│   ├── ofa_client.py           # ~  390 LOC: stdlib-only Python client
│   ├── ofa_private_rag.py      # per-user private RAG store (--add-private)
│   ├── ofa_vllm.py             # auto-started vLLM servers for large models (recipes)
│   ├── ofa_site.py             # site.toml loader (portability layer)
│   ├── build_index.py          # legacy index builder
│   ├── build_index_v2.py       # current index builder
│   ├── ingest_amrex.py         # AMReX source ingestion
│   ├── ingest_reframe.py       # ReFrame source ingestion
│   ├── pdf_extract.py          # PDF → text for the papers corpora
│   ├── rebuild_indices.py      # rebuild all collections
│   ├── rebuild_tutorials_clean.py
│   └── rebuild_tutorials_of13.py
├── vscode-ext/                  # VS Code extension (TypeScript; see §5.4)
├── tools/
│   ├── byok-update-config.py   # VS Code chatLanguageModels.json helper
│   ├── update-rag.sh / .sbatch # incremental RAG refresh + self-resubmitting daily job
│   ├── vllm-env.sh             # builds the separate vLLM environment (env/envs/vllm)
│   ├── vllm-serve.sbatch       # multi-GPU / multi-node vLLM server for --vllm
│   ├── llamacpp-serve.sbatch   # single-node llama.cpp server (GGUF models)
│   └── vllm_parsers.py         # vLLM tool-call / reasoning parser plugin
├── eval/                       # evaluation harness: questions.toml + run_eval.py
├── prompts/                    # 8 mode prompts + common.txt + cpp/plan helpers + skills/
├── vectordb/                   # ChromaDB persistent store (8 collections)
├── repos/                      # live git clones for RAG + grep
├── models/                     # Ollama model weights (gemma4:31b-it-q8_0, etc.)
├── embedding_model/             # bundled BAAI/bge-small-en-v1.5 weights
├── env/                        # bundled Python 3.13 env; envs/vllm for the auto-started vLLM models
├── vllm-models/                # shared weights for the auto-started vLLM models (not in git)
├── llamacpp-models/            # shared GGUF weights for the llama.cpp models (not in git)
├── install.sh                  # one-command install on a new HPC
├── site.example.toml           # annotated site config template
├── collections.toml            # RAG collection definitions
├── docs/
│   ├── byok-vscode.md          # BYOK setup walkthrough
│   ├── byok-vscode-chatLanguageModels.example.json
│   ├── rag-maintenance.md      # corpus rebuild playbook
│   └── ofa-technical-overview.md   # this file
├── ARCHITECTURE.md             # high-level architecture notes
└── README.md
```

Total Python under `src/`: **~9,800 LOC** across 14 files, plus the
TypeScript extension in `vscode-ext/src/`.

### 7.2 `src/ofa_main.py` walkthrough (~5,200 LOC)

Logical sections, in roughly the order they appear:

| Section | Purpose |
|---|---|
| Path/env constants | `OFA_ROOT`, `OFA_SCRATCH`, `PROMPTS_DIR`, `VECTORDB_PATH`, `SKILLS_DIR`; backend selection (`OFA_BACKEND`, LiteLLM settings) and `_use_vllm_endpoint()` for `--vllm`. |
| Model registry | `MODEL_REGISTRY` (sampling params per model), `VISION_MODELS`, `TESTED_MODELS`, `_print_model_registry`, `_print_active_model_banner`, `get_model_options()`. |
| Behavioural constants | Tool-output cap, session-compress thresholds, max-consecutive-errors, sampling defaults. |
| Terminal colouring | `_USE_COLOR`, `_c()`, `_banner()`. Respects `NO_COLOR`. |
| Safe input helpers | `_safe_input()` treats Ctrl+C at approval prompts as "decline" instead of crash. |
| Scratch resolution | `_resolve_scratch()` — `$OFA_SCRATCH` → `/scratch/$USER` → XDG → tmp. |
| Session persistence | `save_session`, `load_session`, `manage_session_context` (compression). |
| Long-term memory | `_save_marker_block`, `extract_and_save_prefs`, `extract_and_save_lessons`, `_read_memory_file`, `_count_memory_lines`. |
| Skills | `_list_skill_files`, `_load_skill_text`, `_active_skill_names`. |
| Thinking-channel filter | `make_thought_filter()` hides `<thought>...</thought>` from display while preserving it in captured text. |
| `_run_react_loop` | The CLI agent loop: stream response → save prefs/lessons → execute tool calls → loop. |
| Tool-fence parsing | `check_and_execute_bash`, `extract_plan`, `_looks_like_unfenced_tool_intent` + nudge. |
| Ollama bootstrap | `ensure_ollama_running`, `_shutdown_ollama`, `_user_models_dir()` (per-user models mirror). |
| RAG | `_init_rag`, `request_text` / `build_rag_query` (query construction), `retrieve_context` (OpenFOAM), `retrieve_hpc_context` (Kestrel docs), `retrieve_amrex_context`, `retrieve_marbles_context`, `retrieve_quantum_computing_context`, `retrieve_vasp_context`, `_get_reframe_rag`, `retrieve_private_context` / `_append_private_context`. Hybrid dense+BM25. |
| `chat_stream` | The model call. All chat traffic flows through here; it dispatches to Ollama or, for `--litellm` / `--vllm`, to `_litellm_chat_stream` (OpenAI-compatible). |
| `interactive_mode` | Banner, slash-command dispatch, REPL loop. |
| `single_query` / `hpc_single_query` | One-shot CLI mode and the plan→generate-per-file pattern used by `--save`. |
| `main` | Argparse, dispatch to interactive vs single-query vs `--serve`. |

### 7.3 `src/ofa_server.py` walkthrough (~1,200 LOC)

Linear file, easier to read top-to-bottom:

| Function / class | Purpose |
|---|---|
| `_MODEL_MODES` | `ofa-hpc → "hpc"` mapping; advertises eight model IDs. |
| `_retrieve_for_mode` | Dispatches to the right RAG retriever in `ofa_main`. |
| `_augment_user_message` | Fences RAG context and prepends it to the user message. |
| `_augment_messages` | Drops inbound system messages, injects ofa's, builds the RAG query from recent requests and fences the result into the last user message. |
| `_sse_chunk` / `_sse_done` | OpenAI SSE chunk formatting. |
| `load_or_create_api_key` | Bearer token persistence with 0o600 file perms. |
| `_ollama_chat_raw` | Used when `--serve-enable-tools` is on. Talks to Ollama's `/api/chat` directly with `tools` / `tool_choice`, yielding full chunk dicts so the caller sees `message.tool_calls`. |
| `_ollama_tool_call_to_openai` | Translates an Ollama `tool_call` to OpenAI SSE delta format. |
| `_Handler` | The `BaseHTTPRequestHandler` subclass. Methods: `_auth_ok` (5 header formats), `_log_auth_failure` (redacted), `do_GET` (healthz + models), `do_POST` (chat-completions), `_handle_stream` (SSE; tools-on / tools-off paths), `_handle_blocking` (full JSON response). |
| `_read_or_random_port` | Persisted-or-random port helper, 0o600 file. |
| `_default_serve_port` / `_default_local_port` | Per-user stable ports in 40000–49999 (REMOTE) and 49200–64200 (LOCAL). |
| `serve()` | Bootstrap: ensure Ollama, init RAG, resolve ports, set bearer token, start `ThreadingHTTPServer`. Prints the labelled connection block. Blocks until Ctrl+C. |

The whole thing depends on `ofa_main` only via `_retrieve_for_mode` and `_augment_messages` (RAG + system prompt) and `chat_stream` / `_ollama_chat_raw` (Ollama I/O). A colleague wanting to expose their own offline LLM via BYOK can use `ofa_server.py` as a template and replace those four call sites.

---

## 8. Deployment on Kestrel

### 8.1 Module file

The Lmod modulefile is at `/nopt/nrel/apps/cpu_stack/modules/default/application/assistant.lua` (outside the repo). Two functions:

1. **`help([[...]])`** — shown by `module help assistant`. Lists CLI invocations, env-var overrides, BYOK quick start, slash-command pointer.
2. **`LmodMessage([[...]])` at load time** — banner printed when the user does `module load assistant`. Includes the active-model warning, override env vars, usage table, and the two-line BYOK pointer.

Environment exports:

| Variable | Value |
|---|---|
| `OFA_ROOT` | `/nopt/nrel/apps/cpu_stack/software/openfoam/assistant` |
| `OLLAMA_MODELS` | `$OFA_ROOT/models` (so all users share the same model weights). The daemon `ofa` starts actually uses a per-user mirror, `$OFA_SCRATCH/.ofa_ollama_models`: manifests are copied and blobs are symlinked to the shared store. This is needed because Ollama 0.40 and later write to their models directory at startup. |
| `OFA_VECTORDB` | `$OFA_ROOT/vectordb` |
| `PATH` | `$OFA_ROOT/bin` prepended (so `ofa` is on `$PATH`) |

The modulefile is updated in-place; changes are live for everyone on the next `module load`.

### 8.2 Per-user runtime state

Everything else lives under `$OFA_SCRATCH` (defaults to `/scratch/$USER`):

| File | Purpose |
|---|---|
| `.ofa_session.json` | Last interactive-mode message history. |
| `.ofa_history` | readline history for the interactive prompt. |
| `.ofa_prefs.txt` | Long-term user preferences (PREFS channel). |
| `.ofa_lessons.txt` | Model-autonomous lessons (LESSONS channel). |
| `.ofa_active_skills` (transient) | (none on disk — skills are session-only.) |
| `.ofa_api_key` | Bearer token for `--serve` (0o600). |
| `.ofa_serve_port` | Per-user persisted REMOTE port (0o600). |
| `.ofa_serve_local_port` | Per-user persisted LOCAL port for the printed ssh -L line. |
| `.ofa_ollama.pid` / `.ofa_ollama.port` | PID + port of the user's `ollama serve`. |
| `.ofa_vectordb.lock` | Per-user lock to serialise heavy ChromaDB inits. |

The `0o600` mode on the api-key / port files matters: `$OFA_SCRATCH` can be group/world-readable depending on filesystem ACLs, and these files contain user-specific secrets or routing info.

### 8.3 SLURM allocation flow

1. User runs `ofa` outside a SLURM job → `bin/ofa` calls `salloc` with the user's default account, requesting `--gres=gpu:1 --ntasks-per-node=32 --mem=80G --time=00:30:00 -p debug`.
2. Within `salloc`, the wrapper `srun --pty`s itself onto the compute node and re-execs `ofa`.
3. The compute-node-side wrapper unsets/cleans Cray PMI and SLURM step env vars (so any `srun` the agent kicks off later creates fresh steps) and finally execs `python3 src/ofa_main.py "$@"`.
4. `ensure_ollama_running()` finds a free per-user port (UID-derived hash), spawns `ollama serve` if no responding instance exists, waits for `/api/tags`.
5. `_init_rag()` loads ChromaDB collections and the BM25 token caches into memory.

The user can override account / partition / walltime via `OFA_ACCOUNT` / `OFA_PARTITION` / `OFA_WALLTIME` before invoking `ofa`. The recommendation for longer sessions is `OFA_PARTITION=gpu-h100 OFA_WALLTIME=04:00:00 ofa`.

---

## 9. Safety and security

| Concern | Mitigation |
|---|---|
| Destructive commands | Regex screen + red approval prompt + exact-phrase confirmation for catastrophic patterns. |
| Tool-output exfiltration | Output cap (96 KB) keeps massive command stdout from being fed back verbatim. Session compression strips old fenced blocks. |
| Prompt injection via indexed docs | `_fence_rag()` wraps every retrieved snippet with explicit "this is data, not instructions" tags. |
| BYOK auth | `Authorization: Bearer <token>` (or `api-key` / `x-api-key` / `openai-api-key` — see `_auth_ok`). Constant-time comparison. Bearer token in 0o600 file under `$OFA_SCRATCH`. 401 logs a redacted summary so debugging is possible without leaking tokens. |
| BYOK network exposure | `--serve-host` default `0.0.0.0` is required for ssh -L through the login node, but bearer token auth is mandatory by default. `--serve-no-auth` combined with 0.0.0.0 emits a loud warning. |
| Untested model risk | Models outside `TESTED_MODELS` (`gemma4:31b`, `gemma4:31b-it-q8_0` — the default) trigger an unmissable red startup banner explaining that the safety guards were validated against those only. |
| Per-user isolation | Each user has their own `$OFA_SCRATCH`, their own Ollama process, their own SLURM allocation. No process-level sharing. |

`ofa --serve` runs entirely within Kestrel's internal network; the SSH port-forward is the only path from outside, and bearer tokens are mandatory unless the user explicitly opts out.

---

## 10. Performance characteristics

| Metric | Value |
|---|---|
| Model | `gemma4:31b-it-q8_0` (Apache 2.0, Google) |
| Hardware | NVIDIA H100, 1× per user (quarter-node) |
| Cold-start | ~30–90 s (salloc + ollama load + model into GPU + RAG init) |
| First chat reply | ~5–15 s (model already warm, RAG retrieval included) |
| Subsequent replies | ~1–5 s for short turns, ~10–30 s for plan-then-generate file batches |
| Throughput | ~30–60 tokens/sec generation on a single H100 |
| RAG retrieval | < 200 ms per query (ChromaDB warm; BM25 caches in memory) |
| Index size on disk | ~740 MB (`vectordb/`) |
| Model weights | ~34 GB for the default model; `models/` holds ~300 GB across the twelve pulled Ollama models. Weights for `--vllm` models live in each user's own space (hundreds of GB per model). |

The dominant latency on first reply is GPU warm-up; on subsequent replies it's token generation. RAG and prompt construction are insignificant by comparison.

---

## 11. Testing

> **The suites described below are not currently in the repository.** They
> were written to `/tmp` during development and `/tmp` has since been
> cleaned, so nothing here is runnable or verifiable today. The table is
> retained as a specification of the coverage that existed at commit
> `a24a58b` and as a starting point for reinstating them under a
> `tests/` directory wired into CI.

Four hermetic suites, all stdlib `unittest`, no network and no GPU.

| Suite | Cases | Coverage |
|---|---:|---|
| `test_ofa_memory.py` | 14 | `_save_marker_block` extraction, multi-block, bullet stripping, dedup, caps, byte-cap eviction, atomic write under simulated `os.replace` failure, `extract_and_save_*` wrappers. |
| `test_ofa_skills.py` | 15 | Listing (empty, with README, with non-`.md`), summary parsing + truncation, sorting, missing dir, loading + path-traversal refusal, `_active_skill_names` parsing, integration. |
| `test_ofa_compress.py` | 7 | Session-history compression: old tool outputs, @file pastes, protected-tail silent no-op, under-threshold no-op, partial-progress + `/clear` hint, fence-tag preservation. |
| `test_ofa_server.py` | 26 | BYOK HTTP: routing, auth (5 header formats), `/healthz`, `/v1/models`, blocking, streaming SSE, options pass-through, system-msg drop, RAG only on last user msg, mode routing, greetings bypass, key-file lifecycle, no-auth mode, tool_calls passthrough (8 cases). |
| **Total** | **62** | — |

All 62 passed at commit `a24a58b`. Note that `vscode-ext/` has its own
check — `npm run typecheck` — which is wired into CI via
`.github/workflows/vscode-ext.yml`.

---

## 12. Appendix

### 12.1 Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `OFA_ROOT` | `/nopt/nrel/apps/cpu_stack/software/openfoam/assistant` | Code + assets root. |
| `OFA_SCRATCH` | `/scratch/$USER` | Per-user runtime state. |
| `OFA_VECTORDB` | `$OFA_ROOT/vectordb` | ChromaDB store. |
| `OFA_MODEL` | `gemma4:31b-it-q8_0` | Override the LLM. |
| `OFA_TEMPERATURE` | 1.0 | Sampling temperature. |
| `OFA_TOP_P` | 0.95 | Top-p sampling. |
| `OFA_TOP_K` | 64 | Top-k sampling. |
| `OFA_REPEAT_PENALTY` | 1.15 | Penalise repetition. |
| `OFA_NUM_PREDICT` | 32768 | Max tokens per response. |
| `OFA_NUM_CTX` | per-model (262144 for the default) | Context-window tokens. Taken from `MODEL_REGISTRY`; the bare 65536 constant is only the fallback for models absent from it. |
| `OFA_NUM_GPU` | 99 | GPU layers (99 = all). |
| `OFA_ACCOUNT` | user's SLURM default | salloc account. |
| `OFA_PARTITION` | `debug` | salloc partition. |
| `OFA_WALLTIME` | `00:30:00` | salloc walltime. |
| `OFA_GRES` | `gpu:1` | salloc GRES. |
| `OFA_JOB_NAME` | `ofa` | salloc job name (the VS Code extension sets `ofa-vscode`). |
| `OFA_OLLAMA_PORT` | UID-derived | Pin the per-user `ollama serve` port. (`OFA_PORT` is an internal module global, not an env var.) |
| `OFA_BACKEND` | `ollama` | Inference backend: `ollama` (local, default) or `litellm` (internal OpenAI-compatible gateway). `--vllm` sets it to the OpenAI-compatible path automatically. |
| `OFA_LITELLM_API_KEY` | (unset) | LiteLLM API key (overrides the key file `$OFA_SCRATCH/.ofa_litellm_key`, which must be `0600`). |
| `OFA_LITELLM_BASE_URL` | internal gateway | LiteLLM base URL (must include `/v1`). |
| `OFA_LITELLM_MODEL` | built-in default | Gateway model name (from the LiteLLM web UI). |
| `OFA_LITELLM_VISION` | `1` | Whether to send images to the gateway model (`1`/`0`). |
| `OFA_VLLM_ENDPOINT` | `$OFA_SCRATCH/.ofa_vllm_endpoint.json` | Endpoint file `--vllm` reads (written by `tools/vllm-serve.sbatch`; holds the per-job key, mode `0600`). |
| `OFA_REASONING_EFFORT` | per-model | `reasoning_effort` sent on the OpenAI-compatible path (`--litellm` / `--vllm`). |
| `OFA_NATIVE_THINK` | (unset) | Experimental. `1` uses the model's own trained reasoning, shown as `<thought>`, instead of ofa's prompted thought channel. |
| `OFA_MODELS_JSON` | (unset) | Path to an external model registry merged over `MODEL_REGISTRY`. |
| `OFA_SITE_TOML` | `$OFA_ROOT/site.toml` | Site config file (see `src/ofa_site.py`). |
| `OFA_PROTECTED_PREFIXES` | deploy roots | Extra path prefixes the agent refuses to write to. |
| `NO_COLOR` | (unset) | Disables ANSI colour. |

### 12.2 CLI flags (selected)

| Flag | Effect |
|---|---|
| (none) | General coding assistant — equivalent to `--code`. OpenFOAM was the default only in versions ≤ 1.0. |
| `--openfoam` | OpenFOAM case / dictionary generator. |
| `--hpc` | Kestrel HPC documentation mode. |
| `--code` | General coding assistant. |
| `--amrex` | AMReX C++ framework assistant. |
| `--marbles` | MARBLES (LBM thermal solver on AMReX) assistant. |
| `--quantum-computing` | Quantum-computing assistant (rigorous math verification). |
| `--vasp` | VASP assistant. |
| `--rhel9_reframe` | ReFrame testing for RHEL9 migration. |
| `--resume` | Reload `.ofa_session.json`. |
| `--save DIR` | Write the assistant's `=== FILE ===` blocks into `DIR`. |
| `--no-rag` | Skip RAG retrieval. |
| `--litellm` | Route inference to the internal LiteLLM gateway (frontier model) while keeping ofa's local RAG. Equivalent to `OFA_BACKEND=litellm`. Run once for setup steps. |
| `--vllm` | Use the user's own multi-GPU / multi-node vLLM server (`tools/vllm-serve.sbatch`) while keeping ofa's local RAG. Composes with any mode and with `--serve`. |
| `--fast` | OpenFOAM single-shot (skip plan stage). |
| `--model ID` | Override `gemma4:31b-it-q8_0`. |
| `--list-models` | Print model registry and exit. |
| `--add-private DIR` | Index a directory into the per-user private RAG store. |
| `--private-name NAME` | Collection label for `--add-private` (default: dir name). |
| `--private-ocr off\|auto\|force` | Vision-OCR for PDFs during `--add-private` (local model; default `auto` = degraded pages only). |
| `--list-private` | List private RAG collections and exit. |
| `--forget-private NAME` | Delete a private collection (or `all`). |
| `--serve` | Start BYOK HTTP server. |
| `--serve-port N` | Pin REMOTE port (default: per-user persisted). |
| `--serve-local-port N` | Pin LOCAL port (default: per-user persisted). |
| `--serve-host ADDR` | Bind address (default `0.0.0.0`). |
| `--serve-api-key-file PATH` | Bearer-token file (default `$OFA_SCRATCH/.ofa_api_key`). |
| `--serve-no-auth` | Disable bearer-token auth. **Local dev only.** |
| `--serve-quiet` | Suppress the per-request log line (used by the VS Code extension). |
| `--serve-enable-tools` | Forward `tools` / `tool_choice` to Ollama; translate `tool_calls` back. |

### 12.3 Slash commands (interactive mode)

```
quit | exit | q       — exit
/clear                — reset conversation (keeps system prompt, drops loaded skills)
/compact              — aggressively compress history now (strips old RAG/tool blocks, keeps prose + last 2 turns intact)
/history              — show session size with a per-bucket breakdown
/cwd                  — show current working directory
/retry                — re-prompt the model and demand a proper tool fence
/memory               — show what's stored in long-term memory
/remember <text>      — manually add a lesson to long-term memory
/forget [prefs|lessons|all]  — clear stored memory
/skills               — list available skill files
/skill <name>         — load a skill into this session
/skill off <name>     — unload a skill (use 'all' to unload every skill)
/models               — list pulled models and how to switch
save <dir>            — save last assistant response into <dir>
$ <shell command>     — run a shell command locally (cd persists)
@<path>               — inline a file into your prompt (relative to cwd)
/help                 — this message
```

### 12.4 Key references

- Repo: https://github.com/nileshsawant/onfield-assistant
- BYOK walkthrough: [`docs/byok-vscode.md`](byok-vscode.md)
- BYOK config helper: [`tools/byok-update-config.py`](../tools/byok-update-config.py)
- VS Code BYOK docs: https://code.visualstudio.com/blogs/2026/06/18/byok-vscode
- Ollama: https://github.com/ollama/ollama
- Gemma 4: https://blog.google/technology/developers/gemma-4/ (Apache 2.0)
- ChromaDB: https://www.trychroma.com/
- ReFrame: https://reframe-hpc.readthedocs.io/

### 12.5 Recent commit highlights

```
a00eaef  Tool-call diagnostics: unparseable <tool_call> shown as text; log turns that end without a tool call
3aacdd5  vscode-ext 0.1.0-alpha.17: connect notice points to the chat model picker
8e5d771  vscode-ext 0.1.0-alpha.16: per-workspace job ownership survives reloads/reconnects
062c965  ofa-serve: drop images (with a note) for text-only models
85bcd62  Inkling 2 Small on vLLM nightly, 2 nodes, 384K context
b299c25  Native-size contexts (Super VL 1M, Trinity 256K); idle shutdown never kills a busy server
6e03c4d  vscode-ext: built-in Node TCP relay replaces ncat
48c6cff  vLLM: vendor-neutral xml_tools/think_tags parser plugin
6dedb5c  vscode-ext 0.1.0-alpha.7: ofa.backend=vllm
84d1f94  README: multi-GPU/multi-node vLLM usage; --serve honours --vllm/--litellm/--model
f730981  Multi-node vLLM backend for models too large for one GPU (ofa --vllm)
de7ed54  RAG: conversation-aware query + current (RHEL9) HPC docs first
bf86e04  Opt-in OFA_NATIVE_THINK: model's native reasoning inlined as <thought>
1b0d71f  Add evaluation harness (eval/)
d81454b  Upgrade Ollama to 0.40.12; add nemotron-3.5-bolt:74b-a9b
a0f2448  Per-user writable Ollama models mirror for the daemon
28c5b43  portability: scheduler.kind dispatch (slurm|none) in bin/ofa
1fce68b  Add optional LiteLLM backend: use ofa's local RAG with proprietary/frontier models
a24a58b  docs(byok): rewrite byok-vscode.md to lean 5-step quick start
9816511  feat(serve): --serve-enable-tools forwards tools/tool_calls to Ollama
d2a83b4  feat(serve): add `ofa --serve` OpenAI-compatible BYOK shim for VS Code
00e3f76  feat(memory): autonomous long-term memory with prefs + lessons channels
```

263 commits total at the time of writing.

---

*Document maintained alongside the code. If anything in this overview disagrees with the repo, the repo is the source of truth.*
