# Local LLM Setup (Ollama on Windows)

This guide installs and checks the two local models my-first-rag uses: `qwen3:4b-instruct` writes the answers and `bge-m3` makes the embeddings (English and Chinese; it runs on the CPU so the LLM keeps the GPU). `nomic-embed-text` is a faster, English-only alternative. It targets Windows 11 with an NVIDIA GPU. The reference machine is an i7-10750H with a GTX 1650 Ti (4 GB VRAM) and 32 GB RAM.

When you finish, you will have:

- Ollama running on `127.0.0.1:11434`
- both models downloaded and running on the GPU
- the measured speed and citation behaviour written down for Phase 0 (DL-0.2 and DL-0.3 in [deliverables.md](deliverables.md))

Related decisions: D-03 and D-04 in [plan.md](plan.md).

---

## 1. Check the GPU driver

1. Open PowerShell and run:
   ```powershell
   nvidia-smi
   ```
2. You should see a table that names `NVIDIA GeForce GTX 1650 Ti` and shows a `Driver Version` and a `CUDA Version`.
3. If the command is missing or the driver is old, install the latest **Game Ready** or **Studio** driver from https://www.nvidia.com/Download/index.aspx and reboot.

> Ollama ships its own CUDA runtime, so you do **not** need the CUDA Toolkit. You only need an up-to-date driver.

## 2. Make sure Ollama will use the NVIDIA GPU

Laptops like this one also have an Intel integrated GPU, so Windows may pick the wrong one. You fix this after installing Ollama, in step 3.5.

Also keep the laptop **plugged in** while you use it. On battery the GPU slows down a lot.

## 3. Install Ollama

Option A uses the installer:

1. Download `OllamaSetup.exe` from https://ollama.com/download/windows.
2. Run it. No admin rights are needed, because it installs for your user only.

Option B uses winget:

```powershell
winget install --id Ollama.Ollama -e
```

Then:

3. Ollama starts by itself. You will see a llama icon in the system tray, and it starts again every time you log in.
4. Open a **new** PowerShell window and check the install:
   ```powershell
   ollama --version
   ```
   It should print something like `ollama version is 0.x.y`.
5. Set Windows to use the NVIDIA GPU for Ollama:
   1. Go to **Settings → System → Display → Graphics**.
   2. Click **Add desktop app**, browse to `%LOCALAPPDATA%\Programs\Ollama\`, and add both `ollama.exe` and `ollama app.exe`.
   3. Set each one to **High performance (NVIDIA GeForce GTX 1650 Ti)**.

## 4. (Optional) Set environment variables

Set these in **Settings → System → About → Advanced system settings → Environment Variables → User variables → New**. Afterwards, **quit Ollama from the tray icon and start it again** so it picks up the change.

| Variable | Value | Why |
|---|---|---|
| `OLLAMA_HOST` | `127.0.0.1:11434` | This is already the default. Never set it to `0.0.0.0`, because that exposes Ollama to your network (D-15). |
| `OLLAMA_MODELS` | e.g. `D:\ollama\models` | Only if you want the models on another drive. The default is `%USERPROFILE%\.ollama\models`. |
| `OLLAMA_MAX_LOADED_MODELS` | `2` | Keeps the LLM and the embedding model loaded together. Both fit in 4 GB at these sizes. |
| `OLLAMA_KEEP_ALIVE` | `30m` | Keeps models in VRAM between questions, so you don't wait for a reload each time. |
| `OLLAMA_FLASH_ATTENTION` | `1` | Recommended. Needed for the quantized KV cache below. |
| `OLLAMA_KV_CACHE_TYPE` | `q8_0` | Recommended. Halves the KV cache, so `num_ctx` 8192 costs about 612 MB instead of about 1.2 GB. |

From a terminal, `setx OLLAMA_FLASH_ATTENTION 1` and `setx OLLAMA_KV_CACHE_TYPE q8_0` set the same user variables.

> Disk space: the two models take about 3 GB in total. This machine has roughly 140 GB free, which is plenty, but check with `Get-PSDrive C` before Phase 2, where you may try bigger models.

## 5. Download the models

```powershell
ollama pull qwen3:4b-instruct
ollama pull bge-m3
ollama list
```

`ollama list` should show both models, with sizes close to these:

```
NAME                       SIZE
qwen3:4b-instruct:latest   ~2.5 GB
bge-m3:latest              ~1.2 GB
```

## 6. Confirm the LLM runs on the GPU

1. Start a test question and leave it running:
   ```powershell
   ollama run qwen3:4b-instruct --verbose "Explain retrieval-augmented generation in two sentences."
   ```
2. **While it is still answering**, open a second PowerShell window and run:
   ```powershell
   ollama ps
   ```
   Ideally the `PROCESSOR` column says **`100% GPU`**. A split such as `34%/66% CPU/GPU` is acceptable if the eval rate below still passes. That split is what the reference machine shows when everyday apps (Steam, WhatsApp, WSA, Phone Link) hold part of the 4 GB. To get more onto the GPU, see Troubleshooting below.
3. When the answer finishes, `--verbose` prints timing details. Find the line `eval rate: NN tokens/s` and write the number down.
   - On a GTX 1650 Ti, expect roughly **15–25 tokens/s**. The reference machine measured about 17 tokens/s at a 34%/66% split with `num_ctx` 8192.
   - The Phase 0 gate requires **at least 10 tokens/s**.

> **Use the Instruct model, not plain `qwen3:4b`.** The plain `qwen3:4b` tag now points to Qwen3-4B-**Thinking**-2507. Its thinking cannot be switched off (`/api/show` reports `thinking.values: [true]`). With `think: false`, `/no_think`, or a system prompt, it still writes about 200 tokens of reasoning ("Hmm, the user is asking…") into the answer itself. That slows answers and breaks citation parsing. `qwen3:4b-instruct` (Instruct-2507) answers directly, has the same size, and needs no think setting.

## 7. Confirm the embedding model works

In PowerShell, type `curl.exe` and not plain `curl`, because PowerShell treats plain `curl` as a different command:

```powershell
curl.exe -s http://127.0.0.1:11434/api/embed -d '{\"model\":\"bge-m3\",\"input\":\"hello world\"}'
```

The response should contain `"embeddings":[[...]]`, a list of 1024 numbers.

To check that Ollama is up and both models are installed:

```powershell
curl.exe -s http://127.0.0.1:11434/api/tags
```

This is the same check the app's health check runs (US-010).

## 8. Phase 0 spike: citation check

This step tells us whether `qwen3:4b-instruct` is good enough for the project.

1. Save the following as a text file in a scratch folder, **not** in the repo, e.g. `%TEMP%\spike-prompt.txt`:
   ```
   Answer ONLY from the context. Cite every claim as [p. N]. If the context is insufficient, reply exactly NOT_FOUND.

   <context page="3">The proposed method improves top-1 accuracy by 4.2% over the baseline.</context>
   <context page="7">We evaluate on three benchmarks: ImageNet, CIFAR-100 and COCO.</context>
   <context page="9">Training takes 12 hours on 8 GPUs.</context>
   <context page="12">Limitations include sensitivity to label noise.</context>

   Question: What benchmarks are used and how much does accuracy improve?
   ```
2. Run it five times:
   ```powershell
   1..5 | ForEach-Object { Get-Content $env:TEMP\spike-prompt.txt -Raw | ollama run qwen3:4b-instruct; "----" }
   ```
3. Count how many of the 5 answers meet **all three** of these conditions:
   - only cites pages from the context (3, 7, 9 or 12)
   - cites `[p. 7]` for the benchmarks and `[p. 3]` for the accuracy gain
   - contains no invented facts
4. Change the question to `What is the capital of Peru?` and run it again. The answer should be `NOT_FOUND`.
5. Record the results in `docs/spike-notes.md`:
   ```markdown
   # Spike notes (Phase 0)
   - Date: YYYY-MM-DD · Ollama version: x.y.z · Driver: NNN.NN
   - qwen3:4b-instruct eval rate: NN tok/s · PROCESSOR: NN%/NN% CPU/GPU
   - Citation compliance: N/5 · Out-of-scope NOT_FOUND: yes/no
   - Decision: keep qwen3:4b-instruct | switch to ____
   ```

**Gate:** you need at least **4/5 compliant answers** and at least **10 tokens/s** to stay on `qwen3:4b-instruct`.

- If compliance is 3/5 or worse, do not start M1.2. Revisit the model choice (D-04) first.
- `qwen3:8b` is the fallback, but on 4 GB VRAM it spills over to the CPU and gets much slower.

## 9. Everyday use

| Task | Command |
|---|---|
| Is Ollama running? | Look for the tray icon, or run `curl.exe -s http://127.0.0.1:11434/api/tags` |
| Start it manually | `ollama serve`, or launch **Ollama** from the Start menu |
| Stop it | Tray icon → **Quit Ollama** |
| See which models are loaded | `ollama ps` |
| Unload a model to free VRAM | `ollama stop qwen3:4b-instruct` |
| Update Ollama | Re-run the installer, or `winget upgrade Ollama.Ollama` |
| Update a model | `ollama pull qwen3:4b-instruct` |
| Remove a model | `ollama rm <name>` |

## 10. Troubleshooting

| Symptom | Fix |
|---|---|
| `ollama ps` shows `CPU`, or a CPU/GPU split | 1. Update the NVIDIA driver. 2. Redo the graphics setting in step 3.5. 3. Plug in the charger. 4. Set the KV cache variables in step 4. 5. Close other apps that use VRAM; `nvidia-smi` lists them (browsers with hardware acceleration, Steam, WSA, WhatsApp, Phone Link). 6. Restart Ollama. If you are running two models together, run `ollama stop` on the one you don't need. |
| Speed drops sharply on long prompts | The context window is too large for 4 GB. The app caps `num_ctx` at 8192 (architecture §9). Don't raise it. |
| `Error: could not connect to ollama app` | Ollama isn't running. Start it from the Start menu, or run `ollama serve`. |
| Port 11434 already in use | Another Ollama is already running, usually the tray app. Use that one instead of running `ollama serve`. |
| Download stalls or fails | Run `ollama pull` again. It resumes where it stopped. |
| Answers start with `<think>` or "Hmm, the user is asking…" | You are on a thinking model (e.g. plain `qwen3:4b`). Switch to `qwen3:4b-instruct`. See step 6. |
| `curl` gives a PowerShell error about parameters | Use `curl.exe`, not `curl`. |
| Not enough disk space | Move the models with `OLLAMA_MODELS` (step 4), then pull them again. |

---

Next step: once Phase 0 passes, continue with Task 1 in [../tasks/todo.md](../tasks/todo.md).
