# PDF RAG

A retrieval-augmented generation (RAG) system that answers questions about your own PDFs **using only the documents you put in `dataset/`**, and cites the pages each answer came from.

- **No outside knowledge:** the language model may only use the retrieved pages.
- **Page-level citations:** every answer lists the pages it is based on.
- **Refuses when unsure:** answers `Insufficient information in dataset.` when the documents don't contain the answer.
- **Runs locally:** answers come from a local [Ollama](https://ollama.com) model, so no document text leaves your machine.
- **Any PDF:** text PDFs, scanned PDFs and Thai PDFs with broken fonts (via OCR).
- **Thai support:** Thai text normalization and word segmentation for search.

> [!NOTE]
> This repository contains **no documents and no built index**. After cloning, add your PDFs to `dataset/` and run ingest before asking questions (see [Quick start](#quick-start)).

## Requirements

- Python 3.11 or newer (developed on 3.13)
- [Ollama](https://ollama.com/download), with the answer model pulled (`llama3.1` by default, about 5 GB). On a laptop GPU with 8 GB of memory an answer takes 5–20 seconds; Ollama also runs on CPU, more slowly.
- *Optional, for OCR only:* [Poppler](https://poppler.freedesktop.org/), plus either [Tesseract](https://github.com/tesseract-ocr/tesseract) with Thai language data or an Ollama vision model. See [Thai and scanned PDFs](#thai-and-scanned-pdfs).

## Setup

```bash
git clone https://github.com/TanasitT/pdf-rag.git
cd pdf-rag
python -m venv .venv
```

Activate the virtual environment and install the packages:

```powershell
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

```bash
# macOS / Linux
source .venv/bin/activate
pip install -r requirements.txt
```

Then download the answer model (Ollama must be installed and running):

```bash
ollama pull llama3.1
```

## Quick start

### 1. Add documents

Copy your PDFs (or `.txt` files) into `dataset/`. Subfolders are fine.

### 2. Build the index

```bash
python -m scripts.ingest
```

Ingest reads every page, OCRs pages that have no usable text, and saves the index to `outputs/index/`. It prints one line per file:

```text
dataset/thai-regulation.pdf: skipped, using thai-regulation_ocr.txt instead
dataset/annual-report.pdf: 48 pages
dataset/scanned-contract.pdf: 6 pages (0 text, 6 OCR)
dataset/thai-regulation_ocr.txt: 77 pages
Indexed 131 pages from 3 files into: ...\outputs\index
```

On later runs, files that haven't changed are marked `[cached]` and are not read again. Files that can't be read (corrupt or password-protected) are skipped with a warning; everything else is still indexed.

### 3. Ask a question

```bash
python -m scripts.ask --question "What were the main results last year?"
```

```text
QUESTION:
What were the main results last year?

ANSWER:
<an answer written only from the retrieved pages>

CITATIONS:
- dataset/annual-report.pdf#page_12
- dataset/annual-report.pdf#page_13
```

If the documents don't contain the answer:

```text
ANSWER:
Insufficient information in dataset.
```

Add `--show_context` to also print the pages the answer was based on.

> [!IMPORTANT]
> Ask in the language of the document: English for English documents, Thai for Thai documents. Search matches words; it does not translate.

Each question is answered on its own: there is no conversation memory. Ask follow-ups as complete questions ("What were the main results in 2022?", not "And in 2022?").

### 4. Run the API (optional)

```bash
uvicorn scripts.api:app --reload
```

The API has one endpoint, `POST /ask`. To try it in a browser, open <http://127.0.0.1:8000/docs>, choose **POST /ask → Try it out**, edit the question and click **Execute**. There is no page at <http://127.0.0.1:8000/> itself, so a `404 Not Found` there is expected.

From the command line:

```bash
# macOS / Linux
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What were the main results last year?", "top_k": 8}'
```

```powershell
# Windows (PowerShell)
Invoke-RestMethod http://127.0.0.1:8000/ask -Method Post -ContentType 'application/json' `
  -Body '{"question": "What were the main results last year?", "top_k": 8}'
```

Windows PowerShell 5.1 garbles Thai text in both the request and the response, so ask Thai questions through the `/docs` page instead.

```json
{
  "answer": "<an answer written only from the retrieved pages>",
  "citations": ["dataset/annual-report.pdf#page_12"],
  "used_chunks": ["dataset/annual-report.pdf::page_12"]
}
```

`top_k` must be between 1 and 20. The server loads the index once at startup, so restart it after re-running ingest.

## Options

**`python -m scripts.ingest`**

| Option | Default | Description |
|---|---|---|
| `--dataset_dir` | `dataset` | Folder with PDF / TXT files (subfolders included) |
| `--index_dir` | `outputs/index` | Where the index is saved |
| `--cache_dir` | `outputs/cache` | Cache of extracted and OCR'd page text |
| `--ocr_engine` | `tesseract` | `tesseract`, or `ollama` to use a local vision model (see [OCR with a local vision model](#ocr-with-a-local-vision-model)) |
| `--ocr_lang` | `tha+eng` | Tesseract languages |
| `--ocr_dpi` | `400` | Render resolution for OCR (Thai tone marks are small) |
| `--tesseract_cmd` | auto | Path to `tesseract.exe` if it isn't found automatically |
| `--vision_model` | `qwen3-vl:8b-instruct` | Ollama vision model for `--ocr_engine ollama` |

**`python -m scripts.ask`**

| Option | Default | Description |
|---|---|---|
| `--question` | *(required)* | The question |
| `--index_dir` | `outputs/index` | Index to search |
| `--top_k` | `8` | Number of pages retrieved and shown to the model |
| `--show_context` | off | Also print the retrieved pages |

**Environment variables** (used by `ask` and the API)

| Variable | Default | Description |
|---|---|---|
| `RAG_MODEL` | `llama3.1` | Ollama model that writes the answers |
| `RAG_NUM_CTX` | `32768` | Context window in tokens. Thai takes about 4× the tokens of English (8 Thai pages measured 8–9k), and Ollama silently cuts prompts that don't fit, so don't lower it much |
| `OLLAMA_HOST` | `127.0.0.1:11434` | Where the Ollama server runs |
| `RAG_INDEX_DIR` | `outputs/index` | Index the API loads |

If you switch `RAG_MODEL`, check that the new model still refuses questions your documents don't answer.

## Adding your own PDFs

1. Copy the PDF into `dataset/`.
2. Run `python -m scripts.ingest`.
3. Restart the API server if it is running.

Ingest decides page by page whether to use the PDF's text or OCR. Results are cached in `outputs/cache/`, so re-running ingest only processes new or changed files. If you add, change or remove files and forget to re-run ingest, `ask` and the API warn that the index is out of date.

## Thai and scanned PDFs

Some PDFs have no usable text: scanned pages, or PDFs (often Thai ones) whose fonts have corrupt or missing character maps, so every PDF library extracts garbage from them. Ingest detects such pages and reads them with OCR instead: Tesseract by default, or a local vision model with `--ocr_engine ollama`. Without a working OCR engine, those pages are skipped and ingest tells you how many.

### Installing Tesseract and Poppler

| | Tesseract (with Thai) | Poppler |
|---|---|---|
| **Windows** | `winget install UB-Mannheim.TesseractOCR`, then tick *Thai* under "Additional language data" in the installer | Download a [release](https://github.com/oschwartz10612/poppler-windows/releases) and add its `Library\bin` folder to `PATH` |
| **macOS** | `brew install tesseract tesseract-lang` | `brew install poppler` |
| **Ubuntu / Debian** | `sudo apt install tesseract-ocr tesseract-ocr-tha` | `sudo apt install poppler-utils` |

On Windows, ingest finds `C:\Program Files\Tesseract-OCR\tesseract.exe` automatically. For another location, set `TESSERACT_CMD` or pass `--tesseract_cmd`.

For better Thai accuracy, download `tha.traineddata` and `eng.traineddata` from [tessdata_best](https://github.com/tesseract-ocr/tessdata_best) into a folder and set the `TESSDATA_PREFIX` environment variable to that folder.

### OCR with a local vision model

Instead of Tesseract, ingest can read pages with an Ollama vision model. Poppler is still needed to render the pages.

```bash
ollama pull qwen3-vl:8b-instruct
python -m scripts.ingest --ocr_engine ollama
```

`create_txt_from_pdf.py` does the same with `--engine ollama`. Use an *instruct* vision model: "thinking" editions such as `qwen3-vl:8b` reason for thousands of tokens and never get to the transcript. On an 8 GB laptop GPU it takes about 50 seconds per page; results are cached, so each page is only read once.

> [!WARNING]
> **OCR is not perfect for Thai, and the two engines fail differently.** On pages of a Thai government standard:
> - **Tesseract** keeps the printed spelling but misreads tone marks (มั่นคง as มั้นคง) and most Thai numerals: clause numbers, years and references were often wrong.
> - **The vision model** (`qwen3-vl:8b-instruct`) read the Thai numerals and tone marks on the test pages correctly, but swapped in other plausible words (เขียน as เป็น), dropped letters (กรอง as รอง), and "corrected" the document's own spelling (โพรโทคอล as โปรโตคอล), so a search for the printed word may not match.
>
> Check numbers and key terms against the original PDF.

### Reviewing OCR text by hand

```bash
python create_txt_from_pdf.py dataset/your-document.pdf
```

This writes `dataset/your-document_ocr.txt` with `--- Page N ---` markers. It accepts the same OCR options as ingest (`--engine`, `--lang`, `--dpi`, `--vision_model`, `--tesseract_cmd`), plus `--out` for a different output file. While that file exists, ingest indexes it instead of the PDF, so you can correct OCR mistakes by editing it. An existing file is kept as `<name>_ocr.txt.<timestamp>.bak`.

### Thai text processing

All stored text is normalized:
- sara am that OCR splits into ํ + า is rejoined into ำ
- private-use glyphs from Thai fonts are mapped back to real characters
- mark order and zero-width characters are fixed

Search splits Thai into words with [PyThaiNLP](https://github.com/PyThaiNLP/pythainlp). So ดำเนินการ matches whether a document writes it with ำ or ํา, and Thai digits match Arabic ones (๒๕๖๘ = 2568).

## How retrieval works

Retrieval is **TF-IDF keyword search** (words and word pairs, cosine similarity), not embeddings. Because it matches words, questions must use the document's language and, ideally, its vocabulary.

The top-k pages are given to the local model (`llama3.1` by default) as numbered context blocks, with instructions to answer only from them and to report which blocks it used. **Only those pages are cited.** An answer that names no block is treated as a refusal, because it may come from the model's own knowledge rather than the documents.

## Project structure

```text
pdf-rag/
├── dataset/                  # Your documents (not included in this repository)
├── scripts/
│   ├── ingest.py             # Build the index
│   ├── ask.py                # Command-line Q&A
│   ├── api.py                # FastAPI app
│   ├── extract.py            # PDF page text with automatic OCR fallback
│   ├── thai.py               # Thai normalization and word segmentation
│   ├── sources.py            # Which files get indexed; out-of-date index check
│   ├── chunking.py           # One chunk per page
│   ├── index.py              # TF-IDF index
│   └── generator.py          # Constrained answer from the Ollama model + citations
├── tests/                    # Offline tests
├── outputs/                  # Created by ingest (not included)
│   ├── index/                # The search index
│   └── cache/                # Extracted / OCR'd page text (safe to delete)
├── create_txt_from_pdf.py    # OCR a whole PDF into an editable _ocr.txt
└── requirements.txt
```

## Troubleshooting

| Problem | Fix |
|---|---|
| `ERROR: Ollama is not running` (API: `503`) | Start the Ollama app, or run `ollama serve` |
| `ERROR: Model '…' is not installed` (API: `503`) | Run the `ollama pull …` command shown in the message |
| `Insufficient information in dataset.` for something the PDF does say | Ask in the document's language and use its wording; run with `--show_context` to see which pages were found, or raise `--top_k`; check that ingest didn't report skipped pages |
| `WARNING: The index is out of date` | Run `python -m scripts.ingest`, then restart the API |
| `Fatal error in launcher: Unable to create process` (Windows) | The virtual environment was created in another folder. Delete `.venv`, create it again and reinstall the packages (see [Setup](#setup)) |
| `UnicodeEncodeError` when Thai output is saved to a file or piped (Windows) | First run `$env:PYTHONIOENCODING = "utf-8"; [Console]::OutputEncoding = [Text.Encoding]::UTF8` |

## Tests

```bash
python -m pytest
```

The tests run offline and need no Ollama server or documents.
