# copy-model-cli

copy-model-cli is a Python command-line utility to manage Ollama model folders.

## Features

- very lightweight
- lists models installed in Ollama folder
- copies models from one Ollama folder to another
- deletes models from Ollama folder

## Installation

No installation required, except a Python environment installed.

Clone the repository
```bash
git clone https://github.com/hardtopnet/copy-model-cli.git
```
Or download the `copy-model-cli.py` file and run it.
No external dependencies required.

## Usage

```bash
Usage:
  copy-model-cli.py ls|list -s <source>
  copy-model-cli.py cp|copy -s <source> -t <target> -m <model> [-fb|--force_blob_overwrite]
  copy-model-cli.py rm|remove -s <source> -m <model>
  copy-model-cli.py help

Arguments:
  -s, --source                  Root folder containing 'models/manifests/registry.ollama.ai/library' and 'models/blobs'.
  -t, --target                  Target root folder (same structure as source).
  -m, --model                   Model to copy in the form 'xxx:yyy' (allowed chars: a-z A-Z 0-9 _ -) with a single required ':'.
  -fb, --force_blob_overwrite   Overwrite existing blobs on the target when copying.
```

