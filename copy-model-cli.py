import sys
import os
import re
import json
import shutil

LIB_SUBPATH = os.path.join("models", "manifests", "registry.ollama.ai", "library")
BLOBS_SUBPATH = os.path.join("models", "blobs")

MODEL_RE = re.compile(r"^[A-Za-z0-9_-]+:[A-Za-z0-9_-]+$")

def eprint(*args):
    print(*args, file=sys.stderr)

def usage():
    print(
        "Usage:\n"
        "  copy-model-cli.py ls|list -s <source>\n"
        "  copy-model-cli.py cp|copy -s <source> -t <target> -m <model> [-fb|--force_blob_overwrite]\n"
        "  copy-model-cli.py rm|remove -s <source> -m <model>\n"
        "  copy-model-cli.py help\n\n"
        "Arguments:\n"
        "  -s, --source                  Root folder containing 'models/manifests/registry.ollama.ai/library' and 'models/blobs'.\n"
        "  -t, --target                  Target root folder (same structure as source).\n"
        "  -m, --model                   Model to copy in the form 'xxx:yyy' (allowed chars: a-z A-Z 0-9 _ -) with a single required ':'.\n"
        "  -fb, --force_blob_overwrite   Overwrite existing blobs on the target when copying.\n"
    )

def _parse_cli_options(args):
    """
    Parse flags in any order:
      -s/--source <path>
      -t/--target <path>
      -m/--model <name:tag>
      -fb/--force_blob_overwrite
    Returns (opts, positionals)
    """
    opts = {
        "source": None,
        "target": None,
        "model": None,
        "force_overwrite": False,
    }
    positionals = []
    i = 0
    while i < len(args):
        a = args[i]
        if a in ("-s", "--source"):
            i += 1
            if i >= len(args):
                eprint("Error: -s/--source requires a value.")
                raise SystemExit(2)
            opts["source"] = args[i]
        elif a in ("-t", "--target"):
            i += 1
            if i >= len(args):
                eprint("Error: -t/--target requires a value.")
                raise SystemExit(2)
            opts["target"] = args[i]
        elif a in ("-m", "--model"):
            i += 1
            if i >= len(args):
                eprint("Error: -m/--model requires a value.")
                raise SystemExit(2)
            opts["model"] = args[i]
        elif a in ("-fb", "--force_blob_overwrite"):
            opts["force_overwrite"] = True
        elif a.startswith("-"):
            eprint(f"Error: unknown option '{a}'.")
            usage()
            raise SystemExit(2)
        else:
            positionals.append(a)
        i += 1
    return opts, positionals

def check_folder_hierarchy(root_path: str) -> str:
    """
    Verify that root_path contains:
      - models/manifests/registry.ollama.ai/library
      - models/blobs
    Returns the normalized absolute path if OK, otherwise raises SystemExit with an error message.
    """
    if not root_path:
        eprint("Error: empty path.")
        raise SystemExit(2)
    root = os.path.abspath(os.path.expanduser(root_path))
    lib_dir = os.path.join(root, LIB_SUBPATH)
    blobs_dir = os.path.join(root, BLOBS_SUBPATH)
    if not os.path.isdir(root):
        eprint(f"Error: folder not found: {root}")
        raise SystemExit(2)
    if not os.path.isdir(lib_dir):
        eprint(f"Error: missing structure: {lib_dir}")
        raise SystemExit(2)
    if not os.path.isdir(blobs_dir):
        eprint(f"Error: missing structure: {blobs_dir}")
        raise SystemExit(2)
    return root

def list_models(root_path: str) -> dict:
    """
    Walks <root>/models/manifests/registry.ollama.ai/library
    - For each directory (model name), reads files (tags).
    - Builds a dict: key 'directory:file_name' -> file content.
    """
    root = check_folder_hierarchy(root_path)
    lib_dir = os.path.join(root, LIB_SUBPATH)
    result = {}
    try:
        for model_dir in sorted(d for d in os.listdir(lib_dir) if os.path.isdir(os.path.join(lib_dir, d))):
            model_path = os.path.join(lib_dir, model_dir)
            for filename in sorted(f for f in os.listdir(model_path) if os.path.isfile(os.path.join(model_path, f))):
                key = f"{model_dir}:{filename}"
                file_path = os.path.join(model_path, filename)
                with open(file_path, "r", encoding="utf-8") as fh:
                    content = fh.read()
                result[key] = content
    except OSError as ex:
        eprint(f"Error reading models: {ex}")
        raise SystemExit(1)
    return result

def _collect_digests_from_json(obj, out: set):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "digest" and isinstance(v, str):
                out.add(v.replace(":", "-"))
            _collect_digests_from_json(v, out)
    elif isinstance(obj, list):
        for item in obj:
            _collect_digests_from_json(item, out)

def extract_digests(manifest_text: str) -> list:
    """
    Extract all values of 'digest' keys from the manifest content.
    Replace ':' with '-' to match blob file names.
    """
    digests = set()
    # JSON parse
    try:
        data = json.loads(manifest_text)
        _collect_digests_from_json(data, digests)
    except Exception:
        # Fallback regex
        for m in re.findall(r'"digest"\s*:\s*"([^"]+)"', manifest_text):
            digests.add(m.replace(":", "-"))
    return sorted(digests)

# --- helpers for enhanced 'list' output ---

def _json_loads_safe(text: str):
    try:
        return json.loads(text)
    except Exception:
        return None

def _walk_collect_by_key(obj, target_keys: set, out: dict):
    """
    Recursively collect first occurrence of keys in target_keys into out.
    """
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in target_keys and k not in out and isinstance(v, (str, int, float)):
                out[k] = v
            _walk_collect_by_key(v, target_keys, out)
    elif isinstance(obj, list):
        for item in obj:
            _walk_collect_by_key(item, target_keys, out)

def _manifest_model_size_bytes(manifest_obj) -> int:
    """
    Sum sizes of layers with mediaType == application/vnd.ollama.image.model.
    """
    total = 0
    try:
        for layer in manifest_obj.get("layers", []):
            if layer.get("mediaType") == "application/vnd.ollama.image.model":
                sz = layer.get("size")
                if isinstance(sz, int):
                    total += sz
    except Exception:
        pass
    return total

def _read_blob_json(root: str, digest: str):
    """
    Load blob JSON by digest (replace ':' with '-'). Returns parsed JSON or None.
    """
    if not isinstance(digest, str) or ":" not in digest:
        return None
    blob_file = digest.replace(":", "-")
    path = os.path.join(root, BLOBS_SUBPATH, blob_file)
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return _json_loads_safe(fh.read())
    except Exception:
        return None

def _build_model_listing(root: str, models_dict: dict):
    """
    For each model (key 'name:tag'), extract:
      - family from config blob: model_family
      - parameters from config blob: model_type
      - quantization from config blob: file_type
      - size (bytes) from manifest layers with mediaType 'application/vnd.ollama.image.model'
    Returns list of tuples: (model_key, family, parameters, quantization, size_bytes)
    """
    rows = []
    for model_key, manifest_text in models_dict.items():
        manifest_obj = _json_loads_safe(manifest_text) or {}
        size_bytes = _manifest_model_size_bytes(manifest_obj)

        digest = None
        try:
            cfg = manifest_obj.get("config") or {}
            digest = cfg.get("digest")
        except Exception:
            pass

        family = "-"
        params = "-"
        quant = "-"

        cfg_obj = _read_blob_json(root, digest) if digest else None
        if isinstance(cfg_obj, dict):
            wanted = {}
            _walk_collect_by_key(cfg_obj, {"model_family", "model_type", "file_type"}, wanted)
            family = str(wanted.get("model_family", family))
            params = str(wanted.get("model_type", params))
            quant = str(wanted.get("file_type", quant))

        rows.append((model_key, family, params, quant, size_bytes))
    return rows

def _print_models_table(rows: list):
    """
    Pretty-print rows as a table:
    <model name> | <model family> | <parameters> | <quantization> | <size>
    """
    header = ("Model", "Family", "Parameters", "Quantization", "Size")
    rendered = []
    for model, family, params, quant, sz in rows:
        size_str = _format_size(sz) if isinstance(sz, int) and sz >= 0 else "-"
        rendered.append((model, family, params, quant, size_str))

    widths = [len(h) for h in header]
    for r in rendered:
        for i, cell in enumerate(r):
            widths[i] = max(widths[i], len(cell))

    fmt = f"{{:<{widths[0]}}} | {{:<{widths[1]}}} | {{:<{widths[2]}}} | {{:<{widths[3]}}} | {{:>{widths[4]}}}"
    sep = "-+-".join("-" * w for w in widths)

    head_line = fmt.format(*header)
    if COLOR_ENABLED:
        head_line = _colorize(head_line, _Colors.YELLOW)

    print(head_line)
    print(sep)
    for r in rendered:
        print(fmt.format(*r))

def ensure_source_blobs_exist(src_root: str, digest_files: list):
    missing = []
    blobs_dir = os.path.join(src_root, BLOBS_SUBPATH)
    for name in digest_files:
        if not os.path.isfile(os.path.join(blobs_dir, name)):
            missing.append(name)
    if missing:
        eprint("Error: missing source blobs:", ", ".join(missing))
        raise SystemExit(1)

def copy_manifest(src_root: str, dst_root: str, model: str):
    name, tag = model.split(":", 1)
    src_path = os.path.join(src_root, LIB_SUBPATH, name, tag)
    if not os.path.isfile(src_path):
        eprint(f"Error: manifest not found: {src_path}")
        raise SystemExit(1)
    dst_dir = os.path.join(dst_root, LIB_SUBPATH, name)
    os.makedirs(dst_dir, exist_ok=True)
    dst_path = os.path.join(dst_dir, tag)
    if os.path.exists(dst_path):
        eprint(f"Error: model already exists on target: {model}")
        raise SystemExit(1)
    shutil.copy2(src_path, dst_path)
    return src_path, dst_path

def _supports_color() -> bool:
    try:
        return sys.stdout.isatty() and os.environ.get("NO_COLOR") is None
    except Exception:
        return False

COLOR_ENABLED = _supports_color()
PROGRESS_ENABLED = sys.stdout.isatty()

class _Colors:
    RESET = "\033[0m"
    GREEN = "\033[32m"
    YELLOW = "\033[33m"
    GRAY = "\033[90m"

def _colorize(text: str, color: str) -> str:
    if COLOR_ENABLED:
        return f"{color}{text}{_Colors.RESET}"
    return text

def _format_size(nbytes: int) -> str:
    units = ["B", "KB", "MB", "GB", "TB", "PB"]
    value = float(nbytes)
    for i, u in enumerate(units):
        if value < 1024.0 or i == len(units) - 1:
            if u == "B":
                return f"{int(value)} {u}"
            return f"{value:.1f} {u}"
        value /= 1024.0
    return "" # should not reach here

def _copy_file_with_progress(src: str, dst: str, name: str, size_str: str, final_status: str, final_color: str, bar_width: int = 40, chunk_size: int = 8 * 1024 * 1024):
    """
    Copy file in chunks while printing a single-line progress bar for this blob.
    Final line shows colored status token and size. Falls back to single-line output when stdout is not a TTY.
    """
    total = os.path.getsize(src)
    status_token = _colorize(f"[{final_status}]", final_color)

    # Non-interactive fallback: no live bar, just copy and print one line
    if not PROGRESS_ENABLED:
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)
        print(f"{name} ({size_str}) {status_token}")
        return

    copied = 0
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(src, "rb") as fsrc, open(dst, "wb") as fdst:
        if total == 0:
            bar = "#" * bar_width
            sys.stdout.write(f"\r[{bar}] 100% {name} ({size_str}) {status_token}\n")
            sys.stdout.flush()
        else:
            while True:
                buf = fsrc.read(chunk_size)
                if not buf:
                    break
                fdst.write(buf)
                copied += len(buf)
                ratio = min(1.0, copied / total)
                filled = int(bar_width * ratio)
                bar = "#" * filled + "-" * (bar_width - filled)
                percent = int(ratio * 100)
                sys.stdout.write(f"\r[{bar}] {percent:3d}% {name} ({size_str})")
                sys.stdout.flush()
            sys.stdout.write(f"\r[{('#'*bar_width)}] 100% {name} ({size_str}) {status_token}\n")
            sys.stdout.flush()

    try:
        shutil.copystat(src, dst)
    except Exception:
        pass

def copy_blobs(src_root: str, dst_root: str, digest_files: list, force_overwrite: bool):
    src_blobs = os.path.join(src_root, BLOBS_SUBPATH)
    dst_blobs = os.path.join(dst_root, BLOBS_SUBPATH)
    os.makedirs(dst_blobs, exist_ok=True)

    for name in digest_files:
        src = os.path.join(src_blobs, name)
        dst = os.path.join(dst_blobs, name)
        size_str = _format_size(os.path.getsize(src))
        if os.path.exists(dst):
            if force_overwrite:
                _copy_file_with_progress(src, dst, name, size_str, "OVERWRITTEN", _Colors.YELLOW)
            else:
                status_token = _colorize("[SKIPPED]", _Colors.GRAY)
                print(f"{name} ({size_str}) {status_token}")
        else:
            _copy_file_with_progress(src, dst, name, size_str, "COPIED", _Colors.GREEN)

def main(argv):
    if len(argv) < 2 or argv[1].lower() in ("help", "-h", "--help"):
        usage()
        return 0

    cmd = argv[1].lower()
    opts, positionals = _parse_cli_options(argv[2:])

    if cmd in ("ls", "list"):
        if not opts["source"]:
            eprint("Error: 'list' requires -s <source>.")
            usage()
            return 2
        if opts["target"] or opts["force_overwrite"]:
            eprint("Error: 'list' does not accept -t/--target or -fb/--force_blob_overwrite.")
            return 2
        if opts["model"] is not None:
            eprint("Error: 'list' does not accept -m/--model.")
            return 2
        if positionals:
            eprint("Error: unexpected positional arguments for 'list'.")
            return 2
        root = check_folder_hierarchy(opts["source"])
        models = list_models(root)

        rows = _build_model_listing(root, models)
        rows.sort(key=lambda t: t[0].lower())
        _print_models_table(rows)
        return 0

    if cmd in ("cp", "copy"):
        if not opts["source"] or not opts["target"]:
            eprint("Error: 'copy' requires -s <source> and -t <target>.")
            usage()
            return 2
        if opts["model"] is None:
            eprint("Error: 'copy' requires -m <model>.")
            usage()
            return 2
        if positionals:
            eprint("Error: unexpected positional arguments for 'copy'.")
            usage()
            return 2
        model = opts["model"]
        if not MODEL_RE.match(model):
            eprint("Error: invalid model format. Expected 'xxx:yyy' with [A-Za-z0-9_-].")
            return 2

        src_root = check_folder_hierarchy(opts["source"])
        dst_root = check_folder_hierarchy(opts["target"])
        force_overwrite = opts["force_overwrite"]

        source_dict = list_models(src_root)
        target_dict = list_models(dst_root)

        if model not in source_dict:
            eprint(f"Error: model not found on source: {model}")
            return 1
        if model in target_dict:
            eprint(f"Error: model already exists on target: {model}")
            return 1

        # Copy manifest
        src_manifest_path, dst_manifest_path = copy_manifest(src_root, dst_root, model)
        print(f"Manifest copied: {src_manifest_path} -> {dst_manifest_path}")

        # Extract digests and copy blobs
        manifest_text = source_dict[model]
        digest_files = extract_digests(manifest_text)
        if not digest_files:
            print("No digest found in the manifest. Nothing to copy to 'blobs'.")
            return 0

        ensure_source_blobs_exist(src_root, digest_files)
        copy_blobs(src_root, dst_root, digest_files, force_overwrite)
        return 0

    if cmd in ("rm", "remove"):
        if not opts["source"]:
            eprint("Error: 'remove' requires -s <source>.")
            usage()
            return 2
        if opts["model"] is None:
            eprint("Error: 'remove' requires -m <model>.")
            usage()
            return 2
        # Prohibit any other switches or positionals
        if opts["target"] or opts["force_overwrite"]:
            eprint("Error: 'remove' only accepts -s/--source and -m/--model.")
            return 2
        if positionals:
            eprint("Error: unexpected positional arguments for 'remove'.")
            return 2

        model = opts["model"]
        if not MODEL_RE.match(model):
            eprint("Error: invalid model format. Expected 'xxx:yyy' with [A-Za-z0-9_-].")
            return 2

        src_root = check_folder_hierarchy(opts["source"])
        source_dict = list_models(src_root)

        if model not in source_dict:
            eprint(f"Error: model not found on source: {model}")
            return 1

        # Collect digests for the specified model
        manifest_text = source_dict[model]
        model_digests = set(extract_digests(manifest_text))

        # Collect digests from all other models
        other_digests = set()
        for k, text in source_dict.items():
            if k == model:
                continue
            for d in extract_digests(text):
                other_digests.add(d)

        # Unique digests only used by this model
        unique_digests = sorted(model_digests - other_digests)

        blobs_dir = os.path.join(src_root, BLOBS_SUBPATH)
        # Remove unique blobs with per-line status
        for name in sorted(model_digests):
            blob_path = os.path.join(blobs_dir, name)
            size_str = _format_size(os.path.getsize(blob_path)) if os.path.exists(blob_path) else "0 B"
            if name in unique_digests:
                try:
                    if os.path.exists(blob_path):
                        os.remove(blob_path)
                    print(f"{name} ({size_str}) " + _colorize("[REMOVED]", _Colors.GREEN))
                except Exception as ex:
                    eprint(f"Error removing blob {name}: {ex}")
            else:
                # Shared by other models, keep it
                print(f"{name} ({size_str}) " + _colorize("[SHARED]", _Colors.GRAY))

        # Remove the manifest file
        name_part, tag_part = model.split(":", 1)
        manifest_path = os.path.join(src_root, LIB_SUBPATH, name_part, tag_part)
        try:
            if os.path.exists(manifest_path):
                os.remove(manifest_path)
                print(f"Manifest removed: {manifest_path}")
            else:
                print(f"Manifest already absent: {manifest_path}")
        except Exception as ex:
            eprint(f"Error removing manifest: {ex}")
            return 1

        return 0

    eprint("Error: unknown command.")
    usage()
    return 2

if __name__ == "__main__":
    sys.exit(main(sys.argv))
