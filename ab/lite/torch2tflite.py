#!/usr/bin/env python3
"""
torch2tflite.py - Standard version

Processes every LEMUR model that has a matching .pth in the HF source repo,
except those already listed as processed or failed in the progress file of the
connected phone model (_work/processing_state_<model>.json). Phones are
identified by their model name, as in the result files.

With several phones connected, choose one with --serial; each phone is benchmarked
by its own run of this script. Runs for phones of different models can share a
results folder (see ab/lite/locks.py).

Use this version for normal full-coverage runs on a new device. With
``--ai-hub-token``, conversion is unchanged and timing uses Qualcomm AI Hub
instead of ADB / ``benchmark_model``.

Models are read from an nn-dataset checkout if one is given with --dataset-root
or NN_DATASET_ROOT, or found in an "nn-dataset" folder next to the nn-lite
checkout or in the current folder; results are then written into that checkout. Otherwise they are read
from the installed nn-dataset package and results are written to
./nn-lite-results. --out chooses another results folder in both cases.

With --model-path, models are read from local files instead (see
ab/lite/local_models.py) and the NN Dataset is not used at all.
"""
import sys, os, json, re, importlib.util, shutil, time, gc
from pathlib import Path

# --- CONFIGURATION ---
SOURCE_REPO = "NN-Dataset/checkpoints-epoch-50"
MAX_BENCH_SECS = 3600  # upper limit for the timed runs of one backend
COOL_DOWN_MODEL = 2        
COOL_DOWN_SESSION = 60     

# --- PATH SETUP ---
script_path = Path(__file__).resolve()
project_root = script_path.parents[3]

def default_dataset_root():
    """The nn-dataset checkout from NN_DATASET_ROOT, next to the nn-lite checkout or in the
    current folder, or None when there is none and the installed nn-dataset package is used."""
    return find_checkout(None, os.environ.get("NN_DATASET_ROOT"),
                         project_root / "nn-dataset", Path.cwd() / "nn-dataset")

def set_dataset_root(root):
    """Point all output paths at the given nn-dataset checkout."""
    set_results_root(root)

def set_results_root(root):
    """Point all output paths at ``root``: an nn-dataset checkout or a results folder with the same layout."""
    global results_root, stat_base, int8_dir, fp32_dir, work_dir, data_root, temp_dl_dir
    results_root = Path(root).expanduser().resolve()
    stat_base = results_root / "ab" / "nn" / "stat" / "run" /  "tflite"
    int8_dir = stat_base / "int8"
    fp32_dir = stat_base / "fp32"
    work_dir = results_root / "_work"
    # Each phone has its own temporary folder, as it is emptied after every model.
    data_root = work_dir / "data"
    temp_dl_dir = work_dir / (f"temp_{adb.folder_name(adb.serial)}" if adb.serial else "temp")
    for p in [data_root, temp_dl_dir]:
        p.mkdir(parents=True, exist_ok=True)

try:
    from ab.lite.results import (extract_error_from_output, benchmark_failed, failed_result,
                                 parse_benchmark_output, build_record, EXIT_STATUS)
    from ab.lite.preprocess import CIFAR10_NORM, load_transform, calibration_images, input_size
    from ab.lite.progress import progress_file, load_progress, save_progress
    from ab.lite.sources import find_checkout, CheckoutSource, PackageSource
    from ab.lite.local_models import find_models, load_local_model, calibration_set, default_transform, load_weights
    from ab.lite import adb
    from ab.lite.locks import downloading, claim
    from ab.lite.options import parser, restart_args
    from ab.lite import ai_hub
except ImportError:  # executed as a plain script, e.g. after a session restart
    from results import (extract_error_from_output, benchmark_failed, failed_result,
                         parse_benchmark_output, build_record, EXIT_STATUS)
    from preprocess import CIFAR10_NORM, load_transform, calibration_images, input_size
    from progress import progress_file, load_progress, save_progress
    from sources import find_checkout, CheckoutSource, PackageSource
    from local_models import find_models, load_local_model, calibration_set, default_transform, load_weights
    import adb
    from locks import downloading, claim
    from options import parser, restart_args
    import ai_hub

import torch, torchvision, torchvision.transforms as T, litert_torch, tensorflow as tf, numpy as np
from huggingface_hub import hf_hub_download, list_repo_files

# --- GUARDIAN: USB RECONNECTION LOGIC ---
def wait_for_device():
    print("\n[!] USB DISCONNECTED or DEVICE LOST. Waiting for reconnection...")
    while True:
        res = adb.run("get-state")
        if "device" in res.stdout:
            print("[OK] Device detected. Re-initializing...")
            time.sleep(5)
            adb.run("shell", "svc power stayon true")
            return
        time.sleep(10)

def adb_shell(cmd): 
    while True:
        res = adb.run("shell", cmd)
        if res.returncode != 0 and adb.disconnected(res.stderr):
            wait_for_device()
            continue
        return res.stdout.strip()

def push_model(local_path, dev_path):
    """Copy a model to the phone, replacing any earlier file there.

    Every model is copied to the same path, so a failed copy must not leave the previous
    model to be benchmarked in its place: the old file is deleted first, and an error is
    raised if the copy still fails after reconnecting and retrying.
    """
    adb_shell(f"rm -f {dev_path}")
    for attempt in range(3):
        res = adb.run("push", str(local_path), dev_path)
        if res.returncode == 0:
            return
        if adb.disconnected(res.stderr):
            wait_for_device()
    raise RuntimeError(f"could not copy {Path(local_path).name} to the phone: {res.stderr.strip()[:300]}")

# --- BENCHMARK BINARY SETUP ---
def setup_benchmark_binary(force=False, checkout=None):
    """Push benchmark_model to device if not already present and executable.

    The binary is looked for next to this script, in the nn-lite checkout, in the
    results folder, in the nn-dataset ``checkout`` if one is used, and in the
    current folder."""
    if not force:
        check = adb_shell("ls /data/local/tmp/benchmark_model 2>/dev/null && echo OK")
        if "OK" in check:
            ver = adb_shell("/data/local/tmp/benchmark_model --version 2>&1 | head -1")
            if ver and "not found" not in ver.lower() and "permission denied" not in ver.lower():
                print(f"[SETUP] benchmark_model already on device: {ver}")
                return

    candidates = [
        script_path.parent / "benchmark_model",
        project_root / "benchmark_model",
        results_root / "benchmark_model",
        *([Path(checkout) / "benchmark_model"] if checkout else []),
        Path.cwd() / "benchmark_model",
    ]
    local_binary = next((c for c in candidates if c.exists()), None)
    if local_binary is None:
        raise FileNotFoundError(
            "benchmark_model binary not found. Place it next to this script "
            f"or in one of: {[str(c) for c in candidates]}"
        )

    print(f"[SETUP] Pushing {local_binary} to device...")
    pushed = False
    for attempt in range(3):
        res = adb.run("push", str(local_binary), "/data/local/tmp/")
        if res.returncode == 0:
            pushed = True
            break
        if adb.disconnected(res.stderr):
            wait_for_device()
            continue
        raise RuntimeError(f"adb push failed: {res.stderr}")
    if not pushed:
        raise RuntimeError("adb push failed after 3 attempts")

    print("[SETUP] Setting executable permission...")
    adb_shell("chmod +x /data/local/tmp/benchmark_model")
    ver = adb_shell("/data/local/tmp/benchmark_model --version 2>&1 | head -1")
    print(f"[SETUP] Verified: {ver}")

# --- METADATA HELPERS ---
def adb_getprop(key):
    lines = adb_shell(f"getprop {key}").splitlines()
    return lines[-1] if lines else ""

def get_android_memory():
    mem = {}
    raw = adb_shell("cat /proc/meminfo")
    mapping = {"MemTotal": "total_ram_kb", "MemFree": "free_ram_kb", "MemAvailable": "available_ram_kb", "Cached": "cached_kb"}
    for line in raw.splitlines():
        parts = line.split(":")
        if len(parts) == 2:
            key = parts[0].strip()
            if key in mapping: mem[mapping[key]] = int(parts[1].strip().split()[0])
    return mem

def get_device_state():
    """Battery Saver, CPU frequencies and background compilation on the phone (see adb.device_state)."""
    return adb.device_state(adb_shell(adb.DEVICE_STATE_COMMAND))

def warn_about(state, indent=""):
    for w in adb.state_warnings(state):
        print(f"{indent}[WARN] {w}")

def get_device_analytics(affinity=None, state=None):
    """CPU description of the phone: every core, and a summary of the core benchmark_model
    runs on (the first core of the taskset mask ``affinity``, or the first core), and the
    device ``state`` read just before the model was benchmarked."""
    soc = adb_getprop("ro.soc.model") or adb_getprop("ro.board.platform")
    analytics = {"timestamp": time.time(),
                 "cpu_info": adb.cpu_info(adb_shell("cat /proc/cpuinfo"), soc, adb.first_core(affinity))}
    if state is not None:
        analytics["device_state"] = state
    return analytics

# --- BENCHMARK ---
def fast_cores():
    """``taskset`` mask that pins benchmark_model to the fast cores, or None if it cannot be pinned."""
    mask = adb.fast_cores_mask(adb.core_speeds(adb_shell(adb.CORE_SPEEDS_COMMAND)))
    if mask and "taskset" in adb_shell("which taskset"):
        return mask
    return None

def run_bench(model_path, backend, runs, log_path=None, model_name=None, mode=None, affinity=None):
    """Run benchmark_model for one (backend, mode) combo and parse results.

    ``affinity`` is the taskset mask of the cores to run on (see ``fast_cores``)."""
    flag = {"cpu": "--use_xnnpack=false", "gpu": "--use_gpu=true", "npu": "--use_nnapi=true"}.get(backend, "")
    # Exactly `runs` timed runs: by default benchmark_model also repeats until 1 s has passed
    # (min_secs) and stops after 150 s (max_secs), which changes the number of runs.
    cmd = (f"{f'taskset {affinity} ' if affinity else ''}"
           f"/data/local/tmp/benchmark_model --graph={model_path} --num_runs={runs} "
           f"--min_secs=0 --max_secs={MAX_BENCH_SECS} {flag}")
    # benchmark_model writes its errors to stderr, which adb keeps apart from the output, and
    # a crash shows only in its exit status: both are added to the output.
    out = adb_shell(f'{cmd} 2>&1; echo "{EXIT_STATUS}$?"')

    if not benchmark_failed(out):
        try:
            return parse_benchmark_output(out)
        except ValueError as e:
            error_msg = f"unreadable benchmark_model output: {e}"
    else:
        error_msg = extract_error_from_output(out)

    if log_path is not None:
        try:
            with open(log_path, "a") as f:
                f.write("=" * 72 + "\n")
                f.write(f"timestamp: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"model:     {model_name}\n")
                f.write(f"mode:      {mode}\n")
                f.write(f"backend:   {backend}\n")
                f.write(f"command:   {cmd}\n")
                f.write(f"extracted: {error_msg}\n")
                f.write("--- raw output ---\n")
                f.write(out if out else "(empty)\n")
                f.write("\n")
        except Exception as log_err:
            print(f"   [LOG WARN] could not write to {log_path}: {log_err}")
    return failed_result(error_msg)

# --- CORE LOGIC ---
def main():
    ap = parser()
    args = ap.parse_args()
    use_ai_hub = bool(args.ai_hub_token)

    if use_ai_hub:
        try:
            ai_hub.configure(args.ai_hub_token)
        except ValueError as e:
            ap.error(str(e))
        adb.serial = None
        print(f"[SETUP] Qualcomm AI Hub device: {args.ai_hub_device}")
    else:
        # Choose the phone first, so a wrong choice is reported before any download.
        devices = adb.connected_devices()
        try:
            adb.serial = adb.choose_device(args.serial, devices)
        except ValueError as e:
            ap.error(str(e))
        if devices.get(adb.serial) != "device":
            print(f"[!] Phone {adb.serial} is not connected or not ready; 'adb devices' lists: "
                  f"{', '.join(f'{s} ({state})' for s, state in devices.items()) or 'no phones'}")
            wait_for_device()
        print(f"[SETUP] Phone: {adb.serial}")

    local = checkout = None
    if args.model_path:
        try:
            local, warnings = find_models(args.model_path)
            calib_set = calibration_set(args.calib_dir) if args.calib_dir else None
        except ValueError as e:
            ap.error(str(e))
        for w in warnings: print(f"[WARN] {w}")
        set_results_root(args.out or "nn-lite-results")
        print(f"[SETUP] {len(local)} model(s) from --model-path; the NN Dataset is not used")
    else:
        try:
            checkout = find_checkout(args.dataset_root, os.environ.get("NN_DATASET_ROOT"),
                                     project_root / "nn-dataset", Path.cwd() / "nn-dataset")
        except ValueError as e:
            ap.error(str(e))
        set_results_root(args.out or checkout or "nn-lite-results")
        if checkout:
            print(f"[SETUP] Models are read from the nn-dataset checkout {checkout}")
            source = CheckoutSource(checkout)
        else:
            print("[SETUP] Models are read from the installed nn-dataset package")
            if not (work_dir / "lemur" / "db" / "ab.nn.db").exists():
                print("[SETUP] Downloading the LEMUR database (about 1.2 GB unpacked); this happens only once")
            with downloading(work_dir):
                source = PackageSource.open(work_dir / "lemur", work_dir / "code")
    print(f"[SETUP] Results are written to {results_root}")

    if not local:
        with downloading(work_dir):
            models_json = hf_hub_download(SOURCE_REPO, "all_models.json", local_dir=str(work_dir))
        with open(models_json) as f: model_db = json.load(f)

    affinity = None
    if use_ai_hub:
        device_model = args.ai_hub_device
        device_clean = device_model.replace(" ", "_")
        os_ver = ""
        error_log = work_dir / f"benchmark_errors_aihub_{device_clean}.log"
        print(f"[LOG] AI Hub errors will be appended to: {error_log}")
    else:
        adb.run("shell", "svc power stayon true")
        setup_benchmark_binary(force=args.reinstall_bench, checkout=checkout)
        affinity = fast_cores()
        if affinity:
            print(f"[SETUP] benchmark_model runs on the fast cores (taskset {affinity})")
        else:
            print("[SETUP] benchmark_model runs on any core: the cores are equally fast, "
                  "their speed is unknown or taskset is missing")
        warn_about(get_device_state())

        device_model = adb_getprop("ro.product.model")
        device_clean = device_model.replace(" ", "_")
        os_ver = f"{adb_getprop('ro.build.version.release')} | {adb_getprop('ro.build.id')}"

        error_log = work_dir / f"benchmark_errors_{device_clean}.log"
        print(f"[LOG] Benchmark errors will be appended to: {error_log}")

    # Progress is kept per phone / AI Hub device, so a new target starts from the beginning.
    state_file = progress_file(work_dir, device_clean + ("_custom" if local else ""))
    try:
        claim(state_file, device_model)
    except RuntimeError as e:
        sys.exit(f"[ERROR] {e}")
    if args.force and state_file.exists(): state_file.unlink()
    state = load_progress(state_file)
    print(f"[LOG] Progress for this device: {state_file}")

    if local:
        names = sorted(local)
    else:
        # INT8 calibration uses real CIFAR-10 training images, preprocessed with each model's own transform.
        with downloading(work_dir):
            calib_set = torchvision.datasets.CIFAR10(root=str(data_root), train=True, download=True)
        hf_files = list_repo_files(SOURCE_REPO)
        names = sorted(n for n in source.names() if f"{n}.pth" in hf_files)
    if args.models:
        unknown = sorted(set(args.models) - set(names))
        if unknown:
            print(f"[WARN] No model code or checkpoint for: {', '.join(unknown)}")
        names = [n for n in names if n in set(args.models)]
    to_process = [n for n in names
                  if n not in set(state["processed"])
                  and n not in set(state["failed"])]

    print(f"\n[DUAL RUN] Device: {device_model} | Remaining: {len(to_process)}")

    session_counter = 0
    for idx, name in enumerate(to_process, 1):
        time.sleep(COOL_DOWN_MODEL)
        
        if args.restart_every and session_counter >= args.restart_every:
            print("\n[THERMAL] Resetting Session...")
            time.sleep(COOL_DOWN_SESSION)
            os.execv(sys.executable, [sys.executable, sys.argv[0]]
                     + restart_args(args, results_root, adb.serial, checkout))

        print(f"\n[{idx}/{len(to_process)}] Model: {name}")
        try:
            if local:
                model, shape, model_tf = load_local_model(local[name], args.input_size)
                model_tf = model_tf or default_transform(shape)
                print(f"   [DEBUG] Input: {'x'.join(map(str, shape))}")
            else:
                prm = model_db[name].get("prm", {})
                tf_name = prm.get('transform', 'default')
                tf_file = source.transform_file(tf_name)
                if tf_file:
                    model_tf = load_transform(tf_file.parent, tf_name)
                    try:
                        # The input size is what the model's own transform actually produces.
                        target_h = input_size(model_tf)
                    except Exception:
                        # Transforms that cannot be applied to a plain image (e.g. detection or
                        # super-resolution pipelines): fall back to the first number in the source.
                        match = re.search(r"(?:Resize|size|Crop).*?(\d+)", tf_file.read_text(), re.IGNORECASE)
                        target_h = int(match.group(1)) if match else 32
                    print(f"   [DEBUG] Transform: {tf_name} -> Res: {target_h}x{target_h}")
                else:
                    model_tf = T.Compose([T.ToTensor(), T.Normalize(*CIFAR10_NORM)])
                    target_h = 32
                    print(f"   [DEBUG] Transform file {tf_name}.py not found. Defaulting to 32x32.")

                pth = Path(hf_hub_download(SOURCE_REPO, f"{name}.pth", cache_dir=str(temp_dl_dir)))
                spec = importlib.util.spec_from_file_location("mod", source.model_file(name))
                mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
                # Build the model for the input size it was trained with, as nn-dataset does.
                model = mod.Net((1,3,target_h,target_h), (10,), prm, "cpu")
                ckpt = torch.load(pth, map_location="cpu")
                # A checkpoint that does not match the model fails the model instead of being benchmarked.
                load_weights(model, ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt)
                model.eval()
                shape = (1, 3, target_h, target_h)

            dummy_input = (torch.randn(*shape),)

            # --- PROCESS FP32 ---
            print("   [PROCESS] FP32 Conversion...")
            fp32_tflite = temp_dl_dir / f"{name}_fp32.tflite"
            litert_torch.convert(model, dummy_input).export(str(fp32_tflite))
            
            # --- PROCESS INT8 ---
            int8_tflite = temp_dl_dir / f"{name}_int8.tflite"
            int8_success = False
            if calib_set is None:
                print("   [INFO] INT8 skipped: give --calib-dir with sample images to calibrate it.")
            else:
                print("   [PROCESS] INT8 Conversion...")
                try:
                    calib = calibration_images(calib_set, model_tf, shape[2:])
                    # Feed batches of the model's batch size (1 for LEMUR models; a .pt2 file
                    # may have been exported with more), repeating images if there are too few.
                    batch = shape[0]
                    calib = np.resize(calib, (max(len(calib), batch),) + calib.shape[1:])
                    def rep():
                        for j in range(0, len(calib) - batch + 1, batch):
                            yield [calib[j:j + batch]]
                
                    litert_torch.convert(
                        model,
                        dummy_input,
                        _ai_edge_converter_flags={
                            'optimizations': [tf.lite.Optimize.DEFAULT],
                            'representative_dataset': rep,
                            'target_spec': {'supported_ops': [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]},
                            'inference_input_type': tf.int8,
                            'inference_output_type': tf.int8
                        }
                    ).export(str(int8_tflite))
                    int8_success = True

                except Exception as e_int8:
                    print(f"   [WARN] INT8 Conversion failed: {e_int8}. Proceeding with FP32 benchmark only.")

            models_to_bench = [("fp32", fp32_tflite, fp32_dir)]
            if int8_success:
                models_to_bench.append(("int8", int8_tflite, int8_dir))

            for mode, tflite_path, save_dir in models_to_bench:
                if use_ai_hub:
                    print(f"   [AI Hub] Profiling {mode.upper()} on {device_model}...")
                    results = ai_hub.profile_tflite(
                        tflite_path, device_model, job_name=f"nn-lite_{name}_{mode}")
                    if results["cpu"]["status"] == "failed":
                        try:
                            with open(error_log, "a") as f:
                                f.write("=" * 72 + "\n")
                                f.write(f"timestamp: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
                                f.write(f"model:     {name}\n")
                                f.write(f"mode:      {mode}\n")
                                f.write(f"backend:   ai-hub\n")
                                f.write(f"device:    {device_model}\n")
                                f.write(f"extracted: {results['cpu'].get('error', '')}\n\n")
                        except Exception as log_err:
                            print(f"   [LOG WARN] could not write to {error_log}: {log_err}")
                    # AI Hub does not expose timed-run counts like benchmark_model; record 1.
                    iterations = 1
                    memory = ai_hub.empty_memory()
                    analytics = ai_hub.empty_analytics()
                else:
                    # A fixed name on the phone: model names come from file names, which may
                    # contain spaces or shell characters, and the path is used in shell commands.
                    dev_p = f"/data/local/tmp/nn_lite_{mode}.tflite"
                    push_model(tflite_path, dev_p)
                    phone_state = get_device_state()  # the state the model is measured in
                    warn_about(phone_state, "   ")

                    results = {
                        "cpu": run_bench(dev_p, "cpu", args.android_runs, log_path=error_log,
                                         model_name=name, mode=mode, affinity=affinity),
                        "gpu": run_bench(dev_p, "gpu", args.android_runs, log_path=error_log,
                                         model_name=name, mode=mode, affinity=affinity),
                        "npu": run_bench(dev_p, "npu", args.android_runs, log_path=error_log,
                                         model_name=name, mode=mode, affinity=affinity),
                    }
                    adb_shell(f"rm {dev_p}")
                    iterations = args.android_runs
                    memory = get_android_memory()
                    analytics = get_device_analytics(affinity, phone_state)

                final_data = build_record(name, device_model, os_ver, iterations,
                                          results, memory, shape, analytics)
                if not final_data["valid"]:
                    print(f"   [INVALID] {mode.upper()}: all backends failed, marking valid=false")

                if local:
                    model_folder = results_root / "custom" / mode / name
                else:
                    model_folder = save_dir / f"img-classification_cifar-10_acc_{name}"
                model_folder.mkdir(parents=True, exist_ok=True)
                with open(model_folder / f"android_{device_clean}.json", "w") as f:
                    json.dump(final_data, f, indent=2)

            print(f"   -> Successfully saved {' and '.join(m.upper() for m, _, _ in models_to_bench)} stats.")
            state["processed"].append(name)
            save_progress(state_file, state)
            session_counter += 1
            gc.collect()
            if temp_dl_dir.exists(): shutil.rmtree(temp_dl_dir); temp_dl_dir.mkdir()
            
        except Exception as e:
            print(f"   [FAIL] {name}: {e}")
            state["failed"].append(name)
            save_progress(state_file, state)

if __name__ == "__main__": main()