"""Rehearsal-hardware check for off-ledger dry runs (Fable 18:30 rule: records only on CPU, 2080 Ti, A6000 or a 1g slice; Neon 21:30:
a 3g slice is production hardware). NEW file, no torch import here (detect_gpu asks a subprocess).
  gpu_class(name, mem_gb) : CUDA-visible device name -> '2080ti' | 'a6000' | 'h200_1g' | 'h200_<n>g' | 'h200_full' | 'none' | 'unknown'
                            (torch names a MIG slice "NVIDIA H200 MIG 1g.18gb"; a "1g" name with > 24 GB visible is inconsistent -> unknown)
  detect_gpu(py)          : (name, visible GB, source) from torch in a subprocess, else nvidia-smi -L (one MIG line only)
  python -m mrv.wan_hw    : prints the class; exit 0 on rehearsal hardware, 2 otherwise
"""
import json, re, subprocess, sys

ALLOWED = ("2080ti", "a6000", "h200_1g")


def gpu_class(name, mem_gb=None):
    t = name or ""
    if not t:
        return "none"
    if "2080 Ti" in t:
        return "2080ti"
    if "A6000" in t:
        return "a6000"
    if "H200" in t:
        m = re.search(r"MIG (\d)g\.", t)
        if not m:
            return "h200_full"
        c = f"h200_{m.group(1)}g"
        if c == "h200_1g" and mem_gb is not None and mem_gb > 24:
            return "unknown"
        return c
    return "unknown"


def detect_gpu(py=sys.executable):
    try:
        r = subprocess.run([py, "-c", "import json, torch; ok = torch.cuda.is_available(); print(json.dumps({'name': torch.cuda.get_device_name() if ok else '', "
                                      "'mem': torch.cuda.get_device_properties(0).total_memory / 1e9 if ok else None}))"],
                           capture_output=True, text=True, timeout=300)
        j = json.loads(r.stdout.strip().splitlines()[-1])
        if j.get("name"):
            return j["name"], j.get("mem"), "torch"
    except Exception:  # noqa: BLE001
        pass
    try:
        r = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=60)
        lines = [l.strip() for l in r.stdout.splitlines() if l.strip()]
        mig = [l for l in lines if l.startswith("MIG ")]
        if len(mig) == 1:
            return f"{lines[0]} | {mig[0]}", None, "nvidia-smi -L"
        if lines and not mig:
            return lines[0], None, "nvidia-smi -L"
        return " | ".join(lines), None, "nvidia-smi -L (ambiguous)"
    except Exception:  # noqa: BLE001
        return "", None, "none"


def main():
    name, mem, src = detect_gpu()
    cls = gpu_class(name, mem)
    print(f"WAN_HW {name!r} ({cls}, {mem} GB, from {src}) -> {'rehearsal hardware' if cls in ALLOWED else 'REFUSED: not 2080 Ti / A6000 / h200 1g'}", flush=True)
    return 0 if cls in ALLOWED else 2


if __name__ == "__main__":
    sys.exit(main())
