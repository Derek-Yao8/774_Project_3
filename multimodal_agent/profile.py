"""Training-only multimodal profiling. compute_profile is adapted from Project 2."""
import os,platform,subprocess
import numpy as np
from scipy import sparse

def compute_profile():
    total = available = None
    try:
        import psutil
        memory = psutil.virtual_memory()
        total, available = memory.total, memory.available
    except ImportError:
        if platform.system() == "Darwin":
            try:
                total = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, stderr=subprocess.DEVNULL))
            except (OSError, ValueError, subprocess.CalledProcessError):
                pass
        elif hasattr(os, "sysconf"):
            try:
                total = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
            except (ValueError, OSError):
                pass
    result = {
        "system": platform.system(), "architecture": platform.machine(),
        "logical_cpu_count": os.cpu_count(),
        "physical_memory_bytes": total,
        "available_memory_bytes_at_inspection": available,
        "memory_note": "Available system memory is a snapshot, not a training allocation or GPU memory budget.",
        "torch_version": None, "mps_available": None, "cuda_available": None,
        "suggested_device": "cpu", "backend_probe_error": None,
    }
    try:
        import torch
        result.update(torch_version=torch.__version__,
                      mps_available=bool(torch.backends.mps.is_available()),
                      cuda_available=bool(torch.cuda.is_available()))
        result["suggested_device"] = "cuda" if result["cuda_available"] else "mps" if result["mps_available"] else "cpu"
    except ImportError:
        result["backend_probe_error"] = "PyTorch is not installed; accelerator availability is unverified."
    except Exception as exc:
        result["backend_probe_error"] = f"PyTorch probe failed: {type(exc).__name__}: {exc}"
    return result


def profile_dataset(cfg, raw, labels, train, *, include_compute=True):
    """Only training rows contribute scientific summary statistics."""
    profiles = []
    for spec, values in zip(cfg['modalities'], raw):
        selected = [values[i] for i in train] if isinstance(values, list) else values[train]
        item = {'name': spec['name'], 'kind': spec['kind'], 'train_samples': len(train)}
        if isinstance(selected, list):
            item.update(mean_characters=float(np.mean([len(t) for t in selected])),
                        empty=sum(not t.strip() for t in selected))
        else:
            zero_fraction = (1-selected.nnz/np.prod(selected.shape) if sparse.issparse(selected)
                             else np.mean(selected == 0))
            item.update(features=selected.shape[1], sparsity=float(zero_fraction))
            if sparse.issparse(selected):
                mean=np.asarray(selected.mean(0)).ravel()
                variance=np.maximum(np.asarray(selected.power(2).mean(0)).ravel()-mean**2,0)
            else:variance=np.var(selected,axis=0)
            item['nonconstant_features']=int(np.sum(variance>1e-10))
        profiles.append(item)
    compute = compute_profile() if include_compute else {'suggested_device': 'cpu'}
    compute['selected_device'] = 'cpu'
    compute['selection_reason'] = 'User requested public datasets and local CPU execution.'
    return {'schema_version': '1.0', 'stage': 'multimodal_input_inspection',
            'dataset': cfg.get('name', 'Unnamed paired dataset'), 'objective': cfg['objective'], 'task': cfg['task'],
            'modalities': profiles, 'train_samples': len(train),
            'labels': {'available': labels is not None,
                       'training_classes': 0 if labels is None else len(np.unique(labels[train]))},
            'split_policy': {'inspected_split': 'train', 'fit_preprocessing_on': 'train',
                             'validation_for_selection': True, 'final_test_once': True},
            'compute': compute}


def render_summary(profile):
    lines = ['# Multimodal dataset inspection', '', f"Objective: {profile['objective']}", '',
             'Scientific statistics below use training observations only.', '',
             '| Modality | Kind | Training samples | Features | Zero fraction |',
             '|---|---|---:|---:|---:|']
    for item in profile['modalities']:
        lines.append(f"| {item['name']} | {item['kind']} | {item['train_samples']} | "
                     f"{item.get('features', 'text vocabulary not yet fitted')} | {item.get('sparsity', 'n/a')} |")
    lines += ['', f"Task: {profile['task']}. Selected device: CPU.",
              'Preprocessing and model training remain pending. No quality claims follow from this inspection.']
    return '\n'.join(lines)+'\n'
