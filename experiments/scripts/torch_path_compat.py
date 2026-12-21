"""Support Chinese Windows checkpoint paths with the pinned PyTorch 2.0.1.

Python opens Unicode paths correctly; PyTorch's native ZIP filename writer does
not in this version. File streams preserve the normal checkpoint format.
Install before importing Ultralytics, which captures torch.save at import time.
"""
import os
from functools import wraps


def install_torch_path_compat():
    import torch
    original_save = torch.save
    if getattr(original_save, '_hospital_unicode_path_compat', False):
        return

    @wraps(original_save)
    def save(obj, f, *args, **kwargs):
        if os.name == 'nt' and isinstance(f, (str, os.PathLike)):
            path = os.fsdecode(os.fspath(f))
            if not path.isascii():
                with open(f, 'wb') as stream:
                    return original_save(obj, stream, *args, **kwargs)
        return original_save(obj, f, *args, **kwargs)

    save._hospital_unicode_path_compat = True
    torch.save = save