from pathlib import Path

import kagglehub

# Download latest version (kagglehub stores it in ~/.cache/kagglehub)
HANDLE = "mostafaabla/garbage-classification"
path = Path(kagglehub.dataset_download(HANDLE))

# kagglehub only checks its "complete" marker, not the files themselves.
# If the folder is empty (e.g. files were deleted), force a fresh download.
if not any(path.iterdir()):
    print("Cached dataset folder is empty, downloading again...")
    path = Path(kagglehub.dataset_download(HANDLE, force_download=True))

print("Path to dataset files:", path)

# Make the dataset reachable as proyecto_final/data
# (this file is in proyecto_final/src/scripts/, so go up two levels)
project_root = Path(__file__).resolve().parents[2]
link = project_root / "data"
if not link.exists():
    link.symlink_to(path, target_is_directory=True)
    print(f"Created link: {link} -> {path}")
else:
    print(f"{link} already exists, not touching it")
