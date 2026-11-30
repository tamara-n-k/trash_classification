from pathlib import Path

import kagglehub

# Download latest version (kagglehub stores it in ~/.cache/kagglehub)
path = Path(kagglehub.dataset_download("mostafaabla/garbage-classification"))
print("Path to dataset files:", path)

# Make the dataset reachable as ./data inside the project
link = Path(__file__).parent / "data"
if not link.exists():
    link.symlink_to(path, target_is_directory=True)
    print(f"Created link: {link} -> {path}")
else:
    print(f"{link} already exists, not touching it")
