"""Download the Beans dataset (MIT licence) into data/."""
import urllib.request
import zipfile
from pathlib import Path

BASE = "https://huggingface.co/datasets/AI-Lab-Makerere/beans/resolve/main/data"
DATA = Path("data")


def main():
    DATA.mkdir(exist_ok=True)
    for split in ("train", "validation", "test"):
        if (DATA / split).is_dir():
            print(f"{split}: already present")
            continue
        archive = DATA / f"{split}.zip"
        print(f"{split}: downloading...")
        urllib.request.urlretrieve(f"{BASE}/{split}.zip", archive)
        with zipfile.ZipFile(archive) as content:
            content.extractall(DATA)
        archive.unlink()
        print(f"{split}: done")


if __name__ == "__main__":
    main()
