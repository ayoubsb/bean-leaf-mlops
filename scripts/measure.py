"""Measure inference time and memory, for the report."""
import time
from pathlib import Path

import psutil

from app.model import LeafModel


def main():
    model = LeafModel(Path("models"))
    data = next(Path("data/test").rglob("*.jpg")).read_bytes()
    model.predict(data)  # warm-up
    start = time.perf_counter()
    for _ in range(50):
        model.predict(data)
    print(f"Mean inference time: {(time.perf_counter() - start) / 50 * 1000:.1f} ms")
    print(f"Process memory: {psutil.Process().memory_info().rss / 1024**2:.0f} MB")
    size = sum(f.stat().st_size for f in Path("models").iterdir())
    print(f"Model files: {size / 1024**2:.1f} MB")


if __name__ == "__main__":
    main()
