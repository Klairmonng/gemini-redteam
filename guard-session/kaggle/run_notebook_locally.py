"""Execute a notebook's code cells in order, outside Jupyter. Stdlib only.

For local dry runs of the Kaggle notebooks: `%%writefile PATH` cells write their body to PATH,
every other code cell runs in one shared namespace, as a kernel would. Cells run inside a
running asyncio event loop, as in Jupyter, so code that calls asyncio.run() fails here too
instead of only on Kaggle. Stops at the first error.

    python3 kaggle/run_notebook_locally.py kaggle/vllm_smoke_kaggle.ipynb
"""

import asyncio
import json
import sys
from pathlib import Path


def main(path: str) -> int:
    cells = json.loads(Path(path).read_text(encoding="utf-8"))["cells"]
    namespace = {"__name__": "__main__"}
    for index, cell in enumerate(cells):
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        first, _, body = source.partition("\n")
        if first.startswith("%%writefile "):
            target = Path(first.split(maxsplit=1)[1])
            target.write_text(body, encoding="utf-8")
            print(f"[cell {index}] wrote {target}")
            continue
        if any(line.lstrip().startswith(("%", "!")) for line in source.splitlines()):
            print(f"[cell {index}] contains IPython magics; cannot run outside Jupyter", file=sys.stderr)
            return 2
        print(f"[cell {index}] running", flush=True)
        try:
            exec(compile(source, f"<cell {index}>", "exec"), namespace)
        except SystemExit as exc:
            print(f"[cell {index}] stopped: {exc}", file=sys.stderr)
            return 1
    return 0


async def in_event_loop(path: str) -> int:
    """Jupyter runs every cell while an event loop is running; do the same."""
    return main(path)


if __name__ == "__main__":
    sys.exit(asyncio.run(in_event_loop(sys.argv[1])))
