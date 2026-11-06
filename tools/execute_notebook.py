"""Execute the notebook using this Python interpreter and local kernel files."""
from pathlib import Path
import os
import sys

import nbformat
from jupyter_client import KernelManager
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
runtime = ROOT / "tmp" / "jupyter"
runtime.mkdir(parents=True, exist_ok=True)
os.environ["JUPYTER_RUNTIME_DIR"] = str(runtime)
os.environ["IPYTHONDIR"] = str(runtime / "ipython")
os.environ["MPLCONFIGDIR"] = str(runtime / "matplotlib")
path = ROOT / "notebooks" / "ddpg_interactive.ipynb"
notebook = nbformat.read(path, as_version=4)
manager = KernelManager(kernel_name="python3", connection_file=str(runtime / "kernel.json"))
manager.kernel_spec.argv[0] = sys.executable
client = NotebookClient(notebook, km=manager, timeout=180,
                        resources={"metadata": {"path": str(ROOT)}}, store_widget_state=True)
try:
    client.execute()
finally:
    if manager.has_kernel:
        manager.shutdown_kernel(now=True)
nbformat.write(notebook, path)
print(f"Executed {len(notebook.cells)} cells: {path}")
