import sys, nbformat
from nbclient import NotebookClient
p = sys.argv[1]
nb = nbformat.read(p, as_version=4)
NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": "."}}).execute()
nbformat.write(nb, p)
print("executed", p)
