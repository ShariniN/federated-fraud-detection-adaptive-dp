"""ServerApp shim: puts the project on sys.path and runs the framework's server loop."""
import os
import sys

from flwr.app import Context
from flwr.serverapp import Grid, ServerApp

app = ServerApp()


@app.main()
def main(grid: Grid, context: Context) -> None:
    root = os.path.abspath(str(context.run_config['project-root']))
    if root not in sys.path:
        sys.path.insert(0, root)
    os.environ['PYTHONPATH'] = root + os.pathsep + os.environ.get('PYTHONPATH', '')
    os.chdir(root)
    from src.federated.flower_engine import _flwr_main
    _flwr_main(grid, context)
