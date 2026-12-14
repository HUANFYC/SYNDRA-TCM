"""Standard-library-only source/configuration checks; no model imports."""
import ast
import json
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root/"src"))
from syndra_tcm.config import load_config, resolve_graph_output_dim
from syndra_tcm.contracts import BRANCHES, MODEL_FORMAT

config = load_config(root/"config/default.yaml")
assert [resolve_graph_output_dim(config["graph"], width) for width in (768, 1024)] == [768, 1024]
assert resolve_graph_output_dim({**config["graph"], "output_dim": 512}, 768) == 512
assert BRANCHES == ("cc", "graph")

files = [path for folder in ("src", "tests", "scripts") for path in (root/folder).rglob("*.py")]
for path in files:
    source = path.read_text(encoding="utf-8")
    ast.parse(source, filename=str(path), feature_version=(3, 8))

private = json.loads((root/"config/private_config.example.yaml").read_text())
training = root/"src/syndra_tcm/training"
protocol = ast.parse((training/"protocol.py").read_text())
exports = {node.name for node in protocol.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
for node in ast.parse((training/"__init__.py").read_text()).body:
    if isinstance(node, ast.ImportFrom) and node.module == "protocol":
        assert all(alias.name in exports for alias in node.names), "Unresolved training package export"


def leaves(value):
    if isinstance(value, dict):
        for item in value.values():
            yield from leaves(item)
    else:
        yield value


assert list(leaves(private)) and all(value == "" for value in leaves(private))
assert "config/private_config.yaml" in (root/".gitignore").read_text()
assert not any(name in sys.modules for name in ("torch", "dgl", "transformers"))
print(json.dumps({"ast_files": len(files), "seed": config["seed"],
                  "branch_order": list(BRANCHES), "model_format": MODEL_FORMAT,
                  "private_template_empty": True, "model_imports_executed": False}))
