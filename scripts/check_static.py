"""Standard-library-only source/configuration checks; no model imports."""
import ast
import json
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root/"src"))
from syndra_tcm.config import load_config
from syndra_tcm.contracts import BRANCHES, MODEL_FORMAT

config = load_config(root/"config/default.yaml")
assert config["seed"] == 0
assert "tfidf" not in config
assert BRANCHES == ("cc", "graph")
assert not (root/"src/syndra_tcm/preprocessing/tfidf.py").exists()
files = [path for folder in ("src", "tests", "scripts") for path in (root/folder).rglob("*.py")]
for path in files:
    source = path.read_text(encoding="utf-8")
    ast.parse(source, filename=str(path))
    if path.is_relative_to(root/"src"):
        for forbidden in (".__class__ =", "._norm =", "fusion_token", "SLURM_JOB_ID"):
            assert forbidden not in source, (str(path), forbidden)
    for node in ast.walk(ast.parse(source)):
        imports = [alias.name for alias in node.names] if isinstance(node, ast.Import) else (
            [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
        assert not any(name.split(".")[0] in {"scipy", "sklearn"} or "preprocessing" in name
                       for name in imports), str(path)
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
