"""Export RagFlow REST v1 OpenAPI specification to docs/openapi.v1.json."""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from ragflow.api.app import create_app


def main() -> None:
    app = create_app()
    schema = app.openapi()
    out = ROOT / "docs" / "openapi.v1.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(schema, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exported RagFlow OpenAPI v1 schema ({len(schema.get('paths', {}))} paths) to {out}")


if __name__ == "__main__":
    main()
