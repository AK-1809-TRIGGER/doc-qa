"""Render AWS task JSON from identifiers; no cloud CLI calls or secret values."""

import json
import os
from pathlib import Path
from string import Template

REQUIRED = ("EXECUTION_ROLE_ARN", "DOCQA_IMAGE", "SECRET_ARN", "AWS_DEFAULT_REGION")


def main():
    missing = [variable for variable in REQUIRED if not os.environ.get(variable)]
    if missing:
        raise SystemExit("Missing identifiers: " + ", ".join(missing))
    # Escape JSON strings rather than inserting arbitrary environment text.
    variables = {key: json.dumps(os.environ[key])[1:-1] for key in REQUIRED}
    template = Path(__file__).with_name("task-definition.template.json")
    rendered = json.loads(Template(template.read_text()).substitute(variables))
    print(json.dumps(rendered, indent=2))


if __name__ == "__main__":
    main()
