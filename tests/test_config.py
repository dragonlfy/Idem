from __future__ import annotations

import os

from svm.config import load_config


def test_backend_python_symlink_is_not_dereferenced(tmp_path) -> None:
    target = tmp_path / "python-target"
    target.write_text("", encoding="utf-8")
    link = tmp_path / "venv-python"
    os.symlink(target, link)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "\n".join(
            [
                "paths:",
                "  work_dir: ./work",
                "datasets: {}",
                "models: {}",
                "environment:",
                "  backend_python: ./venv-python",
            ]
        ),
        encoding="utf-8",
    )
    config, _ = load_config(config_path)
    assert config["environment"]["backend_python"] == str(link.absolute())

