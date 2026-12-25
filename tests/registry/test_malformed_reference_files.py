"""A reference file that cannot be read or parsed is a failed check, never a traceback (UP-0011).

`docs/references/papers.yaml` once held an unquoted value containing a colon and a space. That is not
valid YAML, and `opengrad-validate` died with PyYAML's `ScannerError` instead of reporting it:
`validate_references` loaded the file through `_paper_ids` with no error handling. PyYAML's errors
derive from `yaml.YAMLError`, which is not a `ValueError`, so the handler around the nearby
`registry/datasets.yaml` load let the same error through.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import yaml

from opengrad.registry.validate import check_references
from opengrad.registry.validators import validate_references
from opengrad.verification import FAIL

ROOT = Path(__file__).parents[2]

PAPERS = "docs/references/papers.yaml"
DATASETS = "registry/datasets.yaml"

# The entry's own case: the title's second ": " starts a mapping where none is allowed.
UNQUOTED_COLON = b"papers:\n- id: apigen\n  title: APIGen: Automated Pipeline\n"
NOT_UTF8 = b"papers:\n- id: \xff\xfe\n"
NOT_A_LIST = b"papers: 5\n"


@pytest.fixture
def scratch(tmp_path: Path) -> Path:
    for name in (DATASETS, "registry/dataset_record.schema.json", PAPERS):
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    return tmp_path


def test_the_unquoted_colon_case_is_not_valid_yaml() -> None:
    # Guards the fixture: if PyYAML ever accepted this text, the tests below would prove nothing.
    with pytest.raises(yaml.YAMLError):
        yaml.safe_load(UNQUOTED_COLON.decode("utf-8"))


def test_the_scratch_tree_has_other_errors_to_hide(scratch: Path) -> None:
    # The copied registry cites paths the temporary tree lacks. So "exactly one error" below means
    # the validator stopped at the unreadable file, not that it had nothing else to say.
    assert len(validate_references(scratch)) > 1


@pytest.mark.parametrize(
    "content",
    [UNQUOTED_COLON, NOT_UTF8, NOT_A_LIST],
    ids=["unquoted-colon", "not-utf8", "not-a-list"],
)
def test_a_malformed_papers_file_is_one_reference_error(scratch: Path, content: bytes) -> None:
    (scratch / PAPERS).write_bytes(content)
    errors = validate_references(scratch)
    assert len(errors) == 1, errors
    assert errors[0].startswith("papers.yaml: "), errors


def test_a_malformed_papers_file_fails_the_references_check(scratch: Path) -> None:
    (scratch / PAPERS).write_bytes(UNQUOTED_COLON)
    result = check_references(scratch)
    assert result.status == FAIL
    assert any(error.startswith("papers.yaml: ") for error in result.all_errors()), result.render()


def test_a_malformed_datasets_file_is_one_reference_error(scratch: Path) -> None:
    (scratch / DATASETS).write_bytes(
        b"datasets:\n- id: toolace\n  display_name: ToolACE: a title\n"
    )
    errors = validate_references(scratch)
    assert len(errors) == 1, errors
    assert errors[0].startswith("datasets.yaml: "), errors
