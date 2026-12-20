"""Regression tests for `collapse_single_consumer_mixin` `**kwargs` typing preflight (62655 #4)."""

from __future__ import annotations

from pathlib import Path

import pytest

from nominal_refactor_advisor.codemod_cli import run_codemod
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.refactors.collapse_mixin import (
    CollapseSingleConsumerMixinOperation,
)


def _run_collapse(
    tmp_path: Path,
    filename: str,
    source: str,
    qualname: str,
    *,
    apply: bool,
) -> Path:
    mod = tmp_path / filename
    mod.write_text(source, encoding="utf-8")
    op = CollapseSingleConsumerMixinOperation(
        target=SourceRewriteTarget(file_path=str(mod), qualname=qualname),
    )
    run_codemod((op,), paths=[tmp_path], apply=apply)
    return mod


def test_refuses_folded_mixin_init_kwargs_redirected_to_narrow_sibling_base(
    tmp_path: Path,
) -> None:
    """Folding a mixin whose `__init__(**kwargs: object)` calls `super().__init__(**kwargs)`
    directly onto a sibling base with a narrower typed parameter must be refused.
    """
    source = '''from __future__ import annotations


class ConfidenceHead:
    pass


class Reader:
    pass


class CapabilityBase:
    def __init__(self, **kwargs: object) -> None:
        super().__init__()


class NativeConfidenceHeadCapability(CapabilityBase):
    def __init__(
        self,
        confidence_head: ConfidenceHead,
        **kwargs: object,
    ) -> None:
        self.confidence_head = confidence_head
        super().__init__(**kwargs)


class ProprioceptionReaderCapability(CapabilityBase):
    def __init__(self, reader: Reader, **kwargs: object) -> None:
        self.reader = reader
        super().__init__(**kwargs)

    def read_state(self) -> Reader:
        return self.reader


class ConcreteAgent(ProprioceptionReaderCapability, NativeConfidenceHeadCapability):
    pass
'''
    with pytest.raises(ValueError, match="confidence_head: ConfidenceHead"):
        _run_collapse(
            tmp_path,
            "capabilities.py",
            source,
            "ProprioceptionReaderCapability",
            apply=False,
        )


def test_refuses_folded_mixin_kwargs_through_non_init_left_base_to_optional_narrow_param(
    tmp_path: Path,
) -> None:
    """MRO lookup skips bases without `__init__` and still catches optional narrower params."""
    source = '''from __future__ import annotations


class ConfidenceHead:
    pass


class CapabilityBase:
    def __init__(self, **kwargs: object) -> None:
        super().__init__()


class TagBase:
    tag: str = "default"


class NativeConfidenceHeadCapability(CapabilityBase):
    def __init__(
        self,
        confidence_head: ConfidenceHead | None = None,
        **kwargs: object,
    ) -> None:
        self.confidence_head = confidence_head
        super().__init__(**kwargs)


class TelemetryMixin(CapabilityBase):
    def __init__(self, telemetry: bool = True, **kwargs: object) -> None:
        self.telemetry = telemetry
        super().__init__(**kwargs)


class ConcreteAgent(TagBase, TelemetryMixin, NativeConfidenceHeadCapability):
    pass
'''
    with pytest.raises(ValueError, match=r"confidence_head: ConfidenceHead \| None"):
        _run_collapse(
            tmp_path,
            "optional_narrow_kwargs.py",
            source,
            "TelemetryMixin",
            apply=False,
        )


def test_allows_collapse_when_kwargs_is_any_or_explicitly_binds_narrow_param(
    tmp_path: Path,
) -> None:
    """Allow collapsing when `**kwargs` is typed as `Any` (no mypy `[arg-type]` break)."""
    source = '''from __future__ import annotations

from typing import Any


class ConfidenceHead:
    pass


class CapabilityBase:
    def __init__(self, **kwargs: Any) -> None:
        super().__init__()


class NativeConfidenceHeadCapability(CapabilityBase):
    def __init__(self, confidence_head: ConfidenceHead, **kwargs: Any) -> None:
        self.confidence_head = confidence_head
        super().__init__(**kwargs)


class ProprioceptionReaderMixin(CapabilityBase):
    def __init__(self, reader: str, **kwargs: Any) -> None:
        self.reader = reader
        super().__init__(**kwargs)


class ConcreteAgent(ProprioceptionReaderMixin, NativeConfidenceHeadCapability):
    pass
'''
    mod = _run_collapse(
        tmp_path,
        "any_kwargs.py",
        source,
        "ProprioceptionReaderMixin",
        apply=True,
    )
    updated = mod.read_text(encoding="utf-8")
    assert "class ProprioceptionReaderMixin" not in updated
    assert "class ConcreteAgent(NativeConfidenceHeadCapability):" in updated


def test_allows_collapse_when_sibling_base_accepts_object_kwargs_only(
    tmp_path: Path,
) -> None:
    """Allow collapsing when the post-collapse target `__init__` only has `object`-compatible params."""
    source = '''from __future__ import annotations


class CapabilityBase:
    def __init__(self, **kwargs: object) -> None:
        super().__init__()


class CompatibleSibling(CapabilityBase):
    def __init__(self, tag: object = None, **kwargs: object) -> None:
        self.tag = tag
        super().__init__(**kwargs)


class ReaderMixin(CapabilityBase):
    def __init__(self, reader: str, **kwargs: object) -> None:
        self.reader = reader
        super().__init__(**kwargs)


class ConcreteAgent(ReaderMixin, CompatibleSibling):
    pass
'''
    mod = _run_collapse(tmp_path, "compat_kwargs.py", source, "ReaderMixin", apply=True)
    updated = mod.read_text(encoding="utf-8")
    assert "class ReaderMixin" not in updated
    assert "class ConcreteAgent(CompatibleSibling):" in updated


def test_allows_collapse_when_explicit_keyword_binds_narrow_param(
    tmp_path: Path,
) -> None:
    """Allow collapsing when `super().__init__(confidence_head=..., **kwargs)` explicitly binds the narrow param."""
    source = '''from __future__ import annotations


class ConfidenceHead:
    pass


class CapabilityBase:
    def __init__(self, **kwargs: object) -> None:
        super().__init__()


class NativeConfidenceHeadCapability(CapabilityBase):
    def __init__(self, confidence_head: ConfidenceHead, **kwargs: object) -> None:
        self.confidence_head = confidence_head
        super().__init__(**kwargs)


class ReaderMixin(CapabilityBase):
    def __init__(
        self,
        reader: str,
        confidence_head: ConfidenceHead,
        **kwargs: object,
    ) -> None:
        self.reader = reader
        super().__init__(confidence_head=confidence_head, **kwargs)


class ConcreteAgent(ReaderMixin, NativeConfidenceHeadCapability):
    pass
'''
    mod = _run_collapse(tmp_path, "explicit_bind.py", source, "ReaderMixin", apply=True)
    updated = mod.read_text(encoding="utf-8")
    assert "class ReaderMixin" not in updated
    assert "class ConcreteAgent(NativeConfidenceHeadCapability):" in updated
