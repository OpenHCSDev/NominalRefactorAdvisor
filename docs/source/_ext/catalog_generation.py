"""Generate Sphinx RST catalog pages directly from Clean-Core DeclaredFamily registries."""

from __future__ import annotations

from pathlib import Path

from nominal_refactor_advisor.laws import StructuralLaw
from nominal_refactor_advisor.morphisms import registered_operations
from nominal_refactor_advisor.queries import registered_query_verbs


def generate_api_reference_pages(source_dir: Path) -> None:
    api_dir = source_dir / "api"
    api_dir.mkdir(parents=True, exist_ok=True)

    laws = StructuralLaw.registered_laws()
    ops = registered_operations()
    verbs = registered_query_verbs()

    pattern_lines = [
        "Pattern Catalog",
        "===============",
        "",
        "Registered TOSEM Paper 1 Rung-5 structural laws:",
        "",
    ]
    for law in laws:
        pattern_lines.append(
            f"- ``{law.pattern_id}`` (``{law.__name__}``): {law.title}"
        )
    (api_dir / "pattern_catalog.rst").write_text(
        "\n".join(pattern_lines) + "\n", encoding="utf-8"
    )
    (api_dir / "detector_catalog.rst").write_text(
        "Detector Catalog\n================\n\n" + "\n".join(pattern_lines[3:]) + "\n",
        encoding="utf-8",
    )
    (api_dir / "detector_reference.rst").write_text(
        "Detector Reference\n==================\n\n.. automodule:: nominal_refactor_advisor.laws\n   :members:\n",
        encoding="utf-8",
    )

    codemod_lines = [
        "Codemod Catalog",
        "===============",
        "",
        "Quotient-oracle-verified algebraic morphisms and query verbs:",
        "",
    ]
    for op in ops:
        codemod_lines.append(
            f"- ``nra codemod {op.verb_name}`` (``{op.__name__}``): {op.summary}"
        )
    codemod_lines.append("")
    for v in verbs:
        codemod_lines.append(
            f"- ``nra query {v.verb_name}`` (``{v.__name__}``): {v.summary}"
        )
    (api_dir / "codemod_catalog.rst").write_text(
        "\n".join(codemod_lines) + "\n", encoding="utf-8"
    )

    (api_dir / "public_api.rst").write_text(
        "Public API\n==========\n\n.. automodule:: nominal_refactor_advisor\n   :members:\n   :no-index:\n",
        encoding="utf-8",
    )
    (api_dir / "detection_substrate.rst").write_text(
        "Detection & Morphism Substrate\n==============================\n\n"
        ".. automodule:: nominal_refactor_advisor.morphisms\n   :members:\n",
        encoding="utf-8",
    )
    (api_dir / "observation_substrate.rst").write_text(
        "ProgramGraph Observation Substrate\n==================================\n\n"
        ".. automodule:: python_introspect.program_graph\n   :members:\n",
        encoding="utf-8",
    )
    (api_dir / "theory_and_results.rst").write_text(
        "Theory and Results\n==================\n\n"
        ".. automodule:: nominal_refactor_advisor.model\n   :members:\n\n"
        ".. automodule:: nominal_refactor_advisor.queries\n   :members:\n",
        encoding="utf-8",
    )
