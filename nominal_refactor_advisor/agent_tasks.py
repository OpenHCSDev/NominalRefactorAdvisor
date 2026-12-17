"""What an agent is trying to do, and the `nra` command that does it.

One declaration of the task-first table: `nra --help` renders every section, `nra query
--help` and `nra codemod --help` render their own, so the three screens never disagree
about which command answers which question.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class AgentTask:
    """One question an agent has, and the command that answers it."""

    question: str
    command: str

    def line(self, width: int) -> str:
        return f"  {self.question:<{width}}  {self.command}"


@dataclass(frozen=True)
class AgentTaskSection:
    """A heading and the tasks under it."""

    heading: str
    tasks: tuple[AgentTask, ...]

    def render(self, width: int) -> str:
        return "\n".join((self.heading, *(task.line(width) for task in self.tasks)))


FILE_CONTEXT = AgentTask("Before editing a file", "nra query file-context path/to/file.py")
CLASS_SHAPE = AgentTask("What is this class? MRO, overrides, subclasses", "nra query mro ClassName")
FIND_SYMBOL = AgentTask("Where is X, who calls it, show its source", "nra query symbol Class.method --source")
FIELD_ACCESSES = AgentTask("Who reads or writes this field?", "nra query field name --receiver ClassName")
EXISTING_OWNER = AgentTask("Does something already do this?", 'nra query owners "group items by twin key"')

UNDERSTAND = AgentTaskSection(
    "Understand code before you read or grep it (static, cached, no imports run):",
    (
        AgentTask("Where is the biggest -LOC payoff? (emit runnable chain)", "nra query leverage . --emit-chain | nra codemod chain --plan -"),
        AgentTask("Collapse parallel paths, DTO overlaps & converter chains (-LOC)", "nra query parallel-paths . --emit-chain [--with SIBLING]"),
        AgentTask("Hoist shared class members into one base (incl. cross-repo)", "nra query shared-members . [--with SIBLING]"),
        AgentTask("How do I cut a layer boundary & rank keystone hubs?", 'nra boundary . --layer-rule "L1 !-> L3"'),
        FILE_CONTEXT,
        CLASS_SHAPE,
        FIND_SYMBOL,
        FIELD_ACCESSES,
        EXISTING_OWNER,
        AgentTask("Which entry points reach X, by which chain?", "nra query reachers Class.method --entry-points"),
        AgentTask("Which tests can my change reach?", "nra query affected . --diff-base origin/main --include-tests --in tests"),
        AgentTask("What does this module drag in?", "nra query closure pkg.mod | deps pkg.mod | external-deps --pkg torch"),
        AgentTask("Reads of members that no longer exist", "nra query stale-members ."),
        AgentTask("Hot loops calling .item()/.cpu()", "nra query calls item,cpu . --in-loop"),
        AgentTask("Am I measuring the same thing twice?", "nra query repeated-measurements ."),
        AgentTask("Is one fact kept in two stores?", "nra query parallel-facts ."),
        AgentTask("How do I carve this monolith?", "nra query slice pkg.monolith"),
    ),
)

CHANGE = AgentTaskSection(
    "Change every site at once, proved first (dry run by default; add --apply; zero shims):",
    (
        AgentTask("Apply the whole-repo refactor frontier in one shot", "nra fix --frontier --apply --drop-failing ."),
        AgentTask("Run a multi-step codemod chain atomically over one parse", "nra codemod chain --plan plan.json --apply --drop-failing"),
        AgentTask("Collapse hollow subclasses, hollow-to-enum, namespace bags, phantom ABCs", "nra codemod collapse-hollow-subclasses | collapse-hollow-to-enum | collapse-namespace-class | collapse-phantom-abc"),
        AgentTask("Push enum switches & shadow enums onto the owning Enum", "nra codemod push-enum-switch | collapse-shadow-enum-strategy"),
        AgentTask("Collapse hand-copied dataclass converter chains (replace/project_dataclass)", "nra codemod collapse-converter-chain FILE Qualname --apply"),
        AgentTask("Collapse single-caller wrapper/mixin; inline thin or delete dead module", "nra codemod collapse-single-caller-wrapper | collapse-mixin | inline-thin-module | delete-dead-module"),
        AgentTask("Merge structurally parallel classes across files", "nra codemod merge-parallel-classes ..."),
        AgentTask("Fix one finding (any `fix:` line points here)", "nra fix FILE:LINE --apply"),
        AgentTask("Give a family a shared base or mixin", "nra codemod hoist-base FILE Cls BASE_FILE Base | adopt-mixin"),
        AgentTask("Members several classes declare identically", "nra codemod extract-mixin --members a,b --from A,B --to FILE:Mixin"),
        AgentTask("A base subset several classes list", "nra codemod compose-bases --bases X,Y --from A,B --to FILE:Composite"),
        AgentTask("Swap one base class for another", "nra codemod rebase-class FILE:Cls --from a:Old --to b:New"),
        AgentTask("An argument every method takes first (stop threading it)", "nra codemod bind-leading-arg FILE Class param"),
        AgentTask("Overrides that only return a constant", "nra codemod method-to-classvar FILE Base method"),
        AgentTask("Rename a member: family, typed callers, getattr", "nra codemod rename-member FILE Class old new"),
        AgentTask("Delete a member nothing reads, kwargs too", "nra codemod delete-member FILE Class member"),
        AgentTask("Rename a module-level class/function/name", "nra codemod rename FILE old new"),
        AgentTask("Rename a parameter, overrides and keyword calls", "nra codemod rename-param FILE func old new"),
        AgentTask("Make an `= None` parameter required", "nra codemod require-param FILE func param"),
        AgentTask("Add a required param (prefer subclass/owner over `= None`)", "nra codemod add-param FILE Class.method name --at-callers EXPR"),
        AgentTask("Move a module or package, rewrite importers", "nra codemod move SRC DST | move-package SRC_DIR DST_DIR"),
        AgentTask("Carve symbols out of a monolith", "nra codemod extract SRC DST --roots A,B"),
        AgentTask("Delete a facade, retarget its importers", "nra codemod dissolve SRC --successor DST"),
        AgentTask("A strict getter beside its lenient twin", "nra codemod merge-fact-pair FILE Class strict lenient new"),
        AgentTask("Two classes that are one class written twice", "nra codemod merge-twins FILE A B [--keep A] [--rename New]"),
        AgentTask("A method that only forwards one call", "nra codemod inline-forwarder FILE Class method"),
        AgentTask("Constructions copying source.field=...", "nra codemod fold-kwargs FILE Class --from source"),
        AgentTask("A free function with a parameter pile", "nra codemod introduce-param-object FILE func NewClass"),
        AgentTask("`if TYPE_CHECKING:` imports", "nra codemod promote-guarded-import FILE"),
        AgentTask("Rewrite an expression shape everywhere", "nra codemod replace-pattern 'json.dumps($X)' 'dump($X)'"),
        AgentTask("...where a `del x` stops the rewrite reading x", "nra codemod replace-pattern 'f($X)' 'x.f($X)' --drop-dead-del"),
    ),
)

MERGE_GATE = AgentTask("Can I merge? (NEW: 0; Compression -LOC frontier + generalization-tax gate)", "nra PATHS --diff-base origin/main --fail-on-new")

GATE = AgentTaskSection(
    "Prove it before you merge:",
    (
        MERGE_GATE,
        AgentTask("Prove a cleanup PR compressed structure (blocks salami-slicing)", "nra PATHS --diff-base origin/main --fail-on-new --require-compression"),
        AgentTask("Credit cross-repo net LOC & sibling consumers on multi-repo refactors", "nra PATHS --with SIBLING --diff-base origin/main --fail-on-new --require-compression"),
        AgentTask("Enforce a minimum net LOC + structural reduction", "nra PATHS --diff-base origin/main --fail-on-new --min-net-reduction 20"),
        AgentTask("Did my refactor change behaviour?", "nra verify --diff-base origin/main --probe probe.py"),
        AgentTask("Clear a whole pattern class at once", "nra PATHS --class P37 --expect-zero"),
        AgentTask("Rank multi-step refactors by edit-surface payoff", "nra PKG --search-refactors"),
        AgentTask("Synthesize and apply the top refactor frontier in one pass", "nra fix --frontier --apply --drop-failing PKG"),
        AgentTask("Every finding, cached (plans & economics on by default)", "nra PATHS --raw-findings [--json]"),
        AgentTask("Run the NRA checkout you are editing", "nra --from CHECKOUT ARGS..."),
    ),
)


def render_sections(sections: Iterable[AgentTaskSection]) -> str:
    """The sections, their task column aligned across all of them."""

    chosen = tuple(sections)
    width = max(len(task.question) for section in chosen for task in section.tasks)
    return "\n\n".join(section.render(width) for section in chosen)
