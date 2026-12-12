"""Delete the diagnostic graph/bridge with NRA's typed declaration operations."""
from nominal_refactor_advisor.codemod import SourceRewriteTarget, run_codemod
from nominal_refactor_advisor.refactors.source_insertion import InsertBeforeTargetOperation
from nominal_refactor_advisor.refactors.target_deletion import DeleteTargetOperation

path = 'nominal_refactor_advisor/type_checker_session.py'
operations = [
    InsertBeforeTargetOperation(
        target=SourceRewriteTarget(file_path=path, qualname='TypeErrors.require_available'),
        source='''    @staticmethod
    def options() -> Options:
        """Diagnostic build flags, shared by the exact baseline key and fresh builds."""

        options = TypeCheckerSession.options()
        options.incremental = True
        options.fine_grained_incremental = True
        options.use_fine_grained_cache = False
        options.local_partial_types = True
        options.cache_dir = os.devnull
        options.export_types = False
        options.preserve_asts = True
        options.ignore_errors = False
        return options

''',
    ),
    *(DeleteTargetOperation(target=SourceRewriteTarget(file_path=path, qualname=name))
      for name in (
          'ScannedBuild.whole_scan_errors',
          'WholeScanBuild.whole_scan_errors',
          'ImportClosureBuild.whole_scan_errors',
          'FineGrainedTypeChecker.shared_type_errors',
          'FineGrainedTypeChecker._invalidate_shared_type_errors',
          '_incremental_type_errors_slot',
          'FineGrainedTypeErrors',
      )),
]
# Whole-repository callers were traced separately. This is a deliberate semantic
# deletion, not a claim that deleting the old public methods preserves their API.
result = run_codemod(operations, path, auto_context=False, apply=True)
print('APPLIED', result.applied, 'PATHS', result.written_paths, flush=True)
