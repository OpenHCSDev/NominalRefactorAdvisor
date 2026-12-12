"""Real parsed duplicate-source cycle demand; no source-authority exclusions."""
from pathlib import Path
from dataclasses import replace
from tempfile import TemporaryDirectory
from nominal_refactor_advisor.ast_tools import SourceModule
from nominal_refactor_advisor.python_module_identity import PythonModulePathIdentity
from nominal_refactor_advisor.codemod_import_graph import SourceModuleImportGraph
with TemporaryDirectory(prefix='nra-physical-cycle-') as folder:
 root=Path(folder)
 paths=[root/'first-owner'/'qualify.py',root/'second-owner'/'qualify.py',root/'alpha.py',root/'beta.py']
 def graph(texts):
  modules=[]
  for path,text in zip(paths,texts,strict=True):
   path.parent.mkdir(parents=True,exist_ok=True);path.write_text(text)
   modules.append(SourceModule.from_path_identity(PythonModulePathIdentity.from_import_root(path,path.parent),text).parse())
  return SourceModuleImportGraph.of_modules(modules)
 base=graph(['pass\n']*4)
 head=graph(['import alpha\n','import beta\n','pass\n','pass\n'])
 assert len(head.source_files_by_module_name['qualify'])==2
 edges,_=head._runtime_edges_and_lines()
 assert edges['qualify']==frozenset(('alpha','beta')),edges
 reverse=SourceModuleImportGraph(replace(head.source_index,files=tuple(reversed(head.source_index.files))),head.module_nodes_by_file_path)
 assert reverse._runtime_edges_and_lines()[0]==edges
 assert head.newly_introduced_cycles_against(base,changed_modules=frozenset(('qualify',)))==()
 print('ALL_DUPLICATE_SOURCE_EDGES_RETAINED_NO_CYCLE_NEEDS_NO_SITE_PICK',flush=True)
 cyclic=graph(['import alpha\n','import beta\n','import qualify\n','pass\n'])
 try:cyclic.newly_introduced_cycles_against(base,changed_modules=frozenset(('qualify',)))
 except ValueError as error:
  assert "Module identity 'qualify' has multiple source authorities" in str(error),error
  assert all(str(path) in str(error) for path in paths[:2]),error
 else:raise AssertionError('Ambiguous actual cycle owner silently selected')
 print('AMBIGUOUS_NEW_CYCLE_SITE_STILL_REFUSED_WITH_ALL_PHYSICAL_OWNERS',flush=True)
 print('COMPLETE_IMPORT_CYCLE_DEMAND_BOUNDARY_NOT_NATIVE_SELF_DIFF',flush=True)
