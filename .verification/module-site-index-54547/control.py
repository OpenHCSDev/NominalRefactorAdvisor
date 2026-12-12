"""Actual source raw-index parity and call-count scaling; no mocked authority."""
from pathlib import Path
from collections import Counter, defaultdict
import ast
import sys
import inspect
from nominal_refactor_advisor.ast_tools import SourceModule, ParsedModuleSet
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.refactors.parameter_rename import ParameterMethodCalls, declaring_class
from nominal_refactor_advisor.source_geometry import SourceByteSpan
out=Path(__file__).resolve().parent
count=1200
text='class Scope:\n    def __init__(self, parents):\n        pass\n    def calls(self):\n'+''.join(f'        self.__init__(parents={i})\n' for i in range(count))
path=out/'actual_calls.py';path.write_text(text)
module=SourceModule.from_source_path(path,text).parse()
noise=[]
for i in range(119):
 p=out/f'noise{i}.py';s=f'def noise{i}(value):\n    return len((value,))\n';p.write_text(s)
 noise.append(SourceModule.from_source_path(p,s).parse())
snapshot=CodemodSourceSnapshot.from_modules(ParsedModuleSet((module,*noise)))
cls,_=declaring_class(snapshot,module.file_path,'Scope.__init__')
method=next(n for n in module.module.body[0].body if isinstance(n,ast.FunctionDef))
query=ParameterMethodCalls(snapshot,cls,method);repo=snapshot.product_flow_repository
codes={repo.source_projection.__func__.__code__:'projection',repo.resolve_function_call.__func__.__code__:'resolution'}
observed=Counter()
raw_index_code=query.call_sites_for_file.__func__.__code__
projection_code=repo.source_projection.__func__.__code__
def profile(frame,event,arg):
 if event!='call' or frame.f_code not in codes:return
 # Resolution legitimately consults projections transitively. Count only the
 # raw-site scanner's own visits, not the resolver's separate work.
 if frame.f_code is projection_code and frame.f_back.f_code is not raw_index_code:return
 observed[codes[frame.f_code]]+=1
sys.setprofile(profile)
index=query.call_sites_for_file(module.file_path)
sys.setprofile(None)
assert observed==Counter(projection=1),observed
assert len(index)==count
assert set(repo._source_projections)=={id(module)}
raw=defaultdict(list)
for context in repo.source_projection(module).compact.flow_contexts:
 for call in context.flow.calls:
  if context.file_path==module.file_path:raw[call.target_use.source_span].append((context,call))
assert tuple(index)==tuple(raw)
for span,occurrences in index.items():
 assert len(occurrences)==len(raw[span])
 assert all(c is oldc and v is oldv for (c,v),(oldc,oldv) in zip(occurrences,raw[span],strict=True))
observed.clear();sys.setprofile(profile)
selected=[]
for span in index:
 assert query.call_sites_for_file(module.file_path) is index
 selected.extend(query.call_resolutions_for_target(module.file_path,span))
sys.setprofile(None)
assert observed==Counter(resolution=count),observed
# Selected resolution may legitimately project other modules as part of its
# existing inference. The raw-index-only scope was checked before resolution.
assert len(selected)==count
print('ONE_RAW_OWNER_SCAN_ZERO_RESOLUTIONS',count,flush=True)
print('K_SITE_LOOKUPS_PROJECTION_CALLS',observed['projection'],'SELECTED_RESOLUTIONS',observed['resolution'],flush=True)
# Old eager answers independently resolve the complete actual repository.
old=defaultdict(list)
for resolution in repo.function_call_resolutions:old[resolution.context.file_path,resolution.call.target_use.source_span].append(resolution)
for resolution in selected:
 (before,)=old[resolution.context.file_path,resolution.call.target_use.source_span]
 assert before.context is resolution.context and before.call is resolution.call
 assert type(before.target_resolution) is type(resolution.target_resolution)
 assert before.target_resolution.possible_symbols==resolution.target_resolution.possible_symbols
missing=str(out/'missing.py')
assert query.call_sites_for_file(missing)=={}
assert query.call_sites_for_file(missing) is query.call_sites_for_file(missing)
file_query=ParameterMethodCalls(snapshot,cls,method)
metadata_function=type(file_query)._modules_by_file.func
metadata_code=metadata_function.__code__
lines,start=inspect.getsourcelines(metadata_function)
metadata_line=next(n for n,line in enumerate(lines,start) if 'modules.setdefault' in line)
visits=Counter()
def trace(frame,event,arg):
 if frame.f_code is metadata_code and event=='line' and frame.f_lineno==metadata_line:visits['modules']+=1
 return trace
observed.clear();sys.settrace(trace);sys.setprofile(profile)
for owner in (module,*noise):
 sites=file_query.call_sites_for_file(owner.file_path)
 assert file_query.call_sites_for_file(owner.file_path) is sites
sys.setprofile(None);sys.settrace(None)
assert visits['modules']==len(repo.modules)==120,visits
assert observed==Counter(projection=120),observed
assert file_query._modules_by_file[module.file_path]==(module,)
assert tuple(file_query._modules_by_file)==tuple(x.file_path for x in repo.modules)
print('K120_FILES_M120_MODULES_METADATA_VISITS',visits['modules'],'NOT',120*120,'RAW_OWNER_PROJECTIONS',observed['projection'],'RESOLUTIONS',observed['resolution'],flush=True)
print('COMPLETE_REAL_SOURCE_PARITY_AND_LINEAR_RAW_INDEX_NOT_END_TO_END_TIMING_OR_CURRENT_ACCEPTANCE',flush=True)
