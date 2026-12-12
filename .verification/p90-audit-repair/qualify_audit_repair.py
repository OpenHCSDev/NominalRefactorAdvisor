"""P90 birth/copy focused real controls and baseline; not a native full diff."""
from pathlib import Path
from collections import Counter
import hashlib,importlib,json,re,subprocess,sys
root=Path.cwd();out=Path(__file__).resolve().parent
files=['nominal_refactor_advisor/native_compilation.py','nominal_refactor_advisor/source_execution.py','nominal_refactor_advisor/captured_reference.py','nominal_refactor_advisor/codemod_import_graph.py','nominal_refactor_advisor/source_entry.py','.verification/p90-absorption-54700/native_controls.py','.verification/p90-absorption-54700/birth_controls.py','.verification/p90-construction-source/qualified_name_controls.py','.verification/p90-construction-source/qualified_name_probe.py','.verification/p90-construction-source/root_contents_controls.py','.verification/p90-main-integration/decorator_cut_probe.py','.verification/p90-root-normalization/mutation_cut.py','.verification/p90-slot-entry-54890/direct_slot_repro.py']
flags=['--follow-imports=silent','--no-incremental','--show-error-codes','--no-error-summary','--no-pretty']
hashes={f:hashlib.sha256((root/f).read_bytes()).hexdigest() for f in files}
# Invoking a script by pathname otherwise puts its directory, not the checkout,
# first on sys.path. Refuse a qualification against an installed product copy.
imports={}
for f in (path for path in files if path.startswith('nominal_refactor_advisor/')):
 module=importlib.import_module(f.removesuffix('.py').replace('/','.'))
 filename=module.__file__
 assert filename is not None,f
 loaded=Path(filename).resolve()
 assert loaded==(root/f).resolve(),(f,loaded)
 assert hashlib.sha256(loaded.read_bytes()).hexdigest()==hashes[f],f
 imports[f]={'loaded':str(loaded),'sha256':hashes[f]}
(out/'owner-import-preflight.json').write_text(json.dumps(imports,indent=2)+'\n')
for f in files:
 baseline=out/(Path(f).name+'.baseline.txt')
 baseline.write_bytes(subprocess.run(['git','show','84e31e50:'+f],capture_output=True,check=True).stdout)
jobs: list[tuple[str, list[str], str | None, int]]=[('actual-import-cycle-boundary',[sys.executable,str(root/'.verification/p90-final-audit/import_cycle_controls.py')],None,90),('assert-entry-boundary',[sys.executable,str(root/'.verification/p90-decorator-transport/assert_entry_boundary.py')],None,90),('native-controls',[sys.executable,str(root/'.verification/p90-absorption-54700/native_controls.py')],None,60),('birth-final',[sys.executable,str(root/'.verification/p90-absorption-54700/birth_controls.py')],None,90)]
control=root/'.verification/p90-construction-source/qualified_name_controls.py'
jobs.extend([('conditional-decorator-probe',[sys.executable,str(root/'.verification/p90-main-integration/decorator_cut_probe.py')],None,90),('qualified-name-retained',[sys.executable,str(control),str(root),'candidate'],None,90),('root-normalization',[sys.executable,str(root/'.verification/p90-construction-source/root_contents_controls.py')],None,100),('mutation-cut',[sys.executable,str(root/'.verification/p90-root-normalization/mutation_cut.py')],None,75),('direct-slot-normalized',[sys.executable,str(root/'.verification/p90-slot-entry-54890/direct_slot_repro.py'),str(root),'normalized'],None,75)])
shadow=[]
for f in files:shadow.extend(['--shadow-file',f,str(out/(Path(f).name+'.baseline.txt'))])
jobs.extend([('mypy-baseline',[sys.executable,'-m','mypy',*flags,*shadow,*files],None,100),('mypy-candidate',[sys.executable,'-m','mypy',*flags,*files],None,100)])
for i,f in enumerate(files):
 jobs.extend([(f'ruff-baseline-{i}',[sys.executable,'-m','ruff','check','--stdin-filename',f,'--output-format=json','-'],(out/(Path(f).name+'.baseline.txt')).read_text(),30),(f'ruff-candidate-{i}',[sys.executable,'-m','ruff','check',f,'--output-format=json'],None,30)])
for name,argv,content,seconds in jobs:
 print('START',name,flush=True)
 with (out/(name+'.log')).open('w') as log:result=subprocess.run(argv,cwd=root,input=content,text=True,stdout=log,stderr=subprocess.STDOUT,timeout=seconds)
 (out/(name+'.exit')).write_text(str(result.returncode)+'\n');print('EXIT',name,result.returncode,flush=True)
 assert result.returncode in ((0,1) if name.startswith(('mypy','ruff')) else (0,)),name
def mypy(name):
 # Preserve diagnostic code/text/multiplicity; normalize source addresses only.
 # Adding Mapping shifted the two existing no-redef secondary line references.
 return Counter(re.sub(r'\bon line \d+\b','on line <location>',re.sub(r':\d+: error:',': error:',s)) for s in (out/(name+'.log')).read_text().splitlines() if ': error:' in s)
b=mypy('mypy-baseline');c=mypy('mypy-candidate');print('MYPY',sum(b.values()),sum(c.values()),'NEW',list((c-b).elements()),flush=True);assert not c-b
for i in range(len(files)):
 def ruff(name):return Counter((x['code'],x['message']) for x in json.loads((out/(name+f'-{i}.log')).read_text()))
 b=ruff('ruff-baseline');c=ruff('ruff-candidate');print('RUFF',files[i],sum(b.values()),sum(c.values()),'NEW',list((c-b).elements()),flush=True);assert not c-b
assert hashes=={f:hashlib.sha256((root/f).read_bytes()).hexdigest() for f in files}
(out/'qualified-hashes.json').write_text(json.dumps(hashes,indent=2)+'\n')
print('COMPLETE_ROOT_NORMALIZATION_BOUNDARIES_NOT_DECORATOR_ACTIVATION_OR_NATIVE_NEW0',flush=True)
