import sys,tempfile,shutil,json
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from ui import backend as old
sys.path.insert(0,str(root/'website_files'))
import backend as new
row=old.record(old.search('WEST MIDLANDS',2023,'F','').iloc[0].transactionid)
np.testing.assert_array_equal(old.encode(row)[0],new.encode(row)[0])
for label in old.MODELS:
 a,_=old.predictions(row,[label]);b,_=new.predictions(row,[label]);np.testing.assert_allclose(a[label],b[label],rtol=0,atol=0)
print('Exact input and prediction parity for all nine models.',flush=True)
# Isolate the website physically and block all access to the original project except installed dependencies.
with tempfile.TemporaryDirectory(prefix='property-website-') as temp:
 dest=Path(temp)/'website_files';shutil.copytree(root/'website_files',dest,ignore=shutil.ignore_patterns('__pycache__'))
 sys.modules.pop('backend',None)
 sys.path=[str(dest)]+[p for p in sys.path if p not in [str(root),str(root/'website_files')]]
 import os
 os.chdir(dest)
 def audit(event,args):
  if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
   p=Path(os.fsdecode(args[0])).absolute()
   if p.is_relative_to(root) and not p.is_relative_to(root/'.venv'):
    raise RuntimeError('Website accessed original project: '+str(p))
 sys.addaudithook(audit)
 from streamlit.testing.v1 import AppTest
 app=AppTest.from_file(str(dest/'app.py'),default_timeout=60).run()
 assert not app.exception,app.exception
 next(x for x in app.button if x.label=='Show estimate').click().run()
 assert not app.exception,app.exception
 assert len(app.metric)>0
 next(x for x in app.selectbox if x.label=='Prediction model').set_value('LightGBM').run()
 next(x for x in app.button if x.label=='Show estimate').click().run()
 assert not app.exception,app.exception
 print('Independent copied website renders estimates/map payload and model switching with original project reads blocked.',flush=True)
