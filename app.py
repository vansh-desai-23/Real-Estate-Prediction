"""Compatibility launcher; the independent website lives in website_files/."""
import runpy
import sys
from pathlib import Path
website=Path(__file__).resolve().parent/'website_files'
if str(website) not in sys.path:sys.path.insert(0,str(website))
runpy.run_path(str(website/'app.py'),run_name='__main__')
