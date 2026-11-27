import sys
sys.path.insert(0, sys.argv[1])
from pypdf import PdfReader
r = PdfReader(sys.argv[2])
open(sys.argv[3], 'w').write('\n'.join(f'=== PAGE {i+1} ===\n' + (p.extract_text() or '') for i, p in enumerate(r.pages)))
