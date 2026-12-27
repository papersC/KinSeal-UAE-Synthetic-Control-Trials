from pathlib import Path
import re
root=Path(__file__).resolve().parents[1]
p=root/"paper"/"main.tex"
s=p.read_text()
for name in ["models","main","subgroups","ablation","gas"]:
    content=(root/"paper"/"tables"/(name+".tex")).read_text().strip()
    pattern="% BEGIN TABLE "+name+chr(10)+".*?"+chr(10)+"% END TABLE "+name
    replacement="% BEGIN TABLE "+name+chr(10)+content+chr(10)+"% END TABLE "+name
    s,n=re.subn(pattern,lambda m:replacement,s,flags=re.S)
    if n!=1:
        raise RuntimeError("Could not locate table "+name)
p.write_text(s)
