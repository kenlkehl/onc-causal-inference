"""Render the audit as a single HTML reading copy, including the figure."""
import base64,re
from pathlib import Path
from markdown_it import MarkdownIt
here=Path(__file__).resolve().parent
src=here.with_suffix(".md")
doc=src.read_text()
assert '`EXACTNEG`' not in doc
md=MarkdownIt("commonmark",{'html':False}).enable('table')
for p in (src,here/"README.md"):
    for ref in re.findall(r'\]\(([^)]+)\)',p.read_text()):
        if '://' not in ref:
            path=p.parent/ref.split('#')[0]
            assert path.is_file(),path
            if '#L' in ref:
                assert int(ref.split('#L')[-1])<=len(path.read_bytes().splitlines()),ref
html=md.render(doc)
titles=re.findall('<h2>(.*?)</h2>',html)
menu=[]
for i,title in enumerate(titles):
    html=html.replace(f'<h2>{title}</h2>',f'<h2 id="s{i}">{title}</h2>')
    menu.append(f'<a href="#s{i}">{title}</a>')
img=base64.b64encode((here/'diagnostics.png').read_bytes()).decode('ascii')
html=re.sub(r'src="[^"]+diagnostics.png"',f'src="data:image/png;base64,{img}"',html)
assert 'data:image/png' in html
print("Headings",len(menu),"Tables",html.count('<table>'))
html=html.replace('<table>','<div class="scroll"><table>').replace('</table>','</table></div>')
style="""
*{box-sizing:border-box}
body{margin:0;color:#1b3246;background:#fcfdfc;font:17px/1.62 system-ui,sans-serif;border-top:6px solid #0c6269}
main{max-width:1010px;padding:35px clamp(16px,4vw,54px) 100px;margin:auto}
h1,h2,h3{line-height:1.22;text-wrap:balance;color:#112d48}
h1{font-family:Georgia,serif;font-size:clamp(2rem,4vw,3.4rem);letter-spacing:-.035em;margin-bottom:.45em}
h1+p{font-size:14px;color:#0e6566}
h2{border-top:1px solid #b3cbce;padding-top:30px;font-size:1.58em;margin-top:2em}
h3{font-size:1.22em;margin-top:1.8em}
a{color:#095e80;text-decoration-thickness:1px;text-underline-offset:.18em}
strong{color:#112c44}
nav{padding:12px 20px;border-left:4px solid #1a7977;background:#f0f6f5;font-size:.9em}
nav a{display:block;margin:2px 0;text-decoration:none}
a:hover{text-decoration:underline}
img{max-width:100%}
code{background:#edf3f6;padding:2px 4px;font-size:.86em;white-space:normal;overflow-wrap:anywhere}
li{margin:10px 0}
.scroll{overflow:auto}
table{width:100%;border-collapse:collapse;font-size:14.5px;line-height:1.47;font-variant-numeric:tabular-nums}
tr:nth-child(even){background:#f0f5f6}
td,th{text-align:left;padding:10px 11px;border-bottom:1px solid #cfdddf;vertical-align:top}
th{background:#153951;color:#fff}
@media print{body{font-size:10pt;background:white;border:0}main{padding:0}h2,h3{break-after:avoid}tr,img{break-inside:avoid}table{font-size:8pt}td,th{padding:5px}th{color:#092f40}nav{display:none}.scroll{overflow:visible}}
"""
html=html.replace('<h2 id="s1">','<nav aria-label="Contents">'+''.join(menu[1:])+'</nav><h2 id="s1">')
src.with_suffix('.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Can the PFN tell which patients benefit?</title><style>'+style+'</style><main>'+html+'</main></html>')
