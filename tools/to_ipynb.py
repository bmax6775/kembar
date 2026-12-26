"""notebook/kembar.py (percent cells) -> notebook/kembar.ipynb"""
import re, nbformat as nb
s = open('notebook/kembar.py').read(); n = nb.v4.new_notebook(); n.metadata = {'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}, 'language_info': {'name': 'python'}}
for p in re.split(r'(?m)^# %%', s)[1:]:
    if p.startswith(' [markdown]'): n.cells.append(nb.v4.new_markdown_cell(re.sub(r'(?m)^# ?', '', p.split('\n', 1)[1]).strip()))
    else: n.cells.append(nb.v4.new_code_cell(p.split('\n', 1)[1].strip()))
for i, c in enumerate(n.cells): c.id = f'c{i}'
nb.write(n, 'notebook/kembar.ipynb'); print(len(n.cells), 'cells')
