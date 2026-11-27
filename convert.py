import nbformat as nbf

code = open("solution.py", encoding="utf-8").read()
chunks = code.split("# %%")

nb = nbf.v4.new_notebook()
nb.cells = [nbf.v4.new_code_cell(c.strip()) for c in chunks if c.strip()]
nbf.write(nb, "solution_new.ipynb")