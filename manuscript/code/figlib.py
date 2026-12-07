import os, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, '..', 'figures', 'data'); OUT = os.path.join(HERE, '..', 'figures', 'out')
def load():
    return json.load(open(os.path.join(DATA, 'results.json'))), np.load(os.path.join(DATA, 'results.npz'))
def load_sens():
    p = os.path.join(DATA, 'sensitivity.json'); return json.load(open(p)) if os.path.exists(p) else None
TH = None
def thetas(res): return np.array(res['meta']['thetas']) / np.pi
def permtex(p): return r'$(' + r'\,'.join(str(x) for x in p) + r')$'

def load_run2():
    p = os.path.join(DATA, 'run2.json'); return json.load(open(p)) if os.path.exists(p) else None
