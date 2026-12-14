"""R2: live_judge.ckey 가 order_eval.py·shelf_assign.py 의 ckey 와 목록 엑셀의 모든 행에서 같은 값인가. (두 원본은 import 시 인자 파싱이 있어 ast 로 함수만 꺼낸다)"""
import ast, re, sys
sys.path.insert(0, '/home/jetson/cho/bench/exp')
import live_judge
CONS = live_judge.CONS
def load_fn(path, names):
    src = open(path).read(); tree = ast.parse(src)
    ns = dict(re=re, CONS=CONS)
    for n in tree.body:
        if isinstance(n, ast.FunctionDef) and n.name in names:
            exec(compile(ast.Module([n], []), path, 'exec'), ns)
        if isinstance(n, ast.Assign) and any(getattr(t, 'id', '') == 'CONS' for t in n.targets):
            exec(compile(ast.Module([n], []), path, 'exec'), ns)
    return ns
a = load_fn('/home/jetson/cho/bench/exp/order_eval.py', {'ckey'})
b = load_fn('/home/jetson/cho/bench/exp/shelf_assign.py', {'ckey'})
from openpyxl import load_workbook
rows = [r for r in load_workbook(live_judge.XLSX, read_only=True, data_only=True).worksheets[0].iter_rows(min_row=2, values_only=True) if r[1]]
bad = 0
for r in rows:
    call = str(r[8] or '')
    x, y, z = live_judge.ckey(call), a['ckey'](call), b['ckey'](call)
    if not (x == y == z): bad += 1; print('불일치', r[1], call, x, y, z)
# lis_keep 도 같은 함수인지 임의 수열 200개로
import random
la, lb = load_fn('/home/jetson/cho/bench/exp/shelf_assign.py', {'lis_keep'}), None
la['bisect'] = __import__('bisect'); 
la = load_fn('/home/jetson/cho/bench/exp/shelf_assign.py', {'lis_keep'}); la['bisect'] = __import__('bisect')
random.seed(1); badl = 0
for _ in range(200):
    s = random.sample(range(60), 40)
    if live_judge.lis_keep(s) != la['lis_keep'](s): badl += 1
print(f'목록 행 {len(rows)}개, ckey 불일치 {bad}개 (live_judge = order_eval = shelf_assign); lis_keep 임의 수열 200개 불일치 {badl}개')
sys.exit(1 if bad or badl else 0)
