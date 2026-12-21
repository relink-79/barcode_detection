#!/usr/bin/env python3
"""E14 14b-4/5: 한 실행 json(t_start, t_end 가 있는 것)의 구간에서 실험 외 CPU(others_user)를 본다. 0.5 코어를 넘으면 오염이라 exit 9, 기록이 없으면 exit 10. run_queue_e14b.sh 가 부른다.
사용: venv-lab/bin/python exp/tech_b_oth.py <json>"""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from e11_offline import others_for, OTH_MAX  # noqa: E402

x = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
c = others_for(x)
print(json.dumps(dict(file=sys.argv[1], others_user=None if c is None else round(c[0], 3), others_proc=None if c is None else round(c[1], 3), others_sys=None if c is None else round(c[2], 3), n=None if c is None else c[3], contaminated=bool(c is not None and c[0] > OTH_MAX))))
sys.exit(9 if (c is not None and c[0] > OTH_MAX) else (10 if c is None else 0))
