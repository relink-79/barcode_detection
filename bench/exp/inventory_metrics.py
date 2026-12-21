"""지정 서가 영상의 shelf_assign.py 결과를 회차별로 평가한다.

python3 bench/exp/inventory_metrics.py path/to/shelf.json [path/to/shelf.json ...]
판정 자료는 결과 평가에만 쓴다. 다른 영상에 적용하려면 해당 영상의 기준이 필요하다.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from live_judge import load_catalog

VIDEO = 'camera-20261126-204150-617198.avi'
CATALOG = json.loads(Path(__file__).with_name('gt_books.json').read_text(encoding='utf-8'))['gt']
FIXED = {c: shelf.strip().upper() for c, shelf in CATALOG.items()}
SHELVES = set(FIXED.values())
# summary_results_20261211.md 3-4절의 복본·권차 포함 검토 결과와 A-6의 1947번 영상 확인.
MISPLACED = frozenset('0745647 0773946 0780937 0372674 0247102 0175650 0201834 '
                      '0343454 0178705 0190617 0331481 0391435 0327869'.split())
ABSENT = {'0810195', '0810196', '0810197'}
PRESENT = CATALOG.keys() - ABSENT


def rate(n, total):
    return {'count': n, 'total': total, 'rate': n / total if total else None}


def check_catalog(catalog):
    mapping = {c: row['shelf'].strip().upper() for c, row in catalog.items()}
    if {c: s for c, s in mapping.items() if s in SHELVES} != FIXED:
        raise ValueError('현재 서가 목록과 고정 자료의 책 번호·서가가 다릅니다')


def evaluate(data):
    labels = [item['code'].strip().upper() for item in data['labels']]
    if len(CATALOG) != 301 or len(PRESENT) != 298 or not MISPLACED <= PRESENT:
        raise ValueError('지정 영상의 기준 목록을 확인하세요')
    if len(labels) != 12 or set(labels) != SHELVES:
        raise ValueError('12개 서가 라벨이 모두 확인된 회차만 비교할 수 있습니다')
    books = data['books']
    unseen = CATALOG.keys() - books.keys()
    missing = [item['code'] for item in data['missing']]
    if len(missing) != len(unseen) or set(missing) != unseen:
        raise ValueError('미확인 목록이 실제 관측과 다릅니다')
    for c in CATALOG.keys() & books.keys():
        if books[c]['cat_shelf'].strip().upper() != FIXED[c]:
            raise ValueError(f'{c} 관측의 목록 서가가 기준과 다릅니다')
    if any(item['shelf'].strip().upper() != FIXED[item['code']] for item in data['missing']):
        raise ValueError('미확인 책의 목록 서가가 기준과 다릅니다')
    candidates = set()
    pairs = inversions = 0
    for shelf, row in data['shelves'].items():
        codes = row['candidates']
        if (shelf.strip().upper() not in SHELVES or len(set(codes)) != len(codes)
                or any(c not in CATALOG or c not in books or books[c]['shelf'] != shelf for c in codes)):
            raise ValueError(f'{shelf} 오배가 후보의 관측 서가를 확인하세요')
        correct = sum(c in CATALOG and b['shelf'] == shelf and FIXED[c] == shelf.strip().upper()
                      for c, b in books.items())
        if row['pairs'] != correct * (correct - 1) // 2 or not 0 <= row['inversions'] <= row['pairs']:
            raise ValueError(f'{shelf} 순서 비교 쌍 수가 일치하지 않습니다')
        candidates.update(codes)
        pairs += row['pairs']
        inversions += row['inversions']
    if any(books[c]['shelf'] is not None and books[c]['shelf'] not in data['shelves']
           for c in CATALOG.keys() & books.keys()):
        raise ValueError('관측한 목록 책의 서가별 집계가 누락됐습니다')
    false_alerts = unseen & PRESENT
    return {
        'listed_read': len(CATALOG) - len(unseen),
        'pair_agreement': rate(pairs - inversions, pairs),
        'misplacement_recall_proxy': rate(len(MISPLACED & candidates), len(MISPLACED)),
        'known_move_detected': '0372674' in candidates,
        'missed_misplacements': sorted(MISPLACED - candidates),
        'extra_candidates': sorted(candidates - MISPLACED),
        'before_first_label': sorted(c for c, b in books.items() if b['shelf'] is None),
        'outside_span': sorted(c for c, b in books.items() if b['beyond']),
        'other_shelf': sorted(c for c, b in books.items() if b['cls'] == '타서가'),
        'unlisted': sorted(c for c, b in books.items() if b['cls'] == '미등록'),
        'unseen': sorted(unseen),
        'video_absence_recall': rate(len(unseen & ABSENT), len(ABSENT)),
        'missed_absences': sorted(ABSENT - unseen),
        'physical_absence_recall': None,
        'false_alerts': sorted(false_alerts),
        'false_alert_rate': rate(len(false_alerts), len(PRESENT)),
        'false_share_of_alerts': rate(len(false_alerts), len(unseen)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('files', type=Path, nargs='+')
    args = parser.parse_args()
    check_catalog(load_catalog())
    runs = {}
    for path in args.files:
        try:
            runs[str(path)] = evaluate(json.loads(path.read_text(encoding='utf-8')))
        except (KeyError, ValueError, TypeError, OSError) as exc:
            parser.error(f'{path} — {exc}')
    print(json.dumps(dict(video=VIDEO, reviewed_misplacements=sorted(MISPLACED),
                          absent_in_video=sorted(ABSENT), runs=runs), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
