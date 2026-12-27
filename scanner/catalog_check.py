from collections import defaultdict, Counter
from html import escape
from pathlib import Path
import re
from openpyxl import load_workbook
from inventory import shelf_id


def cell_text(cell):
    value = cell.value
    if value is None:
        return ''
    if isinstance(value, int) and re.fullmatch('0+', cell.number_format or ''):
        return str(value).zfill(len(cell.number_format))
    return str(value).strip()


def merge_inventories(snapshots):
    shelves = defaultdict(dict)
    pending = {}
    located = set()
    for snapshot in snapshots:
        for label, books in snapshot['shelves'].items():
            for book in books:
                key = book['text']
                existing = shelves[label].get(key)
                if existing is None or existing.get('assignment') == 'inferred':
                    shelves[label][key] = book
                located.add(key)
        for book in snapshot['unassigned']:
            pending[book['text']] = book
    return dict(shelves={k: list(v.values()) for k, v in shelves.items()},
                unassigned=[v for k, v in pending.items() if k not in located])


def final_f_one_variant(scan, reference):
    scan, reference = shelf_id(scan), shelf_id(reference)
    if not scan or not reference:
        return False
    prefix, _, suffix = scan.rpartition('-')
    other_prefix, _, other_suffix = reference.rpartition('-')
    return prefix == other_prefix and {suffix, other_suffix} == {'F', '1'}


def check_catalog(folder, inventory, report, fallback_folder=None):
    for candidate in (folder, fallback_folder):
        if candidate is None:
            continue
        paths = sorted(p for p in Path(candidate).glob('*') if p.is_file()
                       and p.suffix.lower() == '.xlsx' and not p.name.startswith('~$'))
        if paths:
            break
    else:
        raise ValueError('No XLSX in the configured catalog folders')
    expected = defaultdict(set)
    titles = defaultdict(set)
    for path in paths:
        workbook = load_workbook(path, read_only=True, data_only=True)
        try:
            for sheet in workbook.worksheets:
                for book, shelf, title_cell in sheet.iter_rows(min_row=2, min_col=2, max_col=4):
                    key, location = cell_text(book), cell_text(shelf)
                    if key:
                        expected[key].add(shelf_id(location) or location)
                        book_title = cell_text(title_cell)
                        if book_title:
                            titles[key].add(book_title)
        finally:
            workbook.close()
    if not expected:
        raise ValueError('No book numbers in column B')
    rows = []
    mismatch_sources = Counter()
    mismatch_books = set()

    counts = Counter()
    for actual, books in [*inventory['shelves'].items(), ('', inventory['unassigned'])]:
        for item in books:
            key = item['text'].strip()
            locations = expected.get(key)
            display = actual
            if not locations:
                status = '목록에 없는 책번호'
            elif not actual:
                status = '인식 서가 미확인'
            elif len(locations) != 1 or '' in locations:
                status = '엑셀 서가 확인 필요'
            else:
                reference = next(iter(locations))
                if (shelf_id(actual) or actual) == reference:
                    status = '일치'
                elif final_f_one_variant(actual, reference):
                    status = '일치 (보정)'
                    display = f'{actual} → {reference} (보정)'
                else:
                    status = '서가 불일치'
                    if item.get('assignment') == 'inferred':
                        source = '인식 시각으로 추정'
                    elif item.get('right_marker_seen') is True:
                        source = '파노라마 양쪽 표지 사이'
                    elif item.get('right_marker_seen') is False:
                        source = '파노라마 왼쪽 표지만 확인'
                    else:
                        source = '파노라마 오른쪽 표지 정보 없음'
                    mismatch_sources[source] += 1
                    mismatch_books.add(key)
            counts[status] += 1
            if item.get('assignment') == 'inferred':
                display += ' (추정)'
            book_title = ' / '.join(sorted(titles.get(key, ()))) or '—'
            cells = (key, book_title, display or '미확인', ', '.join(sorted(locations or [])) or '—', status)
            rows.append('<tr>' + ''.join('<td>'+escape(v)+'</td>' for v in cells) + '</tr>')
    title = '도서 서가 대조 결과'
    summary = ' · '.join(f'{s} {n}건' for s,n in counts.items()) or '이번 실행에서 읽은 도서가 없습니다.'
    details = ' · '.join(f'{source} {mismatch_sources[source]}건' for source in (
        '파노라마 양쪽 표지 사이', '파노라마 왼쪽 표지만 확인', '인식 시각으로 추정',
        '파노라마 오른쪽 표지 정보 없음') if mismatch_sources[source])
    diagnostic = (f'<h2>불일치가 나온 배정 방식</h2><p>{details}</p>'
                  f'<p>불일치 {sum(mismatch_sources.values())}건 · 중복 제외 {len(mismatch_books)}권</p>'
                  if details else '')
    report.write_text(f'<!doctype html><meta charset="utf-8"><title>{title}</title><style>body{{font:18px sans-serif;margin:2em}}td,th{{padding:.5em;border:1px solid #aaa}}table{{border-collapse:collapse}}</style><h1>{title}</h1><p>{summary}</p>{diagnostic}<table><tr><th>책번호</th><th>책 이름</th><th>인식 서가</th><th>엑셀 서가</th><th>결과</th></tr>'+''.join(rows)+'</table>',encoding='utf-8')
