"""최종 보고서 PDF 한 개를 만든다 (보드 측정 없음, 기존 문서와 그림을 묶기만 한다).

입력: results/final_report_src/front.md (요약편, [[BODY]]와 [[E7]] 자리표시자 포함)
      results/summary_results_20261211.md (상세편)
      results/e7_summary.md (부록 A)
      results/bench_report_20261204.pdf (부록 B, 원본 그대로 뒤에 붙임)
출력: results/final_report_20261213.pdf

필요 패키지: reportlab, markdown-it-py, pypdf (venv-lab에는 없음. 별도 venv에 pip install).
사용: python exp/make_report_pdf.py [--out PATH]
폰트: NanumGothic(본문), NanumGothicCoding(코드의 한글), DejaVu Sans Mono(코드의 나머지), DejaVu Sans(본문 대체 글자).
"""
import argparse
import itertools
import os
import re
import tempfile
from xml.sax.saxutils import escape

from markdown_it import MarkdownIt
from PIL import Image as PILImage
from pypdf import PdfReader, PdfWriter
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.fonts import addMapping
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (CondPageBreak, Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)
from reportlab.platypus.flowables import HRFlowable
from reportlab.platypus.tableofcontents import TableOfContents

BENCH = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
RES = os.path.join(BENCH, 'results')
FRONT = os.path.join(RES, 'final_report_src', 'front.md')
SUMMARY = os.path.join(RES, 'summary_results_20261211.md')
E7 = os.path.join(RES, 'e7_summary.md')
OLD_PDF = os.path.join(RES, 'bench_report_20261204.pdf')
TITLE = '바코드 인식과 서가 오배가 검출 · 최종 결과 보고서 (2026-12-13)'

ap = argparse.ArgumentParser()
ap.add_argument('--out', default=os.path.join(RES, 'final_report_20261213.pdf'))
ap.add_argument('--front', default=FRONT, help='요약편 원고(짧은 요약본은 final_report_src/short.md)')
ap.add_argument('--title', default=TITLE, help='쪽 바닥글과 PDF 제목')
ap.add_argument('--no-old', action='store_true', help='부록 B(12-04 원본 PDF)를 붙이지 않음')
args = ap.parse_args()
TITLE = args.title

# ---------------------------------------------------------------- 폰트
FD = '/usr/share/fonts/truetype/nanum/'
DJ = '/usr/share/fonts/truetype/dejavu/'
pdfmetrics.registerFont(TTFont('NG', FD + 'NanumGothic.ttf'))
pdfmetrics.registerFont(TTFont('NGB', FD + 'NanumGothicBold.ttf'))
pdfmetrics.registerFont(TTFont('NGC', FD + 'NanumGothicCoding.ttf'))
pdfmetrics.registerFont(TTFont('DV', DJ + 'DejaVuSans.ttf'))
pdfmetrics.registerFont(TTFont('DVB', DJ + 'DejaVuSans-Bold.ttf'))
pdfmetrics.registerFont(TTFont('DVM', DJ + 'DejaVuSansMono.ttf'))
for fam, n, b in [('NG', 'NG', 'NGB'), ('NGC', 'NGC', 'NGC'), ('DV', 'DV', 'DVB'), ('DVM', 'DVM', 'DVM')]:
    addMapping(fam, 0, 0, n); addMapping(fam, 1, 0, b); addMapping(fam, 0, 1, n); addMapping(fam, 1, 1, b)

CM_NG = set(pdfmetrics.getFont('NG').face.charToGlyph.keys())
CM_NGC = set(pdfmetrics.getFont('NGC').face.charToGlyph.keys())
CM_DVM = set(pdfmetrics.getFont('DVM').face.charToGlyph.keys())
CM_DV = set(pdfmetrics.getFont('DV').face.charToGlyph.keys())
MISSING = set()


def esc(s, cmap=CM_NG):
    """본문용: 나눔고딕에 없는 글자는 DejaVu로 대체."""
    parts, buf = [], []
    for ch in s:
        if ord(ch) > 127 and ord(ch) not in cmap:
            if ord(ch) not in CM_DV:
                MISSING.add(ch)
            if buf:
                parts.append(escape(''.join(buf))); buf = []
            parts.append(f'<font name="DV">{escape(ch)}</font>')
        else:
            buf.append(ch)
    if buf:
        parts.append(escape(''.join(buf)))
    return ''.join(parts)


def esc_code(s):
    """코드 블록용: 한글은 NanumGothicCoding, 나머지(공백·선 그림·기호 포함)는 DejaVu Sans Mono."""
    runs = []  # [(font, text)]
    for ch in s:
        o = ord(ch)
        if o >= 0x1100 and o in CM_NGC:
            f = 'NGC'
        elif o in CM_DVM:
            f = 'DVM'
        elif o in CM_DV:
            f = 'DV'
        else:
            f = 'NG'
            if o not in CM_NG:
                MISSING.add(ch)
        if runs and runs[-1][0] == f:
            runs[-1][1].append(ch)
        else:
            runs.append((f, [ch]))
    out = []
    for f, chs in runs:
        t = escape(''.join(chs)).replace(' ', '&nbsp;')
        out.append(f'<font name="{f}">{t}</font>')
    return ''.join(out)


# ---------------------------------------------------------------- 스타일
INK = colors.HexColor('#1f2328')
MUTED = colors.HexColor('#57606a')
ACC = colors.HexColor('#0b5394')
LINE = colors.HexColor('#c9d1d9')
HEAD_BG = colors.HexColor('#eef2f6')
AVAIL = A4[0] - 32 * mm
BASE = 9.3

st_body = ParagraphStyle('body', fontName='NG', fontSize=BASE, leading=BASE * 1.55, textColor=INK, spaceAfter=4,
                         alignment=TA_LEFT, wordWrap='CJK')
st_title = ParagraphStyle('title', parent=st_body, fontName='NGB', fontSize=21, leading=28, spaceAfter=6)
st_h1 = ParagraphStyle('h1', parent=st_body, fontName='NGB', fontSize=17, leading=23, spaceBefore=2, spaceAfter=8,
                       keepWithNext=1)
st_h2 = ParagraphStyle('h2', parent=st_body, fontName='NGB', fontSize=13, leading=18, spaceBefore=12, spaceAfter=7,
                       textColor=ACC, keepWithNext=1)
st_h3 = ParagraphStyle('h3', parent=st_body, fontName='NGB', fontSize=10.8, leading=15, spaceBefore=8, spaceAfter=3,
                       keepWithNext=1)
st_h4 = ParagraphStyle('h4', parent=st_h3, fontSize=BASE + 0.5)
st_quote = ParagraphStyle('quote', parent=st_body, textColor=MUTED, leftIndent=10, fontSize=BASE - 0.3)
st_cell = ParagraphStyle('cell', parent=st_body, fontSize=7.6, leading=10.2, spaceAfter=0)
st_cellh = ParagraphStyle('cellh', parent=st_cell, fontName='NGB')
st_code = ParagraphStyle('code', parent=st_body, fontName='DVM', fontSize=6.9, leading=9.6,
                         backColor=colors.HexColor('#f6f8fa'), borderPadding=4, leftIndent=4, rightIndent=4,
                         spaceBefore=3, spaceAfter=8, wordWrap='CJK')
st_cap = ParagraphStyle('cap', parent=st_body, fontSize=8.2, leading=12, textColor=MUTED, spaceBefore=3, spaceAfter=10)
st_toc1 = ParagraphStyle('toc1', parent=st_body, fontName='NGB', fontSize=10, leading=15, spaceBefore=5)
st_toc2 = ParagraphStyle('toc2', parent=st_body, fontSize=8.8, leading=12.5, leftIndent=14)


# ---------------------------------------------------------------- 제목 플로어블 (목차·책갈피용)
_KEYS = itertools.count()


class Heading(Paragraph):
    def __init__(self, text, style, toc_text=None, toc_level=None, rule=False):
        super().__init__(text, style)
        self.toc_text, self.toc_level, self.rule = toc_text, toc_level, rule
        self.key = f'h{next(_KEYS)}'          # 패스마다 같은 키여야 목차가 수렴한다

    def draw(self):
        super().draw()
        if self.rule:
            self.canv.setStrokeColor(LINE)
            self.canv.setLineWidth(0.6)
            self.canv.line(0, -3, AVAIL, -3)


class SmallTable(KeepTogether):
    """쪽 사이에서 갈라지지 않게 묶은 작은 표. 앞의 제목이 홀로 남지 않도록 높이를 알아둔다."""
    def __init__(self, tbl):
        super().__init__([tbl])
        self.tbl = tbl


class Doc(SimpleDocTemplate):
    def beforeDocument(self):
        self._ol = -1                      # 패스마다 책갈피 단계 초기화

    def afterFlowable(self, fl):
        if isinstance(fl, Heading) and fl.toc_level is not None:
            key = fl.key
            self.canv.bookmarkPage(key)
            lvl = min(fl.toc_level, getattr(self, '_ol', -1) + 1)     # 책갈피 단계는 한 번에 한 칸만 내려갈 수 있다
            self._ol = lvl
            self.canv.addOutlineEntry(fl.toc_text, key, level=lvl, closed=False)
            self.notify('TOCEntry', (fl.toc_level, fl.toc_text, self.page, key))


# ---------------------------------------------------------------- 마크다운 -> 플로어블
def inline(tok):
    s = []
    for c in tok.children or []:
        t = c.type
        if t == 'text':
            s.append(esc(c.content))
        elif t == 'code_inline':
            s.append(f'<font name="NGC" color="#8a2b0e">{esc(c.content, CM_NGC)}</font>')
        elif t == 'strong_open':
            s.append('<b>')
        elif t == 'strong_close':
            s.append('</b>')
        elif t in ('em_open', 'em_close'):
            pass
        elif t == 'softbreak':
            s.append(' ')
        elif t == 'hardbreak':
            s.append('<br/>')
        elif t == 'link_open':
            s.append('<font color="#0b5394">')
        elif t == 'link_close':
            s.append('</font>')
        else:
            s.append(esc(c.content or ''))
    return ''.join(s)


def plain(tok):
    return ''.join(c.content for c in (tok.children or []) if c.type in ('text', 'code_inline'))


def col_widths(rows):
    n = max(len(r) for r in rows)
    nat, mn = [0.0] * n, [0.0] * n
    for r in rows:
        for i, (txt, _) in enumerate(r):
            w = pdfmetrics.stringWidth(txt, 'NG', 7.6) + 8
            nat[i] = max(nat[i], min(w, 520))
            longest = max((pdfmetrics.stringWidth(x, 'NG', 7.6) for x in re.split(r'\s+', txt) if x), default=0) + 8
            mn[i] = max(mn[i], min(longest, 70), 26)
    if sum(nat) <= AVAIL:
        k = AVAIL / sum(nat) if sum(nat) > AVAIL * 0.75 else 1.0
        return [w * k for w in nat]
    if sum(mn) >= AVAIL:
        return [AVAIL * m / sum(mn) for m in mn]
    k = (AVAIL - sum(mn)) / (sum(nat) - sum(mn))
    return [m + (w - m) * k for m, w in zip(mn, nat)]


def figure(tok):
    img = tok.children[0]
    path, cap = img.attrGet('src'), img.content
    iw, ih = PILImage.open(path).size
    w = AVAIL
    h = w * ih / iw
    if h > 120 * mm:
        h = 120 * mm
        w = h * iw / ih
    m = re.match(r'(그림 \d+\.)(.*)', cap, re.S)
    cap_x = f'<b>{esc(m.group(1))}</b>{esc(m.group(2))}' if m else esc(cap)
    return KeepTogether([Image(path, width=w, height=h, hAlign='CENTER'), Paragraph(cap_x, st_cap)])


def build(md_text, state):
    md = MarkdownIt('commonmark').enable('table')
    toks = md.parse(md_text)
    story = []
    i = 0
    list_stack = []
    quote = 0
    pending = None
    while i < len(toks):
        t = toks[i]
        ty = t.type
        if ty == 'heading_open':
            lvl = int(t.tag[1])
            txt, pl = inline(toks[i + 1]), plain(toks[i + 1])
            if lvl == 1 and not state['title_done']:
                state['title_done'] = True
                story.append(Heading(txt, st_title))
            elif lvl == 1:
                story.append(PageBreak())
                story.append(Heading(txt, st_h1, pl, 0))
                story.append(HRFlowable(width='100%', thickness=1.2, color=ACC, spaceBefore=0, spaceAfter=8))
            elif lvl == 2:
                story.append(CondPageBreak(45 * mm))          # 쪽 맨 아래에 제목만 남지 않게
                story.append(Heading(txt, st_h2, pl, 1, rule=True))
            else:
                story.append(CondPageBreak(32 * mm))
                story.append(Heading(txt, st_h3 if lvl == 3 else st_h4))
            i += 3
            continue
        if ty == 'bullet_list_open':
            list_stack.append([False, 0]); i += 1; continue
        if ty == 'ordered_list_open':
            list_stack.append([True, int(t.attrGet('start') or 1) - 1]); i += 1; continue
        if ty in ('bullet_list_close', 'ordered_list_close'):
            list_stack.pop(); i += 1
            if not list_stack:
                story.append(Spacer(1, 2))
            continue
        if ty == 'list_item_open':
            top = list_stack[-1]
            if top[0]:
                top[1] += 1
                pending = f'{top[1]}.'
            else:
                pending = '•' if len(list_stack) == 1 else '–'
            i += 1; continue
        if ty == 'blockquote_open':
            quote += 1; i += 1; continue
        if ty == 'blockquote_close':
            quote -= 1; i += 1; continue
        if ty == 'paragraph_open':
            inl = toks[i + 1]
            kids = inl.children or []
            if len(kids) == 1 and kids[0].type == 'image':
                story.append(figure(inl)); i += 3; continue
            if plain(inl).strip() == '[[PAGEBREAK]]':
                story.append(PageBreak()); i += 3; continue
            if plain(inl).strip() in ('[[TOC]]', '[[BODY]]', '[[E7]]'):
                story.append(('MARK', plain(inl).strip())); i += 3; continue
            txt = inline(inl)
            depth = len(list_stack)
            if depth:
                ind = 14 * depth
                stl = ParagraphStyle('li', parent=st_body, leftIndent=ind + (4 if list_stack[-1][0] else 0),
                                     bulletIndent=ind - 10, spaceAfter=2.2)
                if pending is not None:
                    p = Paragraph(txt, stl, bulletText=pending)
                    pending = None
                else:
                    p = Paragraph(txt, stl)
            elif quote:
                p = Table([[Paragraph(txt, st_quote)]], colWidths=[AVAIL])
                p.setStyle(TableStyle([('LINEBEFORE', (0, 0), (0, 0), 2.2, ACC),
                                       ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#f3f7fb')),
                                       ('LEFTPADDING', (0, 0), (-1, -1), 8), ('TOPPADDING', (0, 0), (-1, -1), 5),
                                       ('BOTTOMPADDING', (0, 0), (-1, -1), 5)]))
                story.append(p); story.append(Spacer(1, 5))
                i += 3; continue
            else:
                p = Paragraph(txt, st_body)
            story.append(p)
            i += 3; continue
        if ty in ('fence', 'code_block'):
            ind = 14 * len(list_stack)
            stl = ParagraphStyle('codei', parent=st_code, leftIndent=st_code.leftIndent + ind)
            code = '<br/>'.join(esc_code(ln) for ln in t.content.rstrip('\n').split('\n'))
            story.append(Paragraph(code, stl)); i += 1; continue
        if ty == 'hr':
            story.append(HRFlowable(width='100%', thickness=0.5, color=LINE, spaceBefore=4, spaceAfter=6)); i += 1
            continue
        if ty == 'table_open':
            rows, cur, header_rows, in_head = [], None, 0, False
            j = i + 1
            while toks[j].type != 'table_close':
                tj = toks[j]
                if tj.type == 'thead_open':
                    in_head = True
                elif tj.type == 'thead_close':
                    in_head = False
                elif tj.type == 'tr_open':
                    cur = []
                elif tj.type == 'tr_close':
                    rows.append(cur)
                    header_rows += 1 if in_head else 0
                elif tj.type in ('th_open', 'td_open'):
                    inl = toks[j + 1]
                    cur.append((plain(inl), inline(inl)))
                j += 1
            widths = col_widths(rows)
            data = [[Paragraph(mk, st_cellh if ri < header_rows else st_cell) for _, mk in r]
                    + [''] * (len(widths) - len(r)) for ri, r in enumerate(rows)]
            tbl = Table(data, colWidths=widths, repeatRows=header_rows, hAlign='LEFT')
            ts = [('GRID', (0, 0), (-1, -1), 0.4, LINE), ('VALIGN', (0, 0), (-1, -1), 'TOP'),
                  ('LEFTPADDING', (0, 0), (-1, -1), 3.5), ('RIGHTPADDING', (0, 0), (-1, -1), 3.5),
                  ('TOPPADDING', (0, 0), (-1, -1), 2.5), ('BOTTOMPADDING', (0, 0), (-1, -1), 3)]
            if header_rows:
                ts.append(('BACKGROUND', (0, 0), (-1, header_rows - 1), HEAD_BG))
            for r in range(header_rows, len(data)):
                if (r - header_rows) % 2 == 1:
                    ts.append(('BACKGROUND', (0, r), (-1, r), colors.HexColor('#fafbfc')))
            tbl.setStyle(TableStyle(ts))
            story.append(Spacer(1, 2))
            story.append(SmallTable(tbl) if len(rows) <= 10 else tbl)   # 작은 표는 쪽 사이에서 갈라지지 않게
            story.append(Spacer(1, 7))
            i = j + 1; continue
        i += 1
    # 제목 바로 뒤에 작은 표가 오면, 제목 앞 여백 조건을 표 높이만큼 키워 제목과 표를 함께 다음 쪽으로 보낸다
    for k, f in enumerate(story):
        if isinstance(f, Heading) and k > 0 and isinstance(story[k - 1], CondPageBreak):
            nxt = [x for x in story[k + 1:k + 3] if not isinstance(x, Spacer)]
            if nxt and isinstance(nxt[0], SmallTable):
                h = nxt[0].tbl.wrap(AVAIL, 10 ** 5)[1]
                story[k - 1] = CondPageBreak(min(h + 25 * mm, 110 * mm))
    return story


# ---------------------------------------------------------------- 원고 조립
def read(p):
    return open(p, encoding='utf-8').read()


def body_md():
    s = read(SUMMARY)
    s = re.sub(r'^# .*\n', '', s, count=1)                    # 원본 제목 줄은 요약편 제목으로 대체
    n0 = len(s)
    s = re.sub(r'^!\[[^\n]*\]\(figures/[^\n]*\)\n\n?', '', s, flags=re.M)  # 그림 링크는 요약편 II절로 옮김
    assert len(s) < n0, 'figure links not found'
    s = s.replace('### 7-1. 전체 흐름',
                  '(그림 1~4는 요약편 II절에 실었다.)\n\n### 7-1. 전체 흐름', 1)
    return s


def e7_md():
    s = read(E7)
    s = re.sub(r'^# .*\n', '', s, count=1)
    s = re.sub(r'^## (\d+)\.', r'## A-\1.', s, flags=re.M)
    s = re.sub(r'^### (\d+-\d+)\.', r'### A-\1.', s, flags=re.M)
    return s


def expand(story_front):
    """[[TOC]], [[BODY]], [[E7]] 자리표시자를 채운다."""
    state_b = {'title_done': True}
    out = []
    for f in story_front:
        if isinstance(f, tuple) and f[0] == 'MARK':
            if f[1] == '[[TOC]]':
                toc = TableOfContents()
                toc.levelStyles = [st_toc1, st_toc2]
                toc.dotsMinLevel = 0
                out.append(Paragraph('<b>목차</b>', st_h3))
                out.append(toc)
            elif f[1] == '[[BODY]]':
                out.extend(build(body_md(), state_b))
            elif f[1] == '[[E7]]':
                out.extend(build(e7_md(), state_b))
        else:
            out.append(f)
    return out


def on_page(c, doc):
    c.saveState()
    c.setFont('NG', 7.5)
    c.setFillColor(MUTED)
    c.drawString(16 * mm, 10 * mm, TITLE)
    c.drawRightString(A4[0] - 16 * mm, 10 * mm, f'{doc.page}')
    c.setStrokeColor(LINE); c.setLineWidth(0.4)
    c.line(16 * mm, 13.5 * mm, A4[0] - 16 * mm, 13.5 * mm)
    c.restoreState()


tmp = tempfile.NamedTemporaryFile(suffix='.pdf', delete=False)
tmp.close()
story = expand(build(read(args.front), {'title_done': False}))
doc = Doc(tmp.name, pagesize=A4, leftMargin=16 * mm, rightMargin=16 * mm, topMargin=15 * mm, bottomMargin=18 * mm,
          title=TITLE, author='', subject='바코드 인식과 서가 오배가 검출 최종 결과')
doc.multiBuild(story, onFirstPage=on_page, onLaterPages=on_page)
if MISSING:
    print('글자 없음(어느 폰트에도):', ''.join(sorted(MISSING)))

# ---------------------------------------------------------------- 부록 B: 원본 PDF를 뒤에 붙임
w = PdfWriter()
w.append(PdfReader(tmp.name), import_outline=True)
n_main = len(w.pages)
if not args.no_old:
    w.append(PdfReader(OLD_PDF))
w.add_metadata({'/Title': TITLE})
with open(args.out, 'wb') as fh:
    w.write(fh)
os.unlink(tmp.name)
print(f'wrote {args.out}: 본문 {n_main}쪽 + 부록 B 원본 {len(w.pages) - n_main}쪽 = {len(w.pages)}쪽')
