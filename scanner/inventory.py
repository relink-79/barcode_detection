"""Group mapped books by shelf boundaries along the panorama x axis."""
from bisect import bisect_right
import re

SHELF = re.compile(r'[0-9]+F(?:-[A-Z0-9]+){2,}', re.ASCII)


def shelf_id(value):
    value = re.sub(r'\s+', '', value.upper()).replace('–', '-')
    return value if SHELF.fullmatch(value) else None


def inventory(segments, observations, shelf_events=()):
    shelves = {}
    missing = {}
    located = set()
    for segment in segments:
        current = None
        ordered = sorted(segment['markers'], key=lambda m: (m['pixel'][0], not bool(shelf_id(m['text']))))
        labels_remaining = sum(bool(shelf_id(m['text'])) for m in ordered)
        for marker in ordered:
            label = shelf_id(marker['text'])
            if label:
                labels_remaining -= 1
                current = label
                shelves.setdefault(label, {})
                marker['shelf'] = label
                continue
            value = marker['text']
            located.add(value)
            marker['shelf'] = current
            entry = dict(marker, segment=segment['id'])
            if current is None:
                missing.setdefault((segment['id'], value), entry)
            else:
                entry['right_marker_seen'] = labels_remaining > 0
                shelves[current].setdefault(value, entry)
    unassigned = list(missing.values())
    unassigned.extend(item for value, item in observations.items() if value not in located)
    events = list(shelf_events) or sorted(
        (m.get('first_seen', ''), shelf_id(m['text']))
        for segment in segments for m in segment['markers'] if shelf_id(m['text']))
    if events:
        times = [t for t, _ in events]
        for _, label in events:
            shelves.setdefault(label, {})
        def fallback(item):
            index = max(0, bisect_right(times, item.get('first_seen', '')) - 1)
            return events[index][1]
        for item in unassigned:
            label = fallback(item)
            shelves[label].setdefault(item['text'], dict(item, shelf=label, assignment='inferred'))
        for segment in segments:
            for marker in segment['markers']:
                if not marker.get('shelf'):
                    marker['shelf'] = fallback(marker)
                    marker['assignment'] = 'inferred'
        unassigned = []
    return dict(shelves={label: list(books.values()) for label, books in shelves.items()},
                unassigned=unassigned)


def bracket_inventory(segments, observations):
    """Assign books along a unified whole-route panorama x axis."""
    from collections import Counter, defaultdict
    anchors = defaultdict(list)
    book_positions = defaultdict(list)
    cursor = 0.0
    for segment in segments:
        markers = segment.get('markers', [])
        if not markers:
            continue
        xs = [x for m in markers for x in m.get('x_range', [m['world'][0]])]
        seg_min, seg_max = min(xs), max(xs)
        shift = cursor - seg_min
        for item in markers:
            rng = item.get('x_range', [item['world'][0]] * 2)
            lo, hi = rng[0] + shift, rng[1] + shift
            label = shelf_id(item['text'])
            if label:
                item['shelf'] = label
                anchors[label].extend([lo, hi])
            else:
                item['shelf'] = None
                book_positions[item['text']].append((0.5 * (lo + hi), item))
        cursor += (seg_max - seg_min) + 100.0

    bounds = sorted((min(xs), max(xs), label) for label, xs in anchors.items())
    shelves = {label: [] for _, _, label in bounds}
    pending = []
    for text, item in observations.items():
        positions = book_positions.get(text)
        if not positions or not bounds:
            pending.append(dict(item, shelf=None))
            continue
        votes = Counter()
        right_seen = {}
        for mid, marker in positions:
            assigned = None
            has_right = False
            for idx, (start, _, label) in enumerate(bounds):
                if mid >= start:
                    assigned = label
                    has_right = (idx + 1 < len(bounds))
                else:
                    break
            if assigned:
                marker['shelf'] = assigned
                votes[assigned] += 1
                right_seen[assigned] = right_seen.get(assigned, False) or has_right
        if votes:
            label = votes.most_common(1)[0][0]
            shelves[label].append(dict(item, shelf=label, right_marker_seen=right_seen[label], assignment='panorama'))
        else:
            pending.append(dict(item, shelf=None))
    return dict(shelves=shelves, unassigned=pending)
