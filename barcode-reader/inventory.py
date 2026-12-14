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
        for marker in ordered:
            label = shelf_id(marker['text'])
            if label:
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
