import unittest
from collections import defaultdict

from inventory_metrics import ABSENT, CATALOG, MISPLACED, check_catalog, evaluate


def sample(missing):
    by_shelf = defaultdict(list)
    books = {}
    for code, label in CATALOG.items():
        if code not in missing:
            by_shelf[label].append(code)
            books[code] = dict(shelf=label, cls='정위치', cat_shelf=label, beyond=False)
    return dict(labels=[dict(code=label) for label in set(CATALOG.values())],
                books=books, missing=[dict(code=c, shelf=CATALOG[c]) for c in missing],
                shelves={label: dict(pairs=len(codes) * (len(codes) - 1) // 2, inversions=0,
                                     candidates=sorted(MISPLACED.intersection(codes)))
                         for label, codes in by_shelf.items()})


class InventoryMetricsTests(unittest.TestCase):
    def test_missed_book_stays_in_denominator(self):
        result = evaluate(sample(ABSENT | {'0343454'}))
        self.assertEqual(result['misplacement_recall_proxy']['rate'], 12 / 13)
        self.assertEqual(result['video_absence_recall']['rate'], 1)
        self.assertEqual(result['false_alert_rate']['rate'], 1 / 298)
        self.assertEqual(result['false_share_of_alerts']['rate'], 1 / 4)
        self.assertEqual(result['false_alerts'], ['0343454'])
        self.assertIsNone(result['physical_absence_recall'])

    def test_no_alerts_is_not_perfect_absence_recall(self):
        result = evaluate(sample(set()))
        self.assertEqual(result['video_absence_recall']['rate'], 0)
        self.assertIsNone(result['false_share_of_alerts']['rate'])

    def test_incomplete_or_inconsistent_reports(self):
        for field in ('labels', 'missing'):
            data = sample(ABSENT)
            data[field].pop()
            with self.assertRaises(ValueError):
                evaluate(data)

    def test_changed_catalog(self):
        catalog = {code: dict(shelf=s) for code, s in CATALOG.items()}
        check_catalog(catalog)
        catalog['0372674']['shelf'] = '4F-1-B-1-f'
        with self.assertRaises(ValueError):
            check_catalog(catalog)

    def test_other_shelf_not_missing(self):
        data = sample(ABSENT)
        book = data['books']['0372674']
        original = data['shelves'][book['shelf']]
        original['candidates'].remove('0372674')
        original['pairs'] -= sum(b['shelf'] == book['shelf'] for b in data['books'].values()) - 1
        book.update(shelf='4F-1-B-1-f', cls='타서가')
        result = evaluate(data)
        self.assertEqual(result['other_shelf'], ['0372674'])
        self.assertNotIn('0372674', result['unseen'])


if __name__ == '__main__':
    unittest.main()
