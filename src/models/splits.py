"""
Chronological match split shared by the GCN and role-compatibility experiments.

The original protocol was written for the 34-match Leverkusen dataset as fixed
counts: first 22 matches -> train, next 6 -> validation, last 6 -> test. The
same proportions are used here for any dataset, so the default dataset gets
exactly the original 22 / 6 / 6 split and the 380-match Premier League season
gets about 246 / 67 / 67.

A boundary never cuts through a match date: it moves forward to the end of
that date, so matches played on the same day are always in the same split
(in a single-team dataset every match has its own date, so nothing moves).
"""

TRAIN_FRACTION = 22 / 34
VAL_FRACTION = 6 / 34


def chronological_match_split(matches, train_fraction=TRAIN_FRACTION, val_fraction=VAL_FRACTION):
    """Return (train_ids, val_ids, test_ids) from a table with match_id and match_date."""
    ordered = matches.sort_values(["match_date", "match_id"])
    ids = ordered["match_id"].tolist()
    dates = ordered["match_date"].astype(str).tolist()
    n = len(ids)

    def boundary(k):
        k = min(max(int(k), 0), n)
        while 0 < k < n and dates[k] == dates[k - 1]:
            k += 1
        return k

    a = boundary(round(n * train_fraction))
    b = boundary(max(a, round(n * (train_fraction + val_fraction))))
    return ids[:a], ids[a:b], ids[b:]
