"""Repair ball-by-ball files saved by earlier versions of cricket_com_au.py.

Two problems are fixed:

1. Incomplete matches. A completed match's file is downloaded again when an innings
   doesn't start at over 1 (the scraper dropped over 1 from late May to 15 Dec 2026),
   or when an innings total doesn't match the fixture list (for example a match saved
   while live whose final update was lost). The file is replaced only if the new
   download is itself complete and has at least as many balls as the saved file.

2. Wrong matchName. Earlier versions looked the name up by innings id instead of
   fixture id. Only that column is rewritten; every other byte of the file is kept.

It is a dry run by default: it reports what it would do and changes nothing, without
downloading anything. Pass --apply to download and write. --apply refuses to run if
processed_matches/ has uncommitted changes, so `git checkout -- processed_matches`
always undoes a repair. Run it from the repository root.
"""
import argparse
import ast
import csv
import glob
import io
import math
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

import cricket_com_au as scraper

BASE_DIR = 'processed_matches'
CHECK_COLUMNS = {'inningNumber', 'over_overNumber', 'over_totalInningRuns'}


def list_match_files(base_dir):
    """Return (match id, path) for every saved match file."""
    files = []
    for path in glob.glob(os.path.join(base_dir, '*', '*', '*.csv')):
        name = os.path.basename(path)
        if re.fullmatch(r'\d+\.csv', name):
            files.append((int(name[:-4]), path))
    return sorted(files)


def load_fixtures():
    """Load the newest fixture list and add the 'year' column the scraper expects."""
    path = scraper.latest_fixtures_file()
    if not path:
        sys.exit('No cricket.com.au_2009_<year>.csv found; run this from the repository root.')
    fixtures = pd.read_csv(path, low_memory=False)
    fixtures['year'] = pd.to_datetime(fixtures['startDateTime']).dt.year
    return path, fixtures


def final_innings_runs(fixtures):
    """Return {match id: {innings number: final runs}} for completed matches.

    Innings with no runs are left out, since they may not have been played.
    """
    totals = {}
    completed = fixtures[fixtures['isCompleted'] == True]
    for match_id, innings in zip(completed['id'], completed['innings']):
        if not isinstance(innings, str) or not innings.startswith('['):
            continue
        try:
            parsed = ast.literal_eval(innings)
        except (ValueError, SyntaxError):
            continue
        runs = {int(i['inningNumber']): int(i['runsScored']) for i in parsed
                if i.get('inningNumber') is not None and i.get('runsScored')}
        if runs:
            totals[int(match_id)] = runs
    return totals


def find_problems(df, expected_runs):
    """Return why a match's ball-by-ball data looks incomplete; an empty list if it looks complete."""
    if df.empty or not CHECK_COLUMNS <= set(df.columns):
        return ['no ball-by-ball columns']
    problems = []
    saved = df.groupby('inningNumber').agg(first_over=('over_overNumber', 'min'),
                                           runs=('over_totalInningRuns', 'max'))
    for inning, row in saved.iterrows():
        if row['first_over'] != 1:
            problems.append(f'innings {inning} starts at over {row["first_over"]:.0f}')
    for inning, runs in (expected_runs or {}).items():
        if inning not in saved.index:
            problems.append(f'innings {inning} missing')
        elif saved.loc[inning, 'runs'] != runs:
            problems.append(f'innings {inning} has {saved.loc[inning, "runs"]:.0f} runs, fixture list says {runs}')
    return problems


def read_check_columns(path):
    """Read only the columns find_problems needs."""
    return pd.read_csv(path, usecols=lambda c: c in CHECK_COLUMNS, low_memory=False)


def write_atomically(path, text):
    """Write text to path through a temporary file, so a crash can't leave a half-written file."""
    tmp = f'{path}.tmp'
    with open(tmp, 'w', newline='') as f:
        f.write(text)
    os.replace(tmp, path)


def refetch_match(match_id, path, lookups, expected_runs, apply):
    """Download a match again and replace its file if the new data is complete.

    Returns (action, detail), where action is 'replaced', 'kept' or 'failed'.
    """
    new = scraper.main_func(match_id, *lookups)
    if new is None:
        return 'failed', 'download failed, try again later'
    if new.empty:
        return 'kept', 'API has no ball-by-ball data now'
    problems = find_problems(new, expected_runs)
    if problems:
        return 'kept', 'new download is also incomplete: ' + '; '.join(problems)
    old_rows = len(read_check_columns(path))
    if len(new) < old_rows:
        return 'kept', f'new download has fewer balls ({len(new)} < {old_rows})'
    if apply:
        write_atomically(path, new.to_csv(index=False))
    return 'replaced', f'{old_rows} -> {len(new)} balls'


def fix_match_name(path, name_by_fixture, apply):
    """Rewrite the matchName column from fixtureId, keeping the rest of the file byte for byte.

    Returns (action, detail), where action is 'fixed', 'ok' or 'skipped'.
    """
    with open(path, newline='') as f:
        text = f.read()
    rows = list(csv.reader(io.StringIO(text)))
    if not rows or 'matchName' not in rows[0] or 'fixtureId' not in rows[0]:
        return 'skipped', 'no matchName or fixtureId column'

    def serialise(data):
        out = io.StringIO()
        csv.writer(out, lineterminator='\n').writerows(data)
        return out.getvalue()

    # Only edit files that the csv module writes back exactly as pandas wrote them
    if serialise(rows) != text:
        return 'skipped', 'file would not round-trip unchanged'

    name_col, fixture_col = rows[0].index('matchName'), rows[0].index('fixtureId')
    changed = 0
    for row in rows[1:]:
        try:
            fixture_id = int(float(row[fixture_col]))
        except (ValueError, IndexError):
            continue
        if fixture_id not in name_by_fixture:
            continue
        if row[name_col] != name_by_fixture[fixture_id]:
            row[name_col] = name_by_fixture[fixture_id]
            changed += 1
    if not changed:
        return 'ok', ''
    if apply:
        write_atomically(path, serialise(rows))
    return 'fixed', f'{changed} rows'


def has_uncommitted_changes(path):
    """Return True if git shows changes (or untracked files) under path."""
    result = subprocess.run(['git', 'status', '--porcelain', '--', path],
                            capture_output=True, text=True, check=True)
    return bool(result.stdout.strip())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--apply', action='store_true', help='download and write changes (default: dry run)')
    parser.add_argument('--limit', type=int, help='only re-download this many incomplete matches')
    parser.add_argument('--report', help='write a CSV listing every action to this path')
    args = parser.parse_args()

    if args.apply and has_uncommitted_changes(BASE_DIR):
        sys.exit(f'{BASE_DIR}/ has uncommitted changes. Commit or discard them first, '
                 f'so the repair can be undone with git.')

    fixtures_path, fixtures = load_fixtures()
    files = list_match_files(BASE_DIR)
    print(f'Fixture list: {fixtures_path}, {len(files)} match files')

    totals = final_innings_runs(fixtures)
    completed_ids = set(fixtures.loc[fixtures['isCompleted'] == True, 'id'].astype(int))
    report = []

    # 1. Find completed matches whose saved data is incomplete
    incomplete = []
    for match_id, path in files:
        if match_id not in completed_ids:
            continue
        problems = find_problems(read_check_columns(path), totals.get(match_id))
        if problems == ['no ball-by-ball columns']:
            report.append((match_id, path, 'incomplete', 'skipped', 'file has no ball-by-ball columns'))
        elif problems:
            incomplete.append((match_id, path, '; '.join(problems)))
    print(f'\nIncomplete completed matches: {len(incomplete)}')
    for reason, count in pd.Series([p.split(' ', 2)[-1].split(',')[0] for _, _, p in incomplete]).value_counts().head(5).items():
        print(f'  {count:5d}  ...{reason}')

    to_refetch = incomplete[:args.limit] if args.limit else incomplete
    if args.apply and to_refetch:
        print(f'Downloading {len(to_refetch)} matches again...')
        lookups = scraper.build_lookups(fixtures)
        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = [executor.submit(refetch_match, mid, path, lookups, totals.get(mid), True)
                       for mid, path, _ in to_refetch]
            for (mid, path, problems), future in zip(to_refetch, futures):
                try:
                    action, detail = future.result()
                except Exception as e:
                    action, detail = 'failed', str(e)
                report.append((mid, path, 'incomplete', action, f'{problems} | {detail}'))
    else:
        report += [(mid, path, 'incomplete', 'would re-download', problems) for mid, path, problems in to_refetch]

    # 2. Fix matchName in every file (re-downloaded files are already correct)
    name_by_fixture = {int(i): ('' if isinstance(n, float) and math.isnan(n) else str(n))
                       for i, n in zip(fixtures['id'], fixtures['name'])}
    name_results = {'fixed': 0, 'ok': 0, 'skipped': 0}
    for match_id, path in files:
        action, detail = fix_match_name(path, name_by_fixture, args.apply)
        name_results[action] += 1
        if action != 'ok':
            report.append((match_id, path, 'matchName', action if args.apply or action != 'fixed' else 'would fix', detail))

    # Summary
    print('\nRe-downloads:' if args.apply else '\nRe-downloads (dry run, nothing downloaded):')
    for action, count in pd.Series([r[3] for r in report if r[2] == 'incomplete']).value_counts().items():
        print(f'  {action}: {count}')
    for mid, path, _, action, detail in report:
        if action in ('kept', 'failed'):
            print(f'    {action} {path}: {detail}')
    verb = 'fixed' if args.apply else 'would fix'
    print(f'\nmatchName: {verb} {name_results["fixed"]} files, {name_results["ok"]} already correct, '
          f'{name_results["skipped"]} skipped')
    for mid, path, kind, action, detail in report:
        if kind == 'matchName' and action == 'skipped':
            print(f'    skipped {path}: {detail}')

    if args.report:
        pd.DataFrame(report, columns=['match_id', 'path', 'problem', 'action', 'detail']).to_csv(args.report, index=False)
        print(f'\nReport written to {args.report}')
    if not args.apply:
        print('\nDry run: no files were changed. Run with --apply to repair.')


if __name__ == '__main__':
    main()
